"""SQLite persistence and caching for structured traces (Phase 3)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from frontier.trace.io import iter_trace_records, resolve_trace_path

SCHEMA_VERSION = 2
DEFAULT_DB_FILENAME = "frontier_trace.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT
);

CREATE TABLE IF NOT EXISTS spans (
  span_id        TEXT PRIMARY KEY,
  kind           TEXT NOT NULL,
  name           TEXT NOT NULL,
  cluster        TEXT,
  replica_id     INTEGER,
  batch_id       INTEGER,
  stage_id       INTEGER,
  layer_id       INTEGER,
  ts_ms          REAL NOT NULL,
  dur_ms         REAL NOT NULL,
  end_ms         REAL NOT NULL,
  parent_span_id TEXT,
  target_cluster TEXT,
  request_ids    TEXT,
  status         TEXT,
  attrs_json     TEXT
);

CREATE TABLE IF NOT EXISTS span_requests (
  span_id    TEXT NOT NULL,
  request_id TEXT NOT NULL,
  PRIMARY KEY (span_id, request_id)
);

CREATE TABLE IF NOT EXISTS events (
  event_id           INTEGER PRIMARY KEY,
  seq                INTEGER NOT NULL,
  event_type         TEXT NOT NULL,
  ts_ms              REAL NOT NULL,
  producer_event_id  INTEGER,
  produced_ids_json  TEXT,
  handle_duration_ms REAL,
  attrs_json         TEXT
);

CREATE TABLE IF NOT EXISTS event_edges (
  producer_event_id INTEGER NOT NULL,
  produced_event_id INTEGER NOT NULL,
  PRIMARY KEY (producer_event_id, produced_event_id)
);

CREATE INDEX IF NOT EXISTS idx_spans_kind    ON spans(kind);
CREATE INDEX IF NOT EXISTS idx_spans_name    ON spans(name);
CREATE INDEX IF NOT EXISTS idx_spans_cluster ON spans(cluster, replica_id);
CREATE INDEX IF NOT EXISTS idx_spans_ts      ON spans(ts_ms);
CREATE INDEX IF NOT EXISTS idx_spans_parent  ON spans(parent_span_id);
CREATE INDEX IF NOT EXISTS idx_events_type   ON events(event_type);
CREATE INDEX IF NOT EXISTS idx_events_ts     ON events(ts_ms);
CREATE INDEX IF NOT EXISTS idx_edges_produced ON event_edges(produced_event_id);
"""


def default_db_path(trace_path: str) -> str:
    stem = os.path.splitext(os.path.basename(trace_path))[0]
    filename = (
        DEFAULT_DB_FILENAME
        if stem == "frontier_trace"
        else f"frontier_trace_{stem}.sqlite3"
    )
    return os.path.join(os.path.dirname(trace_path), "export", filename)


def is_cache_valid(db_path: str, trace_path: str) -> bool:
    """A cache is valid when it exists, is newer than the trace, and carries
    the current schema version."""
    if not os.path.isfile(db_path):
        return False
    try:
        if os.path.getmtime(db_path) < os.path.getmtime(trace_path):
            return False
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            return row is not None and int(row[0]) == SCHEMA_VERSION
        finally:
            conn.close()
    except (sqlite3.Error, OSError, ValueError):
        return False


def build_database(
    trace_path: str,
    db_path: Optional[str] = None,
    force: bool = False,
) -> str:
    """Build (or reuse) the SQLite database for a trace. Returns the db path."""
    trace_path = resolve_trace_path(trace_path)
    if db_path is None:
        db_path = default_db_path(trace_path)
    if not force and is_cache_valid(db_path, trace_path):
        return db_path

    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        for table in ("event_edges", "events", "span_requests", "spans", "meta"):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.executescript(_SCHEMA)

        meta_rows: List[Tuple[str, str]] = []
        span_rows: List[Tuple[Any, ...]] = []
        span_requests: List[Tuple[str, str]] = []
        event_rows: List[Tuple[Any, ...]] = []
        event_edges: List[Tuple[int, int]] = []
        event_seq = 0

        for record in iter_trace_records(trace_path):
            rtype = record.get("type")
            if rtype == "meta":
                info = record.get("simulation_info") or {}
                meta_rows.append(("created_at", str(record.get("created_at") or "")))
                for key, value in info.items():
                    if isinstance(value, (dict, list)):
                        meta_rows.append((key, json.dumps(value, ensure_ascii=False)))
                    else:
                        meta_rows.append((key, str(value)))
                meta_rows.append(("trace_path", trace_path))
                meta_rows.append(("schema_version", str(SCHEMA_VERSION)))
            elif rtype == "span":
                span = record["span"]
                span_id = span.get("span_id")
                ts_s = float(span.get("ts", 0.0))
                dur_ms = max(0.0, float(span.get("dur_ms", 0.0)))
                ts_ms = ts_s * 1000.0
                request_ids = span.get("request_ids") or []
                span_rows.append(
                    (
                        span_id,
                        span.get("kind"),
                        span.get("name"),
                        span.get("cluster"),
                        span.get("replica_id"),
                        span.get("batch_id"),
                        span.get("stage_id"),
                        span.get("layer_id"),
                        ts_ms,
                        dur_ms,
                        ts_ms + dur_ms,
                        span.get("parent_span_id"),
                        span.get("target_cluster"),
                        "|".join(str(r) for r in request_ids),
                        span.get("status"),
                        json.dumps(span.get("attrs") or {}, ensure_ascii=False),
                    )
                )
                for request_id in request_ids:
                    span_requests.append((span_id, str(request_id)))
            elif rtype == "event":
                event = record["event"]
                event_id = int(event.get("event_id"))
                produced = [int(x) for x in (event.get("produced_event_ids") or [])]
                event_seq += 1
                event_rows.append(
                    (
                        event_id,
                        event_seq,
                        event.get("event_type"),
                        float(event.get("time", 0.0)) * 1000.0,
                        event.get("producer_event_id"),
                        json.dumps(produced),
                        float(event.get("handle_duration_ms") or 0.0),
                        json.dumps(event.get("attrs") or {}, ensure_ascii=False),
                    )
                )
                for child_id in produced:
                    event_edges.append((event_id, child_id))

        conn.executemany(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", meta_rows
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO spans (
              span_id, kind, name, cluster, replica_id, batch_id, stage_id,
              layer_id, ts_ms, dur_ms, end_ms, parent_span_id, target_cluster,
              request_ids, status, attrs_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            span_rows,
        )
        conn.executemany(
            "INSERT OR REPLACE INTO span_requests (span_id, request_id) VALUES (?, ?)",
            span_requests,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO events (
              event_id, seq, event_type, ts_ms, producer_event_id,
              produced_ids_json, handle_duration_ms, attrs_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            event_rows,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO event_edges (producer_event_id, produced_event_id)
            VALUES (?, ?)
            """,
            event_edges,
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def connect_database(
    trace_path: str,
    db_path: Optional[str] = None,
    force: bool = False,
) -> sqlite3.Connection:
    """Return a read-only connection to the (possibly cached) trace database."""
    db_path = build_database(trace_path, db_path=db_path, force=force)
    uri = Path(db_path).as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn
