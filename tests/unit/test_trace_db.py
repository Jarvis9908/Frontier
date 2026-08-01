"""Unit tests for the SQLite trace database (Phase 3.1)."""

from __future__ import annotations

import json
import os
import time

from frontier.trace.db import (
    build_database,
    connect_database,
    default_db_path,
    is_cache_valid,
)
from trace_sample_data import sample_records


def _write_trace(tmp_path, records) -> str:
    path = tmp_path / "frontier_trace.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return str(path)


def test_build_database_counts_and_meta(tmp_path):
    trace_path = _write_trace(tmp_path, sample_records())
    db_path = build_database(trace_path)

    assert os.path.isfile(db_path)
    assert db_path == default_db_path(trace_path)
    conn = connect_database(trace_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM spans").fetchone()[0] == 45
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 220
        assert conn.execute("SELECT COUNT(*) FROM event_edges").fetchone()[0] == 219
        assert conn.execute("SELECT COUNT(*) FROM span_requests").fetchone()[0] > 0
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        assert meta["sys_arch"] == "co-location"
        assert meta["schema_version"] == "2"
    finally:
        conn.close()


def test_cache_valid_and_rebuild(tmp_path):
    trace_path = _write_trace(tmp_path, sample_records())
    db_path = build_database(trace_path)
    assert is_cache_valid(db_path, trace_path)

    # Newer trace invalidates the cache.
    future = os.path.getmtime(db_path) + 10
    os.utime(trace_path, (future, future))
    assert not is_cache_valid(db_path, trace_path)

    # Restore a trace mtime older than the db -> cache valid again.
    past = os.path.getmtime(db_path) - 10
    os.utime(trace_path, (past, past))
    assert is_cache_valid(db_path, trace_path)

    # Explicit rebuild always rewrites.
    before = os.path.getmtime(db_path)
    time.sleep(0.01)
    build_database(trace_path, force=True)
    assert os.path.getmtime(db_path) > before


def test_query_tables_exist(tmp_path):
    trace_path = _write_trace(tmp_path, sample_records())
    conn = connect_database(trace_path)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert {"meta", "spans", "span_requests", "events", "event_edges"} <= tables
    finally:
        conn.close()
