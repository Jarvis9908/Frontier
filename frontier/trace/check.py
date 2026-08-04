"""check subcommand: invariant validation for structured traces."""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any, Callable, Dict, List, Optional

_TIME_TOLERANCE_MS = 0.01


def _violations(conn: sqlite3.Connection, sql: str) -> List[Dict[str, Any]]:
    return [dict(row) for row in conn.execute(sql)]


def _r1_meta_present(conn, ctx) -> List[Dict[str, Any]]:
    row = conn.execute(
        "SELECT COUNT(*) FROM meta WHERE key IN ('sys_arch', 'simulation_mode')"
    ).fetchone()
    if row[0] < 2:
        return [{"location": "meta", "message": "missing sys_arch / simulation_mode"}]
    return []


def _r2_span_id_unique(conn, ctx) -> List[Dict[str, Any]]:
    total, distinct = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT span_id) FROM spans"
    ).fetchone()
    if total != distinct:
        return [{"location": "-", "message": f"{total - distinct} duplicate span_id(s)"}]
    return []


def _r3_parent_exists(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        """
        SELECT span_id AS location, parent_span_id AS message
        FROM spans
        WHERE parent_span_id IS NOT NULL
          AND parent_span_id NOT IN (SELECT span_id FROM spans)
        """,
    )


def _r4_parent_is_stage(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        """
        SELECT s.span_id AS location, p.kind AS message
        FROM spans s JOIN spans p ON p.span_id = s.parent_span_id
        WHERE s.kind IN ('OP', 'COMM') AND p.kind != 'STAGE'
        """,
    )


def _r5_child_within_parent(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        f"""
        SELECT s.span_id AS location,
               'outside parent time range' AS message
        FROM spans s JOIN spans p ON p.span_id = s.parent_span_id
        WHERE s.kind IN ('OP', 'COMM')
          AND (s.ts_ms < p.ts_ms - {_TIME_TOLERANCE_MS}
               OR s.end_ms > p.end_ms + {_TIME_TOLERANCE_MS})
        """,
    )


def _r6_event_id_unique(conn, ctx) -> List[Dict[str, Any]]:
    total, distinct = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT event_id) FROM events"
    ).fetchone()
    if total != distinct:
        return [{"location": "-", "message": f"{total - distinct} duplicate event_id(s)"}]
    return []


def _r7_producer_exists(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        """
        SELECT event_id AS location,
               'producer ' || producer_event_id || ' missing' AS message
        FROM events
        WHERE producer_event_id IS NOT NULL
          AND producer_event_id NOT IN (SELECT event_id FROM events)
        """,
    )


def _r8_produced_exists(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        """
        SELECT e.producer_event_id || '->' || e.produced_event_id AS location,
               'produced event missing' AS message
        FROM event_edges e
        WHERE e.producer_event_id NOT IN (SELECT event_id FROM events)
           OR e.produced_event_id NOT IN (SELECT event_id FROM events)
        """,
    )


def _r9_causality_closure(conn, ctx) -> List[Dict[str, Any]]:
    edges: Dict[int, set] = {}
    for producer, produced in conn.execute(
        "SELECT producer_event_id, produced_event_id FROM event_edges"
    ):
        edges.setdefault(int(producer), set()).add(int(produced))
    violations: List[Dict[str, Any]] = []
    for event_id, produced_json in conn.execute(
        "SELECT event_id, produced_ids_json FROM events"
    ):
        produced = set(json.loads(produced_json or "[]"))
        expected = edges.get(int(event_id), set())
        if produced != expected:
            violations.append(
                {
                    "location": f"event {event_id}",
                    "message": (
                        f"produced ids mismatch: attrs={sorted(produced)} "
                        f"edges={sorted(expected)}"
                    ),
                }
            )
    return violations


def _r10_event_time_non_decreasing(conn, ctx) -> List[Dict[str, Any]]:
    violations: List[Dict[str, Any]] = []
    prev: Optional[float] = None
    for event_id, ts_ms in conn.execute(
        "SELECT event_id, ts_ms FROM events ORDER BY seq"
    ):
        if prev is not None and ts_ms < prev:
            violations.append(
                {
                    "location": f"event {event_id}",
                    "message": f"ts regressed {prev:.6g} -> {ts_ms:.6g} ms",
                }
            )
        prev = ts_ms
    return violations


def _r11_produced_time_ge_producer(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        f"""
        SELECT e.producer_event_id || '->' || e.produced_event_id AS location,
               'produced earlier than producer' AS message
        FROM event_edges e
        JOIN events p ON p.event_id = e.producer_event_id
        JOIN events c ON c.event_id = e.produced_event_id
        WHERE c.ts_ms < p.ts_ms - {_TIME_TOLERANCE_MS}
        """,
    )


def _r12_request_span_present(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        """
        SELECT DISTINCT request_id AS location, 'no REQUEST span' AS message
        FROM span_requests
        WHERE request_id NOT IN (
          SELECT sr.request_id
          FROM span_requests sr JOIN spans s ON s.span_id = sr.span_id
          WHERE s.kind = 'REQUEST'
        )
        """,
    )


def _r13_request_attrs_complete(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        """
        SELECT span_id AS location, 'missing ttft/tpot/completed_at' AS message
        FROM spans
        WHERE kind = 'REQUEST'
          AND (json_extract(attrs_json, '$.ttft_ms') IS NULL
               OR json_extract(attrs_json, '$.tpot_ms') IS NULL
               OR json_extract(attrs_json, '$.completed_at') IS NULL)
        """,
    )


def _r14_dur_non_negative(conn, ctx) -> List[Dict[str, Any]]:
    return _violations(
        conn,
        "SELECT span_id AS location, 'dur_ms < 0' AS message "
        "FROM spans WHERE dur_ms < 0",
    )


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] * (1 - (pos - lo)) + values[hi] * (pos - lo)


def _r15_metrics_consistency(conn, ctx) -> List[Dict[str, Any]]:
    metrics_path = os.path.join(ctx.get("run_dir", ""), "system_metrics.json")
    if not metrics_path or not os.path.isfile(metrics_path):
        return []  # rule is skipped when the metrics file is absent
    with open(metrics_path, encoding="utf-8") as handle:
        metrics = json.load(handle)
    violations: List[Dict[str, Any]] = []

    expected_requests = metrics.get("simulation_metadata", {}).get("total_requests")
    actual_requests = conn.execute(
        "SELECT COUNT(*) FROM spans WHERE kind = 'REQUEST'"
    ).fetchone()[0]
    if expected_requests is not None and int(expected_requests) != actual_requests:
        violations.append(
            {
                "location": "request count",
                "message": f"trace={actual_requests} metrics={expected_requests}",
            }
        )

    ttft_values = [
        float(row["ttft"])
        for row in conn.execute(
            """
            SELECT json_extract(attrs_json, '$.ttft_ms') AS ttft
            FROM spans WHERE kind = 'REQUEST'
            """
        )
        if row["ttft"] is not None
    ]
    expected_ttft_p50 = metrics.get("ttft_statistics", {}).get("p50")
    if expected_ttft_p50 is not None and ttft_values:
        actual_p50 = _percentile(ttft_values, 0.5) or 0.0
        expected_p50 = float(expected_ttft_p50)
        if abs(actual_p50 - expected_p50) > 0.02 * max(1.0, expected_p50):
            violations.append(
                {
                    "location": "ttft p50",
                    "message": (
                        f"trace={actual_p50:.2f}ms metrics={expected_p50:.2f}ms"
                    ),
                }
            )

    preemptions = sum(
        int(row["preemptions"] or 0)
        for row in conn.execute(
            """
            SELECT json_extract(attrs_json, '$.preemption_count') AS preemptions
            FROM spans WHERE kind = 'REQUEST'
            """
        )
    )
    expected_preemptions = metrics.get("preemption_statistics", {}).get(
        "total_preemption_events"
    )
    if expected_preemptions is not None and int(expected_preemptions) != preemptions:
        violations.append(
            {
                "location": "preemption count",
                "message": f"trace={preemptions} metrics={expected_preemptions}",
            }
        )
    return violations


def _r16_layerwise_load_before_compute(conn, ctx) -> List[Dict[str, Any]]:
    """Layerwise: compute layer i must not start before load layer i ends."""
    return _violations(
        conn,
        f"""
        SELECT l.span_id AS location,
               'load layer ' || l.layer_id || ' ends after compute starts'
                 AS message
        FROM spans l
        JOIN spans c
          ON c.name = 'prefill_layer'
         AND c.layer_id = l.layer_id
        JOIN span_requests lr ON lr.span_id = l.span_id
        JOIN span_requests cr
          ON cr.span_id = c.span_id
         AND cr.request_id = lr.request_id
        WHERE l.name = 'kv_cache_load'
          AND l.layer_id IS NOT NULL
          AND c.ts_ms < l.end_ms - {_TIME_TOLERANCE_MS}
        """,
    )


def _r17_layerwise_compute_chain_serial(conn, ctx) -> List[Dict[str, Any]]:
    """Layerwise: per-batch compute layers must be strictly serial."""
    return _violations(
        conn,
        f"""
        SELECT c2.span_id AS location,
               'layer ' || c2.layer_id || ' starts before layer '
               || c1.layer_id || ' ends' AS message
        FROM spans c1
        JOIN spans c2
          ON c2.name = 'prefill_layer'
         AND c2.layer_id = c1.layer_id + 1
         AND c2.batch_id = c1.batch_id
         AND c2.replica_id = c1.replica_id
        WHERE c1.name = 'prefill_layer'
          AND c2.ts_ms < c1.end_ms - {_TIME_TOLERANCE_MS}
        """,
    )


def _r18_layerwise_load_layers_ordered(conn, ctx) -> List[Dict[str, Any]]:
    """Layerwise: per (request, replica, segment) loads must be layer-ordered
    and non-overlapping (serial on the same physical link)."""
    return _violations(
        conn,
        f"""
        SELECT l2.span_id AS location,
               'load layer ' || l2.layer_id || ' starts before layer '
               || l1.layer_id || ' ends' AS message
        FROM spans l1
        JOIN spans l2
          ON l2.name = 'kv_cache_load'
         AND l2.layer_id = l1.layer_id + 1
         AND l2.replica_id = l1.replica_id
         AND l2.cluster = l1.cluster
         AND json_extract(l2.attrs_json, '$.segment')
             = json_extract(l1.attrs_json, '$.segment')
        JOIN span_requests l1r ON l1r.span_id = l1.span_id
        JOIN span_requests l2r
          ON l2r.span_id = l2.span_id
         AND l2r.request_id = l1r.request_id
        WHERE l1.name = 'kv_cache_load'
          AND l1.layer_id IS NOT NULL
          AND l2.ts_ms < l1.end_ms - {_TIME_TOLERANCE_MS}
        """,
    )


def _r19_layerwise_layer_ids_in_range(conn, ctx) -> List[Dict[str, Any]]:
    """Layerwise: layer ids must be non-negative and below num_layers."""
    return _violations(
        conn,
        """
        SELECT span_id AS location,
               'layer_id ' || layer_id || ' out of range' AS message
        FROM spans
        WHERE name IN ('kv_cache_load', 'prefill_layer')
          AND layer_id IS NOT NULL
          AND (
            layer_id < 0
            OR (
              json_extract(attrs_json, '$.num_layers') IS NOT NULL
              AND layer_id >= CAST(
                  json_extract(attrs_json, '$.num_layers') AS INTEGER
              )
            )
          )
        """,
    )


def _r20_gc_event_parity(conn, ctx) -> List[Dict[str, Any]]:
    """GC: SSDGcStartEvent count == SSDGcEndEvent count == GC span count."""
    start_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM events WHERE event_type = 'SSDGcStartEvent'"
        ).fetchone()[0]
    )
    end_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM events WHERE event_type = 'SSDGcEndEvent'"
        ).fetchone()[0]
    )
    span_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM spans WHERE kind = 'GC'"
        ).fetchone()[0]
    )
    violations: List[Dict[str, Any]] = []
    if start_count != end_count:
        violations.append(
            {
                "location": "-",
                "message": (
                    f"SSDGcStartEvent={start_count} != "
                    f"SSDGcEndEvent={end_count}"
                ),
            }
        )
    if start_count != span_count:
        violations.append(
            {
                "location": "-",
                "message": (
                    f"GC spans={span_count} != GC start events={start_count}"
                ),
            }
        )
    return violations


def _r21_gc_span_attrs(conn, ctx) -> List[Dict[str, Any]]:
    """GC: every GC span carries stall_ms/domain_id and valid times."""
    return _violations(
        conn,
        """
        SELECT span_id AS location,
               'missing stall_ms/domain_id or invalid times' AS message
        FROM spans
        WHERE kind = 'GC'
          AND (json_extract(attrs_json, '$.stall_ms') IS NULL
               OR json_extract(attrs_json, '$.domain_id') IS NULL
               OR ts_ms < 0
               OR dur_ms < 0)
        """,
    )


def _r22_gc_blocked_transfers_end_after_gc(conn, ctx) -> List[Dict[str, Any]]:
    """GC (full_block): a blocked transfer must not end inside its GC window."""
    return _violations(
        conn,
        f"""
        SELECT s.span_id AS location,
               'blocked transfer ends before its GC window' AS message
        FROM spans s
        JOIN spans g
          ON g.kind = 'GC'
         AND g.replica_id = s.replica_id
         AND json_extract(g.attrs_json, '$.domain_id')
             = json_extract(s.attrs_json, '$.domain_id')
        WHERE json_extract(s.attrs_json, '$.gc_blocked') = 1
          AND json_extract(g.attrs_json, '$.gc_service_policy') = 'full_block'
          AND s.ts_ms >= g.ts_ms - {_TIME_TOLERANCE_MS}
          AND s.ts_ms < g.end_ms
          AND s.end_ms < g.end_ms - {_TIME_TOLERANCE_MS}
        """,
    )


def _r23_request_gc_wait_consistency(conn, ctx) -> List[Dict[str, Any]]:
    """GC: REQUEST span gc_wait_ms equals the sum of transfer gc_wait_ms."""
    rows = conn.execute(
        """
        SELECT sr.request_id AS request_id,
               COALESCE(SUM(json_extract(s.attrs_json, '$.gc_wait_ms')), 0)
                 AS sum_wait
        FROM span_requests sr
        JOIN spans s ON s.span_id = sr.span_id
        WHERE s.kind = 'TRANSFER'
          AND json_extract(s.attrs_json, '$.gc_wait_ms') IS NOT NULL
        GROUP BY sr.request_id
        """
    ).fetchall()
    violations: List[Dict[str, Any]] = []
    tolerance_ms = 0.05
    for row in rows:
        request_span = conn.execute(
            """
            SELECT json_extract(attrs_json, '$.gc_wait_ms') AS gc_wait
            FROM spans
            WHERE kind = 'REQUEST' AND span_id = ?
            """,
            (f"req:{row['request_id']}",),
        ).fetchone()
        if request_span is None or request_span["gc_wait"] is None:
            continue
        if (
            abs(float(request_span["gc_wait"]) - float(row["sum_wait"]))
            > tolerance_ms
        ):
            violations.append(
                {
                    "location": f"request {row['request_id']}",
                    "message": (
                        f"REQUEST gc_wait_ms={request_span['gc_wait']} != "
                        f"transfer sum={row['sum_wait']}"
                    ),
                }
            )
    return violations


def _r24_gc_zero_when_disabled(conn, ctx) -> List[Dict[str, Any]]:
    """GC: when system metrics report zero GC passes, trace must have none."""
    metrics_path = os.path.join(ctx.get("run_dir", ""), "system_metrics.json")
    if not os.path.isfile(metrics_path):
        return []
    with open(metrics_path, encoding="utf-8") as handle:
        metrics = json.load(handle)
    gc_stats = (
        metrics.get("multi_level_kv_cache_statistics", {}).get("ssd_gc") or {}
    )
    rps_gc_stats = (
        metrics.get("multi_level_kv_cache_statistics", {}).get("rps_gc") or {}
    )
    gc_count = int(gc_stats.get("ssd_gc_count", 0) or 0) + int(
        rps_gc_stats.get("ssd_gc_count", 0) or 0
    )
    if gc_count > 0:
        return []
    n_events = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM events
            WHERE event_type IN ('SSDGcStartEvent', 'SSDGcEndEvent')
            """
        ).fetchone()[0]
    )
    n_spans = int(
        conn.execute(
            "SELECT COUNT(*) FROM spans WHERE kind = 'GC'"
        ).fetchone()[0]
    )
    if n_events or n_spans:
        return [
            {
                "location": "-",
                "message": (
                    f"gc disabled in metrics but trace has {n_events} "
                    f"events / {n_spans} spans"
                ),
            }
        ]
    return []


def _r25_rps_layerwise_load_before_compute(conn, ctx) -> List[Dict[str, Any]]:
    """RPS layerwise: compute layer i must not start before the RPS load
    segment (rps_to_cpu / rps_to_gpu) of layer i ends."""
    return _violations(
        conn,
        f"""
        SELECT l.span_id AS location,
               'rps load layer ' || l.layer_id || ' ends after compute starts'
                 AS message
        FROM spans l
        JOIN spans c
          ON c.name = 'prefill_layer'
         AND c.layer_id = l.layer_id
        JOIN span_requests lr ON lr.span_id = l.span_id
        JOIN span_requests cr
          ON cr.span_id = c.span_id
         AND cr.request_id = lr.request_id
        WHERE l.name = 'kv_cache_load'
          AND l.layer_id IS NOT NULL
          AND json_extract(l.attrs_json, '$.tier') = 'rps'
          AND c.ts_ms < l.end_ms - {_TIME_TOLERANCE_MS}
        """,
    )


def _r26_rps_gc_blocked_transfers_end_after_gc(conn, ctx) -> List[Dict[str, Any]]:
    """RPS GC (full_block): a blocked RPS transfer must not end inside its
    per-server GC window. RPS GC spans carry domain_id=server_id; RPS
    transfer spans carry server_id."""
    return _violations(
        conn,
        f"""
        SELECT s.span_id AS location,
               'blocked RPS transfer ends before its GC window' AS message
        FROM spans s
        JOIN spans g
          ON g.kind = 'GC'
         AND g.replica_id = s.replica_id
         AND json_extract(g.attrs_json, '$.domain_id')
             = json_extract(s.attrs_json, '$.server_id')
        WHERE json_extract(s.attrs_json, '$.gc_blocked') = 1
          AND json_extract(s.attrs_json, '$.tier') = 'rps'
          AND json_extract(g.attrs_json, '$.gc_service_policy') = 'full_block'
          AND s.ts_ms >= g.ts_ms - {_TIME_TOLERANCE_MS}
          AND s.ts_ms < g.end_ms
          AND s.end_ms < g.end_ms - {_TIME_TOLERANCE_MS}
        """,
    )


RULES: List[Dict[str, Any]] = [
    {"id": "r1", "level": "error", "name": "meta_present", "check": _r1_meta_present},
    {"id": "r2", "level": "error", "name": "span_id_unique", "check": _r2_span_id_unique},
    {"id": "r3", "level": "error", "name": "parent_exists", "check": _r3_parent_exists},
    {"id": "r4", "level": "error", "name": "parent_is_stage", "check": _r4_parent_is_stage},
    {"id": "r5", "level": "warn", "name": "child_within_parent", "check": _r5_child_within_parent},
    {"id": "r6", "level": "error", "name": "event_id_unique", "check": _r6_event_id_unique},
    {"id": "r7", "level": "error", "name": "producer_exists", "check": _r7_producer_exists},
    {"id": "r8", "level": "error", "name": "produced_exists", "check": _r8_produced_exists},
    {"id": "r9", "level": "error", "name": "causality_closure", "check": _r9_causality_closure},
    {"id": "r10", "level": "error", "name": "event_time_non_decreasing", "check": _r10_event_time_non_decreasing},
    {"id": "r11", "level": "warn", "name": "produced_time_ge_producer", "check": _r11_produced_time_ge_producer},
    {"id": "r12", "level": "error", "name": "request_span_present", "check": _r12_request_span_present},
    {"id": "r13", "level": "warn", "name": "request_attrs_complete", "check": _r13_request_attrs_complete},
    {"id": "r14", "level": "warn", "name": "dur_non_negative", "check": _r14_dur_non_negative},
    {"id": "r15", "level": "warn", "name": "metrics_consistency", "check": _r15_metrics_consistency},
    {"id": "r16", "level": "error", "name": "layerwise_load_before_compute", "check": _r16_layerwise_load_before_compute},
    {"id": "r17", "level": "error", "name": "layerwise_compute_chain_serial", "check": _r17_layerwise_compute_chain_serial},
    {"id": "r18", "level": "warn", "name": "layerwise_load_layers_ordered", "check": _r18_layerwise_load_layers_ordered},
    {"id": "r19", "level": "warn", "name": "layerwise_layer_ids_in_range", "check": _r19_layerwise_layer_ids_in_range},
    {"id": "r20", "level": "error", "name": "gc_event_parity", "check": _r20_gc_event_parity},
    {"id": "r21", "level": "warn", "name": "gc_span_attrs", "check": _r21_gc_span_attrs},
    {"id": "r22", "level": "error", "name": "gc_blocked_transfers_end_after_gc", "check": _r22_gc_blocked_transfers_end_after_gc},
    {"id": "r23", "level": "warn", "name": "request_gc_wait_consistency", "check": _r23_request_gc_wait_consistency},
    {"id": "r24", "level": "error", "name": "gc_zero_when_disabled", "check": _r24_gc_zero_when_disabled},
    {"id": "r25", "level": "error", "name": "rps_layerwise_load_before_compute", "check": _r25_rps_layerwise_load_before_compute},
    {"id": "r26", "level": "error", "name": "rps_gc_blocked_transfers_end_after_gc", "check": _r26_rps_gc_blocked_transfers_end_after_gc},
]

RULE_BY_ID = {rule["id"]: rule for rule in RULES}


def run_checks(
    conn: sqlite3.Connection,
    run_dir: Optional[str] = None,
    rules: Optional[List[str]] = None,
    skip_rules: Optional[List[str]] = None,
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """Run the configured rules. Returns a list of result dicts."""
    ctx = {"run_dir": run_dir or ""}
    selected = RULES
    if rules:
        unknown = [rule_id for rule_id in rules if rule_id not in RULE_BY_ID]
        if unknown:
            raise ValueError(f"Unknown rule(s): {', '.join(unknown)}")
        selected = [RULE_BY_ID[rule_id] for rule_id in rules]
    if skip_rules:
        selected = [rule for rule in selected if rule["id"] not in set(skip_rules)]

    results: List[Dict[str, Any]] = []
    for rule in selected:
        violations = rule["check"](conn, ctx)
        skipped = rule["id"] == "r15" and not os.path.isfile(
            os.path.join(ctx["run_dir"], "system_metrics.json")
        )
        if skipped:
            status = "SKIP"
        elif violations and (rule["level"] == "error" or strict):
            status = "FAIL"
        elif violations:
            status = "WARN"
        else:
            status = "PASS"
        results.append(
            {
                "id": rule["id"],
                "level": rule["level"],
                "name": rule["name"],
                "status": status,
                "count": len(violations),
                "violations": violations,
            }
        )
    return results


def checks_failed(results: List[Dict[str, Any]]) -> bool:
    return any(result["status"] == "FAIL" for result in results)


def format_checks(results: List[Dict[str, Any]], show: int = 5) -> str:
    lines: List[str] = []
    for result in results:
        status = result["status"]
        label = result["id"] + " " + result["name"]
        if status == "PASS":
            lines.append(f"PASS [{label}]")
        elif status == "SKIP":
            lines.append(f"SKIP [{label}]: system_metrics.json not found")
        elif status == "WARN":
            lines.append(f"WARN [{label}]: {result['count']} violation(s)")
        else:
            lines.append(f"FAIL [{label}]: {result['count']} violation(s)")
        for violation in result["violations"][:show]:
            lines.append(
                f"    {violation.get('location', '-')}: {violation.get('message', '')}"
            )
        if result["count"] > show:
            lines.append(f"    ... and {result['count'] - show} more")
    return "\n".join(lines)


def write_trace_check_report(
    trace_path: str,
    output_path: Optional[str] = None,
    show: int = 10,
) -> Dict[str, Any]:
    """Build the trace database, run all checks, and write trace_checks.json.

    Used by the simulator post-run hook and by scripts. Returns the payload
    dict (including the written path under ``path``).
    """
    from frontier.trace.db import connect_database

    run_dir = os.path.dirname(trace_path)
    conn = connect_database(trace_path)
    try:
        results = run_checks(conn, run_dir=run_dir)
    finally:
        conn.close()

    if output_path is None:
        output_path = os.path.join(run_dir, "trace_checks.json")
    payload = {
        "path": output_path,
        "trace": os.path.basename(trace_path),
        "summary": {result["id"]: result["status"] for result in results},
        "failed": [result["id"] for result in results if result["status"] == "FAIL"],
        "warned": [result["id"] for result in results if result["status"] == "WARN"],
        "results": [
            {
                "id": result["id"],
                "level": result["level"],
                "name": result["name"],
                "status": result["status"],
                "count": result["count"],
                "violations": result["violations"][:show],
            }
            for result in results
        ],
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload
