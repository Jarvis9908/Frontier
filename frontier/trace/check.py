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
