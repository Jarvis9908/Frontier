"""diff subcommand: compare two trace runs."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, List, Optional, Tuple


def _overview(conn: sqlite3.Connection) -> Dict[str, Any]:
    counts = dict(
        conn.execute("SELECT kind, COUNT(*) FROM spans GROUP BY kind").fetchall()
    )
    request_count = counts.get("REQUEST", 0)
    span_total = sum(counts.values())
    event_total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    time_row = conn.execute(
        "SELECT MIN(ts_ms), MAX(end_ms) FROM spans"
    ).fetchone()
    return {
        "spans": span_total,
        "events": event_total,
        "requests": request_count,
        "counts": counts,
        "range": (time_row[0], time_row[1]) if time_row[0] is not None else None,
    }


def _op_aggregate(conn: sqlite3.Connection) -> Dict[str, Tuple[int, float]]:
    return {
        name: (count, total_ms)
        for name, count, total_ms in conn.execute(
            """
            SELECT name, COUNT(*), SUM(dur_ms)
            FROM spans WHERE kind IN ('OP', 'COMM')
            GROUP BY name
            """
        )
    }


def _event_counts(conn: sqlite3.Connection) -> Dict[str, int]:
    return dict(
        conn.execute(
            "SELECT event_type, COUNT(*) FROM events GROUP BY event_type"
        ).fetchall()
    )


def _event_sequence(conn: sqlite3.Connection) -> List[Tuple[int, str, float]]:
    return [
        (event_id, event_type, ts_ms)
        for event_id, event_type, ts_ms in conn.execute(
            "SELECT event_id, event_type, ts_ms FROM events "
            "ORDER BY ts_ms, event_id"
        )
    ]


def _request_stats(conn: sqlite3.Connection) -> Dict[str, Dict[str, float]]:
    def percentile(values: List[float], pct: float) -> float:
        if not values:
            return 0.0
        values = sorted(values)
        pos = (len(values) - 1) * pct
        lo = int(pos)
        hi = min(lo + 1, len(values) - 1)
        return values[lo] * (1 - (pos - lo)) + values[hi] * (pos - lo)

    rows = conn.execute(
        """
        SELECT ts_ms,
               json_extract(attrs_json, '$.ttft_ms') AS ttft,
               json_extract(attrs_json, '$.tpot_ms') AS tpot,
               json_extract(attrs_json, '$.completed_at') AS completed_at
        FROM spans WHERE kind = 'REQUEST'
        """
    ).fetchall()
    ttft = [float(r["ttft"]) for r in rows if r["ttft"] is not None]
    tpot = [float(r["tpot"]) for r in rows if r["tpot"] is not None]
    e2e = [
        (float(r["completed_at"]) * 1000.0 - float(r["ts_ms"]))
        for r in rows
        if r["completed_at"] is not None
    ]
    return {
        "ttft_ms": {"avg": _mean(ttft), "p50": percentile(ttft, 0.5), "p95": percentile(ttft, 0.95)},
        "tpot_ms": {"avg": _mean(tpot), "p50": percentile(tpot, 0.5), "p95": percentile(tpot, 0.95)},
        "e2e_ms": {"avg": _mean(e2e), "p50": percentile(e2e, 0.5), "p95": percentile(e2e, 0.95)},
    }


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _pct_delta(a: float, b: float) -> str:
    if a == b:
        return "0.0%"
    if a == 0:
        return "new"
    if b == 0:
        return "removed"
    return f"{(b - a) / a * 100:+.1f}%"


def _first_divergence(
    seq_a: List[Tuple[int, str, float]],
    seq_b: List[Tuple[int, str, float]],
) -> Optional[int]:
    for index, (event_a, event_b) in enumerate(zip(seq_a, seq_b)):
        if event_a != event_b:
            return index
    if len(seq_a) != len(seq_b):
        return min(len(seq_a), len(seq_b))
    return None


def compare_runs(
    conn_a: sqlite3.Connection,
    conn_b: sqlite3.Connection,
    top: int = 20,
) -> Dict[str, Any]:
    overview_a, overview_b = _overview(conn_a), _overview(conn_b)
    ops_a, ops_b = _op_aggregate(conn_a), _op_aggregate(conn_b)
    events_a, events_b = _event_counts(conn_a), _event_counts(conn_b)
    seq_a, seq_b = _event_sequence(conn_a), _event_sequence(conn_b)
    stats_a, stats_b = _request_stats(conn_a), _request_stats(conn_b)

    op_names = set(ops_a) | set(ops_b)
    op_diffs = []
    for name in op_names:
        count_a, total_a = ops_a.get(name, (0, 0.0))
        count_b, total_b = ops_b.get(name, (0, 0.0))
        op_diffs.append(
            {
                "name": name,
                "countA": count_a,
                "countB": count_b,
                "totalA_ms": round(total_a, 2),
                "totalB_ms": round(total_b, 2),
                "delta_pct": _pct_delta(total_a, total_b),
                "abs_delta": abs(total_b - total_a),
            }
        )
    op_diffs.sort(key=lambda row: row["abs_delta"], reverse=True)

    divergence_index = _first_divergence(seq_a, seq_b)
    divergence = None
    if divergence_index is not None:
        divergence = {
            "index": divergence_index,
            "contextA": seq_a[max(0, divergence_index - 2): divergence_index + 3],
            "contextB": seq_b[max(0, divergence_index - 2): divergence_index + 3],
        }

    event_type_diffs = {
        name: {
            "countA": events_a.get(name, 0),
            "countB": events_b.get(name, 0),
        }
        for name in set(events_a) | set(events_b)
    }

    latency_diffs = {}
    for metric in ("ttft_ms", "tpot_ms", "e2e_ms"):
        latency_diffs[metric] = {
            key: {
                "A": stats_a[metric][key],
                "B": stats_b[metric][key],
                "delta_pct": _pct_delta(stats_a[metric][key], stats_b[metric][key]),
            }
            for key in ("avg", "p50", "p95")
        }

    return {
        "overview": {"A": overview_a, "B": overview_b},
        "span_counts": {
            name: {
                "A": overview_a["counts"].get(name, 0),
                "B": overview_b["counts"].get(name, 0),
            }
            for name in sorted(set(overview_a["counts"]) | set(overview_b["counts"]))
        },
        "op_diffs": op_diffs[:top],
        "event_type_diffs": dict(sorted(event_type_diffs.items())),
        "first_divergence": divergence,
        "latency_diffs": latency_diffs,
    }


def _fmt_ms(value: Optional[float]) -> str:
    return "-" if value is None else f"{value:.2f}ms"


def format_diff(result: Dict[str, Any]) -> str:
    lines: List[str] = []
    overview_a = result["overview"]["A"]
    overview_b = result["overview"]["B"]
    lines.append("== Overview ==")
    lines.append(
        f"runA: spans={overview_a['spans']} events={overview_a['events']} "
        f"requests={overview_a['requests']}"
    )
    lines.append(
        f"runB: spans={overview_b['spans']} events={overview_b['events']} "
        f"requests={overview_b['requests']}"
    )
    lines.append("")
    lines.append("== Span counts by kind ==")
    lines.append(f"{'kind':<10} {'A':>8} {'B':>8} {'delta':>6}")
    for kind, counts in result["span_counts"].items():
        delta = counts["B"] - counts["A"]
        lines.append(f"{kind:<10} {counts['A']:>8} {counts['B']:>8} {delta:>6}")
    lines.append("")
    lines.append("== Operator aggregate diff ==")
    lines.append(
        f"{'name':<32} {'cntA':>5} {'cntB':>5} {'totalA_ms':>10} "
        f"{'totalB_ms':>10} {'d%':>8}"
    )
    for row in result["op_diffs"]:
        lines.append(
            f"{row['name']:<32} {row['countA']:>5} {row['countB']:>5} "
            f"{row['totalA_ms']:>10.2f} {row['totalB_ms']:>10.2f} "
            f"{row['delta_pct']:>8}"
        )
    lines.append("")
    lines.append("== Event sequence ==")
    for name, counts in result["event_type_diffs"].items():
        delta = counts["countB"] - counts["countA"]
        if delta:
            lines.append(f"  {name}: {counts['countA']} -> {counts['countB']} (delta {delta:+d})")
    divergence = result["first_divergence"]
    if divergence is None:
        lines.append("  no divergence: event sequences are identical")
    else:
        lines.append(f"  first divergence at event index {divergence['index']}")
        for event in divergence["contextA"]:
            lines.append(f"    A: {event[1]} #{event[0]} t={event[2]:.3f}ms")
        for event in divergence["contextB"]:
            lines.append(f"    B: {event[1]} #{event[0]} t={event[2]:.3f}ms")
    lines.append("")
    lines.append("== Request latency ==")
    lines.append(f"{'metric':<8} {'stat':<5} {'A':>12} {'B':>12} {'d%':>8}")
    for metric, stats in result["latency_diffs"].items():
        for key, values in stats.items():
            lines.append(
                f"{metric:<8} {key:<5} {_fmt_ms(values['A']):>12} "
                f"{_fmt_ms(values['B']):>12} {values['delta_pct']:>8}"
            )
    return "\n".join(lines)
