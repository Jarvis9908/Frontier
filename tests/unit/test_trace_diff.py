"""Unit tests for the diff subcommand (Phase 3.4)."""

from __future__ import annotations

import json

from frontier.trace.__main__ import main as trace_main
from frontier.trace.db import connect_database
from frontier.trace.diff import compare_runs
from trace_sample_data import sample_records


def _write_trace(tmp_path, name, records) -> str:
    path = tmp_path / name
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return str(path)


def _load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _save(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def test_diff_same_run_is_empty(tmp_path):
    trace_path = _write_trace(tmp_path, "a.jsonl", sample_records())
    conn_a = connect_database(trace_path)
    conn_b = connect_database(trace_path)
    try:
        result = compare_runs(conn_a, conn_b)
        assert result["first_divergence"] is None
        assert all(row["abs_delta"] == 0 for row in result["op_diffs"])
        assert all(
            counts["A"] == counts["B"]
            for counts in result["span_counts"].values()
        )
        assert all(
            values["delta_pct"] == "0.0%"
            for stats in result["latency_diffs"].values()
            for values in stats.values()
        )
    finally:
        conn_a.close()
        conn_b.close()


def test_diff_detects_op_and_event_changes(tmp_path):
    path_a = _write_trace(tmp_path, "a.jsonl", sample_records())
    records = _load(path_a)
    for record in records:
        if (
            record.get("type") == "span"
            and record["span"]["kind"] == "OP"
            and record["span"]["name"] == "mlp_down_proj"
            and record["span"]["batch_id"] == 0
        ):
            record["span"]["dur_ms"] = 80.0
        if record.get("type") == "event" and record["event"]["event_id"] == 100:
            record["event"]["event_type"] = "ClusterScheduleEvent"
    path_b = _write_trace(tmp_path, "b.jsonl", records)

    conn_a = connect_database(path_a)
    conn_b = connect_database(path_b)
    try:
        result = compare_runs(conn_a, conn_b)
        mlp = next(
            row for row in result["op_diffs"] if row["name"] == "mlp_down_proj"
        )
        assert mlp["totalA_ms"] == 8 * 50.0
        assert mlp["totalB_ms"] == 6 * 50.0 + 2 * 80.0
        assert result["first_divergence"]["index"] == 99  # event 100 (0-based)
    finally:
        conn_a.close()
        conn_b.close()


def test_diff_cli(tmp_path, capsys):
    path_a = _write_trace(tmp_path, "a.jsonl", sample_records())
    assert trace_main(["diff", path_a, path_a]) == 0
    out = capsys.readouterr().out
    assert "== Overview ==" in out
    assert "no divergence" in out

    assert trace_main(["diff", str(tmp_path / "missing.jsonl"), path_a]) == 2
