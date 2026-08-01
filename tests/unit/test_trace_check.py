"""Unit tests for the check subcommand (Phase 3.3)."""

from __future__ import annotations

import json

from frontier.trace.__main__ import main as trace_main
from frontier.trace.check import checks_failed, run_checks
from frontier.trace.db import connect_database
from trace_sample_data import sample_records


def _write_trace(tmp_path, records=None) -> str:
    path = tmp_path / "frontier_trace.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for record in records if records is not None else sample_records():
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return str(path)


def _load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _save(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def _statuses(results):
    return {result["id"]: result["status"] for result in results}


def test_clean_sample_passes(tmp_path):
    trace_path = _write_trace(tmp_path)
    conn = connect_database(trace_path)
    try:
        results = run_checks(conn, run_dir=str(tmp_path))
        statuses = _statuses(results)
        for rule_id in (
            "r1",
            "r2",
            "r3",
            "r4",
            "r6",
            "r7",
            "r8",
            "r9",
            "r10",
            "r12",
        ):
            assert statuses[rule_id] == "PASS", (rule_id, statuses)
        assert statuses["r15"] == "SKIP"  # no system_metrics.json
        assert not checks_failed(results)
    finally:
        conn.close()


def test_missing_parent_fails_r3(tmp_path):
    trace_path = _write_trace(tmp_path)
    records = _load(trace_path)
    for record in records:
        if record.get("type") == "span" and record["span"]["kind"] == "OP":
            record["span"]["parent_span_id"] = "stage:missing"
            break
    _save(trace_path, records)

    conn = connect_database(trace_path)
    try:
        results = run_checks(conn, run_dir=str(tmp_path))
        statuses = _statuses(results)
        assert statuses["r3"] == "FAIL"
        assert checks_failed(results)
    finally:
        conn.close()


def test_dangling_causality_fails_r7_r8(tmp_path):
    trace_path = _write_trace(tmp_path)
    records = _load(trace_path)
    for record in records:
        if record.get("type") == "event":
            if record["event"]["event_id"] == 5:
                record["event"]["producer_event_id"] = 99999
            if record["event"]["event_id"] == 10:
                record["event"]["produced_event_ids"] = [99999]
    _save(trace_path, records)

    conn = connect_database(trace_path)
    try:
        results = run_checks(conn, run_dir=str(tmp_path))
        statuses = _statuses(results)
        assert statuses["r7"] == "FAIL"
        assert statuses["r8"] == "FAIL"
    finally:
        conn.close()


def test_time_regression_fails_r10(tmp_path):
    trace_path = _write_trace(tmp_path)
    records = _load(trace_path)
    for record in records:
        if record.get("type") == "event" and record["event"]["event_id"] == 100:
            record["event"]["time"] = 0.0001  # earlier than event 99
    _save(trace_path, records)

    conn = connect_database(trace_path)
    try:
        results = run_checks(conn, run_dir=str(tmp_path))
        assert _statuses(results)["r10"] == "FAIL"
    finally:
        conn.close()


def test_strict_promotes_warn(tmp_path):
    trace_path = _write_trace(tmp_path)
    records = _load(trace_path)
    for record in records:
        if record.get("type") == "span" and record["span"]["kind"] == "OP":
            record["span"]["ts"] = -1.0  # before parent stage start
            break
    _save(trace_path, records)

    conn = connect_database(trace_path)
    try:
        results = run_checks(conn, run_dir=str(tmp_path))
        assert _statuses(results)["r5"] == "WARN"
        assert not checks_failed(results)

        strict_results = run_checks(conn, run_dir=str(tmp_path), strict=True)
        assert _statuses(strict_results)["r5"] == "FAIL"
        assert checks_failed(strict_results)
    finally:
        conn.close()


def test_check_cli_exit_codes(tmp_path, capsys):
    clean = _write_trace(tmp_path)
    assert trace_main(["check", clean]) == 0
    assert "PASS" in capsys.readouterr().out

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    corrupt = _write_trace(corrupt_dir)
    records = _load(corrupt)
    for record in records:
        if record.get("type") == "event":
            record["event"]["producer_event_id"] = 12345
    _save(corrupt, records)
    assert trace_main(["check", corrupt]) == 1
    assert "FAIL [r7 " in capsys.readouterr().out

    assert trace_main(["check", corrupt, "--rules", "r3"]) == 0
    assert trace_main(["check", clean, "--rules", "nope"]) == 2
