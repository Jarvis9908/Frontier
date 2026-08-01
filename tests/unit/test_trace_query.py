"""Unit tests for the query subcommand (Phase 3.2)."""

from __future__ import annotations

import json

from frontier.trace.__main__ import main as trace_main
from frontier.trace.db import connect_database
from frontier.trace.query import run_query, validate_select
from trace_sample_data import sample_records


def _write_trace(tmp_path):
    path = tmp_path / "frontier_trace.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for record in sample_records():
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return str(path)


def test_validate_select():
    assert validate_select("SELECT * FROM spans")
    assert validate_select("  WITH x AS (SELECT 1) SELECT * FROM x")
    assert not validate_select("INSERT INTO meta VALUES ('a','b')")
    assert not validate_select("DELETE FROM spans")


def test_run_query_columns_and_rows(tmp_path):
    trace_path = _write_trace(tmp_path)
    conn = connect_database(trace_path)
    try:
        columns, rows, truncated = run_query(
            conn, "SELECT event_id, event_type FROM events ORDER BY event_id", limit=0
        )
        assert columns == ["event_id", "event_type"]
        assert len(rows) == 220
        assert not truncated

        columns, rows, truncated = run_query(
            conn,
            "SELECT span_id FROM spans WHERE kind='OP' ORDER BY span_id",
            limit=10,
        )
        assert len(rows) == 10
        assert truncated
    finally:
        conn.close()


def test_query_cli_formats(tmp_path, capsys):
    trace_path = _write_trace(tmp_path)

    assert (
        trace_main(
            ["query", trace_path, "SELECT COUNT(*) AS n FROM spans", "--format", "json"]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] == [[45]]

    assert (
        trace_main(
            [
                "query",
                trace_path,
                "SELECT name FROM spans WHERE kind='OP' ORDER BY name LIMIT 1",
                "--format",
                "csv",
            ]
        )
        == 0
    )
    assert "name\n" in capsys.readouterr().out


def test_query_cli_rejects_non_select(tmp_path, capsys):
    trace_path = _write_trace(tmp_path)
    assert trace_main(["query", trace_path, "DELETE FROM spans"]) == 2
    assert "Only SELECT" in capsys.readouterr().err


def test_query_cli_missing_file(tmp_path, capsys):
    assert trace_main(["query", str(tmp_path / "missing.jsonl"), "SELECT 1"]) == 2


def test_query_cli_bad_limit(tmp_path):
    trace_path = _write_trace(tmp_path)
    assert trace_main(["query", trace_path, "SELECT 1", "--limit", "-5"]) == 2
