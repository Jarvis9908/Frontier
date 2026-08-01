"""Unit tests for the self-contained HTML trace report (Phase 2)."""

from __future__ import annotations

import json
import os

from frontier.trace.__main__ import main as trace_main
from frontier.trace.report import build_report
from frontier.trace.report.data import build_report_data
from frontier.trace.schema import EventRecord, SpanRecord


def _sample_records():
    stage = SpanRecord(
        span_id="stage:MONOLITHIC:0:1:0",
        kind="STAGE",
        name="stage:0",
        ts=0.5,
        dur_ms=10.0,
        cluster="MONOLITHIC",
        replica_id=0,
        stage_id=0,
        batch_id=1,
        request_ids=["0"],
        attrs={"model_time_ms": 10.0, "num_tokens": 64},
    )
    op = SpanRecord(
        span_id="op:MONOLITHIC:0:1:0:0",
        kind="OP",
        name="attn_pre_proj",
        ts=0.5,
        dur_ms=4.0,
        parent_span_id=stage.span_id,
        cluster="MONOLITHIC",
        replica_id=0,
        stage_id=0,
        layer_id=2,
        batch_id=1,
        request_ids=["0"],
        attrs={
            "op_type": "COMPUTE",
            "num_tokens": [64],
            "tensor_shape": {"input": [64, 4096], "output": [64, 6144]},
        },
    )
    transfer = SpanRecord(
        span_id="transfer:PREFILL:1:0",
        kind="TRANSFER",
        name="kv_cache_transfer",
        ts=0.8,
        dur_ms=3.0,
        cluster="PREFILL",
        replica_id=0,
        batch_id=1,
        request_ids=["0"],
        target_cluster="DECODE",
        attrs={"kv_cache_size_bytes": 12345},
    )
    request = SpanRecord(
        span_id="req:0",
        kind="REQUEST",
        name="request:0",
        ts=0.2,
        dur_ms=500.0,
        request_ids=["0"],
        attrs={"ttft_ms": 10.0, "tpot_ms": 3.0, "completed_at": 0.7},
    )
    ev1 = EventRecord(
        event_id=1,
        time=0.2,
        event_type="RequestArrivalEvent",
        produced_event_ids=[2],
        handle_duration_ms=0.01,
        attrs={"request_id": 0},
    )
    ev2 = EventRecord(
        event_id=2,
        time=0.2,
        event_type="GlobalScheduleEvent",
        producer_event_id=1,
        produced_event_ids=[3],
        handle_duration_ms=0.02,
        attrs={},
    )
    ev3 = EventRecord(
        event_id=3,
        time=0.21,
        event_type="ClusterScheduleEvent",
        producer_event_id=2,
        handle_duration_ms=0.03,
        attrs={},
    )
    records = [
        {"type": "meta", "version": 1, "simulation_info": {"sys_arch": "co-location"}},
        op.to_dict(),
        stage.to_dict(),
        transfer.to_dict(),
        request.to_dict(),
        ev1.to_dict(),
        ev2.to_dict(),
        ev3.to_dict(),
    ]
    return records


def _write_trace(tmp_path, records):
    path = tmp_path / "frontier_trace.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return str(path)


def test_build_report_data_compact_encoding():
    data = build_report_data(_sample_records())

    assert data["version"] == 1
    assert data["stats"]["counts"]["REQUEST"] == 1
    assert data["stats"]["counts"]["STAGE"] == 1
    assert data["stats"]["counts"]["OP"] == 1
    assert data["stats"]["counts"]["TRANSFER"] == 1
    assert data["stats"]["eventTotal"] == 3

    spans = data["spans"]
    assert len(spans) == 4
    by_kind = {KIND: [s for s in spans if s[0] == i] for i, KIND in enumerate(("REQUEST", "STAGE", "OP", "COMM", "TRANSFER"))}
    assert len(by_kind["STAGE"]) == 1
    assert len(by_kind["OP"]) == 1

    # OP parent index must point at the STAGE span.
    op_row = by_kind["OP"][0]
    stage_row = by_kind["STAGE"][0]
    assert spans[op_row[9]] is stage_row

    # REQUEST entries carry the span index into the spans array.
    assert len(data["requests"]) == 1
    request_entry = data["requests"][0]
    assert request_entry["name"] == "request:0"
    assert spans[request_entry["span_idx"]][0] == 0

    # Event causality: event 1 produces event 2; event 3's producer is event 2.
    events = data["events"]
    by_id = {row[0]: row for row in events}
    assert by_id[2][3] == 0  # producer of event 2 is events[0] (event 1)
    produced_1 = data["producedIndices"][by_id[1][4]:by_id[1][5]]
    assert produced_1 == [1]
    assert by_id[3][3] == 1


def test_attrs_summary_vs_full():
    summary = build_report_data(_sample_records(), attrs_mode="summary")
    full = build_report_data(_sample_records(), attrs_mode="full")

    # spans[0] is the OP row (records are ordered op-first like the simulator).
    summary_attrs = json.loads(summary["attrs"][summary["spans"][0][11]])
    full_attrs = json.loads(full["attrs"][full["spans"][0][11]])
    assert "num_tokens" in summary_attrs
    assert "tensor_shape" not in summary_attrs
    assert "tensor_shape" in full_attrs


def test_build_report_html(tmp_path):
    trace_path = _write_trace(tmp_path, _sample_records())
    report_path = build_report(trace_path, output_path=str(tmp_path / "out.html"))

    assert os.path.isfile(report_path)
    with open(report_path, encoding="utf-8") as handle:
        html = handle.read()
    assert "__FRONTIER_TRACE_DATA__" not in html
    assert "__FRONTIER_TITLE__" not in html
    assert html.count("<script") >= 2

    payload = html.split(
        '<script id="trace-data" type="application/json">', 1
    )[1].split("</script>", 1)[0]
    data = json.loads(payload)
    assert data["stats"]["eventTotal"] == 3
    assert len(data["spans"]) == 4


def test_report_cli(tmp_path):
    trace_path = _write_trace(tmp_path, _sample_records())
    output = tmp_path / "cli_report.html"
    assert trace_main(["report", trace_path, "--output", str(output)]) == 0
    assert output.is_file()

    assert trace_main(["report", str(tmp_path / "missing.jsonl")]) == 2


def test_report_invalid_attrs_mode(tmp_path):
    trace_path = _write_trace(tmp_path, _sample_records())
    try:
        build_report(trace_path, attrs_mode="bad")
    except ValueError:
        return
    raise AssertionError("expected ValueError for invalid attrs_mode")
