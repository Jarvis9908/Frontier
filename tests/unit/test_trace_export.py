"""Unit tests for standard-format exporters."""

from __future__ import annotations

import json
import os

import pytest

from frontier.trace.__main__ import main as trace_main
from frontier.trace.export.csv import write_events_csv, write_spans_csv
from frontier.trace.export.perfetto import EVENTS_PID, REQUESTS_PID, to_perfetto
from frontier.trace.export.speedscope import to_speedscope
from frontier.trace.schema import EventRecord, SpanRecord


def _assert_evented_stack_valid(profile):
    """Speedscope's evented format is a strict LIFO call stack."""
    stack = []
    prev_at = None
    for event in profile["events"]:
        at = event["at"]
        assert prev_at is None or at >= prev_at
        prev_at = at
        if event["type"] == "O":
            stack.append(event["frame"])
        else:
            assert stack, f"close without open at {at}"
            assert stack.pop() == event["frame"], (
                f"close of frame {event['frame']} at {at} while "
                f"frame {stack[-1] if stack else None} is on top"
            )
    assert not stack, "unbalanced open events"


def _sample_records():
    records = []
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
        request_ids=["0", "1"],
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
        request_ids=["0", "1"],
        attrs={"op_type": "COMPUTE"},
    )
    request = SpanRecord(
        span_id="req:0",
        kind="REQUEST",
        name="request:0",
        ts=0.2,
        dur_ms=500.0,
        request_ids=["0"],
        attrs={"ttft_ms": 10.0},
    )
    event = EventRecord(
        event_id=1,
        time=0.2,
        event_type="RequestArrivalEvent",
        produced_event_ids=[2, 3],
        handle_duration_ms=0.01,
        attrs={"time": 0.2, "event_type": "RequestArrivalEvent"},
    )
    records.append(stage.to_dict())
    records.append(op.to_dict())
    records.append(request.to_dict())
    records.append(event.to_dict())
    return records


def test_to_perfetto_structure():
    perfetto = to_perfetto(_sample_records())
    events = perfetto["traceEvents"]

    x_events = [e for e in events if e["ph"] == "X"]
    assert len(x_events) == 2
    stage_event = next(e for e in x_events if e["name"] == "stage:0")
    assert stage_event["ts"] == 0.5 * 1e6
    assert stage_event["dur"] == 10.0 * 1e3
    assert stage_event["pid"] == 0
    assert stage_event["tid"] == 0
    assert stage_event["cat"] == "stage"
    assert stage_event["args"]["span_id"] == "stage:MONOLITHIC:0:1:0"
    assert stage_event["args"]["request_ids"] == ["0", "1"]

    op_event = next(e for e in x_events if e["name"] == "attn_pre_proj")
    assert op_event["tid"] == 2  # per-layer lane
    assert op_event["args"]["parent_span_id"] == "stage:MONOLITHIC:0:1:0"

    begin = next(e for e in events if e["ph"] == "b")
    end = next(e for e in events if e["ph"] == "e")
    assert begin["id"] == end["id"] == "req:0"
    assert begin["pid"] == REQUESTS_PID
    assert end["ts"] - begin["ts"] == 500.0 * 1e3

    instant = next(e for e in events if e["ph"] == "i")
    assert instant["pid"] == EVENTS_PID
    assert instant["name"] == "RequestArrivalEvent"
    assert instant["args"]["event_id"] == 1
    assert instant["args"]["produced_event_ids"] == [2, 3]

    # metadata: events lane + requests lane + one replica lane
    metadata = [e for e in events if e["ph"] == "M"]
    assert len(metadata) == 3
    # events sorted by ts
    ts_values = [e["ts"] for e in events if e["ph"] != "M"]
    assert ts_values == sorted(ts_values)


def test_to_speedscope_structure():
    speedscope = to_speedscope(_sample_records())
    assert speedscope["$schema"].startswith("https://www.speedscope.app")
    assert len(speedscope["profiles"]) == 1
    profile = speedscope["profiles"][0]
    assert profile["name"] == "MONOLITHIC:replica0"
    assert profile["unit"] == "milliseconds"

    opens = [e for e in profile["events"] if e["type"] == "O"]
    closes = [e for e in profile["events"] if e["type"] == "C"]
    assert len(opens) == len(closes) == 2  # stage + op
    assert opens[0]["at"] == 0.5 * 1000.0
    assert sorted(e["at"] for e in closes) == [504.0, 510.0]
    frame_names = [f["name"] for f in speedscope["shared"]["frames"]]
    assert set(frame_names) == {"stage:0", "attn_pre_proj"}
    # REQUEST spans are excluded
    assert "request:0" not in frame_names
    _assert_evented_stack_valid(profile)


def test_to_speedscope_op_record_before_stage_record():
    """Trace records may arrive op-first; the evented stream must still be
    parent-before-child (this is the real JSONL ordering from the simulator)."""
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
        attrs={"model_time_ms": 10.0},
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
        batch_id=1,
        request_ids=["0"],
        attrs={"op_type": "COMPUTE"},
    )
    speedscope = to_speedscope([op.to_dict(), stage.to_dict()])
    profile = speedscope["profiles"][0]
    _assert_evented_stack_valid(profile)
    # The stage must open before its op even though the op record came first.
    frame_names = [f["name"] for f in speedscope["shared"]["frames"]]
    opens = [e for e in profile["events"] if e["type"] == "O"]
    assert frame_names[opens[0]["frame"]] == "stage:0"
    assert frame_names[opens[1]["frame"]] == "attn_pre_proj"


def test_to_speedscope_back_to_back_stages_same_timestamp():
    """A stage ends at the exact timestamp the next stage starts; closes must
    be emitted before opens at the shared boundary."""
    records = []
    for batch in range(2):
        stage = SpanRecord(
            span_id=f"stage:MONOLITHIC:0:{batch}:0",
            kind="STAGE",
            name=f"stage:{batch}",
            ts=0.5 + batch * 0.01,
            dur_ms=10.0,
            cluster="MONOLITHIC",
            replica_id=0,
            stage_id=0,
            batch_id=batch,
            request_ids=[str(batch)],
            attrs={"model_time_ms": 10.0},
        )
        op = SpanRecord(
            span_id=f"op:MONOLITHIC:0:{batch}:0:0",
            kind="OP",
            name="input_layernorm",
            ts=0.5 + batch * 0.01,
            dur_ms=10.0,
            parent_span_id=stage.span_id,
            cluster="MONOLITHIC",
            replica_id=0,
            stage_id=0,
            batch_id=batch,
            request_ids=[str(batch)],
            attrs={"op_type": "COMPUTE"},
        )
        records.append(op.to_dict())
        records.append(stage.to_dict())
    speedscope = to_speedscope(records)
    profile = speedscope["profiles"][0]
    _assert_evented_stack_valid(profile)
    # stage1 (batch 1) starts exactly when stage0 (batch 0) ends.
    starts = [e for e in profile["events"] if e["type"] == "O"]
    ends = [e for e in profile["events"] if e["type"] == "C"]
    assert starts[2]["at"] == ends[1]["at"]


def test_csv_export(tmp_path):
    records = _sample_records()
    spans_path = tmp_path / "spans.csv"
    events_path = tmp_path / "events.csv"
    write_spans_csv(records, str(spans_path))
    write_events_csv(records, str(events_path))

    with open(spans_path, encoding="utf-8") as handle:
        lines = handle.readlines()
    assert lines[0].strip().split(",")[0] == "span_id"
    assert len(lines) == 4  # header + 3 spans
    assert "0|1" in lines[1]  # request_ids joined with |

    with open(events_path, encoding="utf-8") as handle:
        event_lines = handle.readlines()
    assert len(event_lines) == 2  # header + 1 event
    assert "RequestArrivalEvent" in event_lines[1]


def test_export_run_and_cli(tmp_path):
    trace_file = tmp_path / "frontier_trace.jsonl"
    with open(trace_file, "w", encoding="utf-8") as handle:
        for record in _sample_records():
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    output_dir = tmp_path / "out"
    assert (
        trace_main(
            ["export", str(trace_file), "--format", "perfetto", "--output", str(output_dir)]
        )
        == 0
    )
    assert (output_dir / "perfetto_trace.json").is_file()
    assert not (output_dir / "spans.csv").exists()

    assert trace_main(["export", str(tmp_path / "missing.jsonl")]) == 2
    with pytest.raises(SystemExit):
        trace_main(
            ["export", str(tmp_path / "missing.jsonl"), "--format", "bad"]
        )


def test_export_run_default_output_dir(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    trace_file = run_dir / "frontier_trace.jsonl"
    with open(trace_file, "w", encoding="utf-8") as handle:
        for record in _sample_records():
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    from frontier.trace.export import export_run

    written = export_run(str(run_dir), formats=("all",))
    assert written["perfetto"] == str(run_dir / "export" / "perfetto_trace.json")
    assert written["speedscope"].endswith("speedscope_trace.json")
    assert written["csv_spans"].endswith("spans.csv")
    assert written["csv_events"].endswith("events.csv")
    for path in written.values():
        assert os.path.isfile(path)
