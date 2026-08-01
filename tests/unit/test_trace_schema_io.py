"""Unit tests for the structured trace schema and JSONL IO."""

from __future__ import annotations

from frontier.trace.io import TraceFileWriter, iter_trace_records
from frontier.trace.schema import (
    EventRecord,
    SpanRecord,
    TraceHeader,
    build_span_id,
)


def _sample_span(span_id: str = "op:MONOLITHIC:0:1:0:0") -> SpanRecord:
    return SpanRecord(
        span_id=span_id,
        kind="OP",
        name="attn_pre_proj",
        ts=0.123,
        dur_ms=0.5,
        parent_span_id="stage:MONOLITHIC:0:1:0",
        cluster="MONOLITHIC",
        replica_id=0,
        stage_id=0,
        layer_id=-1,
        batch_id=1,
        request_ids=["0", "1"],
        attrs={"op_type": "COMPUTE", "num_tokens": 64},
    )


def _sample_event(event_id: int = 7) -> EventRecord:
    return EventRecord(
        event_id=event_id,
        time=1.5,
        event_type="RequestArrivalEvent",
        producer_event_id=None,
        produced_event_ids=[8, 9],
        handle_duration_ms=0.01,
        attrs={"time": 1.5, "event_type": "RequestArrivalEvent"},
    )


def test_build_span_id_rules():
    assert build_span_id("REQUEST", request_id="42") == "req:42"
    assert (
        build_span_id(
            "STAGE",
            cluster="MONOLITHIC",
            replica_id=0,
            batch_id=1,
            stage_id=2,
        )
        == "stage:MONOLITHIC:0:1:2"
    )
    assert (
        build_span_id(
            "OP",
            cluster="MONOLITHIC",
            replica_id=0,
            batch_id=1,
            stage_id=2,
            seq=3,
        )
        == "op:MONOLITHIC:0:1:2:3"
    )
    assert build_span_id("TRANSFER", cluster="PREFILL", batch_id=5, seq=0) == (
        "transfer:PREFILL:5:0"
    )


def test_span_and_event_to_dict_shapes():
    span = _sample_span()
    span_dict = span.to_dict()
    assert span_dict["type"] == "span"
    assert span_dict["span"]["span_id"] == span.span_id
    assert span_dict["span"]["dur_ms"] == 0.5
    # None fields are omitted
    assert "target_cluster" not in span_dict["span"]

    event = _sample_event()
    event_dict = event.to_dict()
    assert event_dict["type"] == "event"
    assert event_dict["event"]["event_id"] == 7
    assert event_dict["event"]["produced_event_ids"] == [8, 9]
    assert "producer_event_id" not in event_dict["event"]


def test_writer_reader_round_trip(tmp_path):
    path = tmp_path / "frontier_trace.jsonl"
    writer = TraceFileWriter(str(path), buffer_size=2)
    header = TraceHeader(simulation_info={"sys_arch": "co-location"})
    writer.open(header)
    writer.write_record(_sample_span())
    writer.write_record(_sample_event())
    writer.write_record(_sample_span(span_id="op:MONOLITHIC:0:1:0:1"))
    writer.close()

    records = list(iter_trace_records(str(path)))
    assert len(records) == 4
    assert records[0]["type"] == "meta"
    assert records[0]["version"] == 1
    assert records[1]["type"] == "span"
    assert records[2]["type"] == "event"
    assert records[3]["span"]["span_id"] == "op:MONOLITHIC:0:1:0:1"


def test_writer_flush_and_idempotent_close(tmp_path):
    path = tmp_path / "trace.jsonl"
    writer = TraceFileWriter(str(path), buffer_size=100)
    writer.open()
    writer.write_record(_sample_span())
    writer.flush()
    writer.close()
    writer.close()  # second close is a no-op

    records = list(iter_trace_records(str(path)))
    assert len(records) == 1
    assert records[0]["span"]["span_id"] == "op:MONOLITHIC:0:1:0:0"
