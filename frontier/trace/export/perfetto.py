"""Chrome Trace Format v2 exporter (opens in Perfetto / chrome://tracing)."""

from __future__ import annotations

from typing import Any, Dict, List

EVENTS_PID = 1000
REQUESTS_PID = 1001


def _span_args(span: Dict[str, Any]) -> Dict[str, Any]:
    args = {
        "span_id": span.get("span_id"),
        "parent_span_id": span.get("parent_span_id"),
        "cluster": span.get("cluster"),
        "batch_id": span.get("batch_id"),
        "request_ids": span.get("request_ids"),
        "target_cluster": span.get("target_cluster"),
        "status": span.get("status"),
    }
    attrs = span.get("attrs")
    if attrs:
        args["attrs"] = attrs
    return {k: v for k, v in args.items() if v is not None}


def to_perfetto(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Convert unified trace records to Chrome Trace Format v2."""
    trace_events: List[Dict[str, Any]] = []
    replica_lanes: Dict[int, str] = {}

    for record in records:
        record_type = record.get("type")
        if record_type == "span":
            span = record["span"]
            kind = span["kind"]
            ts_us = float(span["ts"]) * 1e6
            dur_us = float(span.get("dur_ms", 0.0)) * 1e3
            args = _span_args(span)
            if kind == "REQUEST":
                trace_events.append(
                    {
                        "name": span["name"],
                        "cat": "request",
                        "ph": "b",
                        "ts": ts_us,
                        "pid": REQUESTS_PID,
                        "tid": 0,
                        "id": span["span_id"],
                        "args": args,
                    }
                )
                trace_events.append(
                    {
                        "name": span["name"],
                        "cat": "request",
                        "ph": "e",
                        "ts": ts_us + dur_us,
                        "pid": REQUESTS_PID,
                        "tid": 0,
                        "id": span["span_id"],
                        "args": {"span_id": span.get("span_id")},
                    }
                )
            else:
                pid = int(span.get("replica_id") if span.get("replica_id") is not None else 0)
                layer_id = span.get("layer_id")
                if kind == "GC":
                    gc_attrs = span.get("attrs") or {}
                    tid = int(gc_attrs.get("domain_id", 0))
                else:
                    tid = int(layer_id) if layer_id is not None else int(
                        span.get("stage_id") if span.get("stage_id") is not None else 0
                    )
                replica_lanes.setdefault(
                    pid,
                    f"{span.get('cluster', 'cluster')}:replica{pid}",
                )
                trace_events.append(
                    {
                        "name": span["name"],
                        "cat": kind.lower(),
                        "ph": "X",
                        "ts": ts_us,
                        "dur": dur_us,
                        "pid": pid,
                        "tid": tid,
                        "args": args,
                    }
                )
        elif record_type == "event":
            event = record["event"]
            event_args = {
                "event_id": event.get("event_id"),
                "producer_event_id": event.get("producer_event_id"),
                "produced_event_ids": event.get("produced_event_ids"),
                "handle_duration_ms": event.get("handle_duration_ms"),
            }
            attrs = event.get("attrs")
            if attrs:
                event_args["attrs"] = attrs
            trace_events.append(
                {
                    "name": event["event_type"],
                    "cat": "event",
                    "ph": "i",
                    "s": "t",
                    "ts": float(event["time"]) * 1e6,
                    "pid": EVENTS_PID,
                    "tid": 0,
                    "args": {k: v for k, v in event_args.items() if v is not None},
                }
            )

    metadata: List[Dict[str, Any]] = [
        {
            "name": "process_name",
            "ph": "M",
            "pid": EVENTS_PID,
            "args": {"name": "DES Events"},
        },
        {
            "name": "process_name",
            "ph": "M",
            "pid": REQUESTS_PID,
            "args": {"name": "Requests"},
        },
    ]
    for pid, label in sorted(replica_lanes.items()):
        metadata.append(
            {
                "name": "process_name",
                "ph": "M",
                "pid": pid,
                "args": {"name": label},
            }
        )

    trace_events = sorted(trace_events, key=lambda ev: ev["ts"])
    return {
        "traceEvents": metadata + trace_events,
        "displayTimeUnit": "ms",
    }
