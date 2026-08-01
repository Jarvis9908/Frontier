"""CSV exporters for spans and events."""

from __future__ import annotations

import csv
import json
from typing import Any, Dict, List

SPAN_COLUMNS = [
    "span_id",
    "parent_span_id",
    "kind",
    "name",
    "ts_s",
    "dur_ms",
    "cluster",
    "replica_id",
    "stage_id",
    "layer_id",
    "batch_id",
    "request_ids",
    "target_cluster",
    "status",
    "attrs_json",
]

EVENT_COLUMNS = [
    "event_id",
    "time_s",
    "event_type",
    "producer_event_id",
    "produced_event_ids",
    "handle_duration_ms",
    "attrs_json",
]


def _join_ids(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "|".join(str(v) for v in value)
    return str(value)


def _attrs_json(value: Any) -> str:
    if value is None:
        return ""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def write_spans_csv(records: List[Dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPAN_COLUMNS)
        writer.writeheader()
        for record in records:
            if record.get("type") != "span":
                continue
            span = record["span"]
            writer.writerow(
                {
                    "span_id": span.get("span_id", ""),
                    "parent_span_id": span.get("parent_span_id", ""),
                    "kind": span.get("kind", ""),
                    "name": span.get("name", ""),
                    "ts_s": span.get("ts", ""),
                    "dur_ms": span.get("dur_ms", ""),
                    "cluster": span.get("cluster", ""),
                    "replica_id": span.get("replica_id", ""),
                    "stage_id": span.get("stage_id", ""),
                    "layer_id": span.get("layer_id", ""),
                    "batch_id": span.get("batch_id", ""),
                    "request_ids": _join_ids(span.get("request_ids")),
                    "target_cluster": span.get("target_cluster", ""),
                    "status": span.get("status", ""),
                    "attrs_json": _attrs_json(span.get("attrs")),
                }
            )


def write_events_csv(records: List[Dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVENT_COLUMNS)
        writer.writeheader()
        for record in records:
            if record.get("type") != "event":
                continue
            event = record["event"]
            writer.writerow(
                {
                    "event_id": event.get("event_id", ""),
                    "time_s": event.get("time", ""),
                    "event_type": event.get("event_type", ""),
                    "producer_event_id": event.get("producer_event_id", ""),
                    "produced_event_ids": _join_ids(event.get("produced_event_ids")),
                    "handle_duration_ms": event.get("handle_duration_ms", ""),
                    "attrs_json": _attrs_json(event.get("attrs")),
                }
            )
