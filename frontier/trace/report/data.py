"""Compact columnar encoding of structured trace records for the HTML report.

Raw JSONL traces can reach tens of MB (span attrs dominate). The report embeds
a compact payload: string pools, columnar span/event arrays, a deduplicated
attrs pool, and pre-aggregated statistics.
"""

from __future__ import annotations

import json
import statistics
from typing import Any, Dict, Iterable, List, Optional, Tuple

SPAN_KIND_ORDER = ("REQUEST", "STAGE", "OP", "COMM", "TRANSFER")

_OP_SUMMARY_KEYS = (
    "op_type",
    "precision_op",
    "num_tokens",
    "dtype",
    "dtype_bytes",
    "tensor_size_bytes",
    "parallel_context",
    "tokens_are_post_routing",
)


class _StringPool:
    def __init__(self) -> None:
        self._items: List[str] = []
        self._index: Dict[str, int] = {}

    def idx(self, value: Optional[str]) -> int:
        if value is None:
            return -1
        found = self._index.get(value)
        if found is None:
            found = len(self._items)
            self._items.append(value)
            self._index[value] = found
        return found

    def items(self) -> List[str]:
        return self._items


class _AttrsPool:
    def __init__(self) -> None:
        self._items: List[str] = []
        self._index: Dict[str, int] = {}

    def idx(self, attrs: Optional[Dict[str, Any]]) -> int:
        if not attrs:
            return -1
        encoded = json.dumps(attrs, ensure_ascii=False, separators=(",", ":"))
        found = self._index.get(encoded)
        if found is None:
            found = len(self._items)
            self._items.append(encoded)
            self._index[encoded] = found
        return found

    def items(self) -> List[str]:
        return self._items


def _percentile(sorted_values: List[float], pct: float) -> Optional[float]:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _summary_attrs(attrs: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in _OP_SUMMARY_KEYS:
        if key in attrs:
            out[key] = attrs[key]
    if "num_tokens" not in out:
        for key in ("effective_total_tokens_compute", "total_tokens"):
            if key in attrs:
                out["num_tokens"] = attrs[key]
                break
    return out


def _request_stat(
    values: List[float],
) -> Dict[str, Optional[float]]:
    if not values:
        return {}
    values.sort()
    return {
        "avg": round(statistics.mean(values), 4),
        "p50": round(_percentile(values, 0.5) or 0.0, 4),
        "p95": round(_percentile(values, 0.95) or 0.0, 4),
        "p99": round(_percentile(values, 0.99) or 0.0, 4),
        "max": round(values[-1], 4),
    }


def build_report_data(
    records: Iterable[Dict[str, Any]],
    attrs_mode: str = "summary",
) -> Dict[str, Any]:
    """Encode trace records into the compact report payload."""
    records = list(records)
    strings = _StringPool()
    attrs_pool = _AttrsPool()
    kind_index = {kind: i for i, kind in enumerate(SPAN_KIND_ORDER)}

    meta: Dict[str, Any] = {"title": "Frontier Trace Report"}
    requests: List[Dict[str, Any]] = []
    request_attrs: List[Dict[str, Any]] = []
    spans: List[List[Any]] = []
    span_parent_ids: List[Optional[str]] = []
    span_by_id: Dict[str, int] = {}
    events: List[List[Any]] = []
    event_by_id: Dict[int, int] = {}
    event_producers: List[Optional[int]] = []
    event_produced_ids: List[List[int]] = []
    event_types: List[str] = []
    event_type_index: Dict[str, int] = {}

    min_ts: Optional[float] = None
    max_ts: Optional[float] = None
    counts: Dict[str, int] = {kind: 0 for kind in SPAN_KIND_ORDER}
    op_aggregate: Dict[str, List[float]] = {}

    for record in records:
        rtype = record.get("type")
        if rtype == "meta":
            meta = {
                "title": "Frontier Trace Report",
                "created_at": record.get("created_at"),
                "simulation_info": record.get("simulation_info"),
            }
            continue
        if rtype == "span":
            span = record["span"]
            kind = span.get("kind")
            if kind not in kind_index:
                continue
            span_id = span.get("span_id")
            ts_s = float(span.get("ts", 0.0))
            dur_ms = max(0.0, float(span.get("dur_ms", 0.0)))
            ts_ms = ts_s * 1000.0
            end_ms = ts_ms + dur_ms
            min_ts = ts_ms if min_ts is None else min(min_ts, ts_ms)
            max_ts = end_ms if max_ts is None else max(max_ts, end_ms)
            counts[kind] += 1

            attrs = dict(span.get("attrs") or {})
            if kind in ("OP", "COMM") and attrs_mode == "summary":
                attrs = _summary_attrs(attrs)
            attrs_idx = attrs_pool.idx(attrs)
            request_ids = span.get("request_ids")
            reqs_idx = (
                strings.idx("|".join(str(r) for r in request_ids))
                if request_ids
                else -1
            )

            row = [
                kind_index[kind],
                strings.idx(span.get("name")),
                strings.idx(span.get("cluster")),
                int(span.get("replica_id") if span.get("replica_id") is not None else -1),
                int(span.get("batch_id") if span.get("batch_id") is not None else -1),
                int(span.get("stage_id") if span.get("stage_id") is not None else -1),
                int(span.get("layer_id") if span.get("layer_id") is not None else -1),
                ts_ms,
                dur_ms,
                -1,
                reqs_idx,
                attrs_idx,
            ]
            span_parent_ids.append(span.get("parent_span_id"))
            span_by_id[span_id] = len(spans)
            spans.append(row)
            if kind == "REQUEST":
                request_attrs.append(attrs)
                e2e_ms = attrs.get("e2e_ms")
                if e2e_ms is None and attrs.get("completed_at") is not None:
                    e2e_ms = (float(attrs["completed_at"]) - ts_s) * 1000.0
                requests.append(
                    {
                        "name": span.get("name"),
                        "ts_ms": ts_ms,
                        "dur_ms": dur_ms,
                        "e2e_ms": e2e_ms,
                        "span_idx": len(spans) - 1,
                    }
                )
            if kind in ("OP", "COMM"):
                op_aggregate.setdefault(span.get("name"), [0.0, 0])
                op_aggregate[span.get("name")][0] += dur_ms
                op_aggregate[span.get("name")][1] += 1
            continue
        if rtype == "event":
            event = record["event"]
            event_id = int(event.get("event_id"))
            event_by_id[event_id] = len(events)
            event_type = str(event.get("event_type"))
            if event_type not in event_type_index:
                event_type_index[event_type] = len(event_types)
                event_types.append(event_type)
            events.append(
                [
                    event_id,
                    float(event.get("time", 0.0)) * 1000.0,
                    event_type_index[event_type],
                    -1,  # producer index (filled below)
                    -1,
                    -1,  # produced slice [start, end) (filled below)
                    float(event.get("handle_duration_ms") or 0.0),
                    attrs_pool.idx(event.get("attrs")),
                ]
            )
            event_producers.append(event.get("producer_event_id"))
            event_produced_ids.append(
                [int(child_id) for child_id in (event.get("produced_event_ids") or [])]
            )

    # Second pass: resolve span parents and event causality links.
    produced_indices: List[int] = []
    for index, row in enumerate(spans):
        parent_id = span_parent_ids[index]
        parent_index = span_by_id.get(parent_id, -1) if parent_id is not None else -1
        row[9] = parent_index
    for index, row in enumerate(events):
        producer_id = event_producers[index]
        row[3] = (
            event_by_id.get(int(producer_id), -1)
            if producer_id is not None
            else -1
        )
        produced_start = len(produced_indices)
        for child_id in event_produced_ids[index]:
            child_index = event_by_id.get(child_id, -1)
            if child_index >= 0:
                produced_indices.append(child_index)
        row[4] = produced_start
        row[5] = len(produced_indices)

    # Request stats.
    ttft_values = [
        float(a["ttft_ms"]) for a in request_attrs if a.get("ttft_ms") is not None
    ]
    tpot_values = [
        float(a["tpot_ms"]) for a in request_attrs if a.get("tpot_ms") is not None
    ]
    e2e_values = [
        float(r["e2e_ms"]) for r in requests if r.get("e2e_ms") is not None
    ]
    request_stats = {
        "count": len(requests),
        "ttft_ms": _request_stat(ttft_values),
        "tpot_ms": _request_stat(tpot_values),
        "e2e_ms": _request_stat(e2e_values),
        "preemptions": sum(
            int(a.get("preemption_count", 0) or 0) for a in request_attrs
        ),
    }

    top_ops = sorted(
        (
            [strings.idx(name), int(data[1]), round(data[0], 4)]
            for name, data in op_aggregate.items()
        ),
        key=lambda row: row[2],
        reverse=True,
    )[:30]

    return {
        "version": 1,
        "meta": meta,
        "strings": strings.items(),
        "attrs": attrs_pool.items(),
        "requests": requests,
        "spans": spans,
        "events": events,
        "producedIndices": produced_indices,
        "eventTypes": event_types,
        "stats": {
            "counts": counts,
            "spanTotal": sum(counts.values()),
            "eventTotal": len(events),
            "minTsMs": min_ts,
            "maxTsMs": max_ts,
            "requests": request_stats,
        },
        "topOps": top_ops,
    }
