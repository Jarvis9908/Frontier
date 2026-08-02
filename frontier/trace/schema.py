"""Trace schema v1: span records, event records, and the file header."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

TRACE_SCHEMA_VERSION = 1

# Span kinds emitted by Phase 0 collectors.
TRACE_SPAN_KINDS = ("REQUEST", "STAGE", "OP", "COMM", "TRANSFER", "GC")


@dataclass
class TraceHeader:
    """First line of a structured trace file."""

    version: int = TRACE_SCHEMA_VERSION
    simulation_info: Optional[Dict[str, Any]] = None
    created_at: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return {"type": "meta", **{k: v for k, v in data.items() if v is not None}}


@dataclass
class SpanRecord:
    """A timed span in simulation time.

    ts is the simulation start time in seconds; dur_ms is the duration in
    milliseconds. parent_span_id links a span into the request -> stage -> op
    tree. attrs carries the same rich metadata that op-level tracing already
    produces (tokens, shapes, parallel context, request state, ...).
    """

    span_id: str
    kind: str
    name: str
    ts: float
    dur_ms: float
    parent_span_id: Optional[str] = None
    cluster: Optional[str] = None
    replica_id: Optional[int] = None
    stage_id: Optional[int] = None
    layer_id: Optional[int] = None
    batch_id: Optional[int] = None
    request_ids: Optional[List[str]] = None
    target_cluster: Optional[str] = None
    attrs: Optional[Dict[str, Any]] = None
    status: str = "complete"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return {
            "type": "span",
            "span": {k: v for k, v in data.items() if v is not None},
        }


@dataclass
class EventRecord:
    """A discrete-event-simulation event with causality links."""

    event_id: int
    time: float
    event_type: str
    producer_event_id: Optional[int] = None
    produced_event_ids: Optional[List[int]] = None
    handle_duration_ms: Optional[float] = None
    attrs: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return {
            "type": "event",
            "event": {k: v for k, v in data.items() if v is not None},
        }


def build_span_id(
    kind: str,
    *,
    cluster: Optional[str] = None,
    replica_id: Optional[int] = None,
    batch_id: Optional[int] = None,
    stage_id: Optional[int] = None,
    request_id: Optional[str] = None,
    domain_id: Optional[int] = None,
    seq: Optional[int] = None,
) -> str:
    """Build deterministic span ids following the Phase 0 id rules."""
    if kind == "REQUEST":
        return f"req:{request_id}"
    if kind == "STAGE":
        return f"stage:{cluster}:{replica_id}:{batch_id}:{stage_id}"
    if kind in ("OP", "COMM"):
        return (
            f"op:{cluster}:{replica_id}:{batch_id}:{stage_id}:{seq}"
        )
    if kind == "TRANSFER":
        return f"transfer:{cluster}:{batch_id}:{seq}"
    if kind == "GC":
        return f"gc:{cluster}:{replica_id}:{domain_id}:{seq}"
    raise ValueError(f"Unsupported span kind for id building: {kind}")
