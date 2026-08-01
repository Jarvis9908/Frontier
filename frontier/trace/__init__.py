"""Unified structured trace package for Frontier simulations.

Phase 0 scope: span records (REQUEST/STAGE/OP/COMM/TRANSFER), DES event
records with causality, and a JSONL recorder that persists them.
"""

from frontier.trace.recorder import TraceRecorder
from frontier.trace.schema import (
    TRACE_SCHEMA_VERSION,
    EventRecord,
    SpanRecord,
    TraceHeader,
)

__all__ = [
    "TRACE_SCHEMA_VERSION",
    "EventRecord",
    "SpanRecord",
    "TraceHeader",
    "TraceRecorder",
]
