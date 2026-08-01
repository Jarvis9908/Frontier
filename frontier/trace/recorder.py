"""TraceRecorder: unified entry point for structured trace emission."""

from __future__ import annotations

import os
import time as time_module
from typing import Any, Dict, Optional

from frontier.logger import init_logger
from frontier.trace.io import TraceFileWriter
from frontier.trace.schema import EventRecord, SpanRecord, TraceHeader

logger = init_logger(__name__)


class TraceRecorder:
    """Buffered recorder for the unified structured trace.

    Mirrors the lifecycle of the legacy TraceStore: initialize() writes the
    meta header, record_*() append buffered records, close() flushes and
    closes the file. All operations are safe to call from multiple threads.
    """

    def __init__(
        self,
        output_dir: str,
        filename: str = "frontier_trace.jsonl",
        enabled: bool = True,
        buffer_size: int = 2000,
    ) -> None:
        self._enabled = enabled
        self._path = os.path.join(output_dir, filename)
        self._writer = TraceFileWriter(self._path, buffer_size=buffer_size)
        self._initialized = False

    @property
    def path(self) -> str:
        return self._path

    def initialize(self, simulation_info: Optional[Dict[str, Any]] = None) -> None:
        if not self._enabled:
            return
        self._writer.open(
            TraceHeader(
                simulation_info=simulation_info,
                created_at=time_module.time(),
            )
        )
        self._initialized = True
        logger.info("Structured trace initialized at %s", self._path)

    def record_span(self, span: SpanRecord) -> None:
        if not self._enabled or not self._initialized:
            return
        self._writer.write_record(span)

    def record_event(self, event: EventRecord) -> None:
        if not self._enabled or not self._initialized:
            return
        self._writer.write_record(event)

    def flush(self) -> None:
        if self._enabled:
            self._writer.flush()

    def close(self) -> None:
        if not self._enabled:
            return
        self._writer.close()
        self._initialized = False
        logger.info("Structured trace closed and flushed: %s", self._path)
