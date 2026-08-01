"""Thread-safe JSONL writer and reader for structured traces."""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, Generator, Optional, Union

from frontier.trace.schema import EventRecord, SpanRecord, TraceHeader


class TraceFileWriter:
    """Buffered, thread-safe JSONL writer.

    The first record written after open() is the meta header. Every record is
    one JSON line. Writes are flushed when the buffer reaches buffer_size or
    when flush()/close() is called.
    """

    def __init__(self, path: str, buffer_size: int = 2000) -> None:
        self._path = path
        self._buffer_size = max(1, int(buffer_size))
        self._buffer: list[str] = []
        self._lock = threading.Lock()
        self._file = None
        self._closed = False

    def open(self, header: Optional[TraceHeader] = None) -> None:
        parent = os.path.dirname(self._path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with self._lock:
            if self._closed:
                raise RuntimeError("TraceFileWriter is closed")
            self._file = open(self._path, "w", encoding="utf-8")
            if header is not None:
                self._file.write(json.dumps(header.to_dict(), sort_keys=True) + "\n")
                self._file.flush()

    def write_record(self, record: Union[SpanRecord, EventRecord]) -> None:
        line = json.dumps(record.to_dict(), sort_keys=True)
        with self._lock:
            if self._file is None:
                raise RuntimeError("TraceFileWriter not opened")
            if self._closed:
                return
            self._buffer.append(line)
            if len(self._buffer) >= self._buffer_size:
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._flush_locked()
            if self._file is not None:
                self._file.close()
                self._file = None
            self._closed = True

    def _flush_locked(self) -> None:
        if not self._buffer or self._file is None:
            return
        self._file.write("\n".join(self._buffer) + "\n")
        self._buffer = []
        self._file.flush()


def iter_trace_records(
    path: str,
) -> Generator[Dict[str, Any], None, None]:
    """Yield every JSON record (meta, span, event) from a trace file."""
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def resolve_trace_path(run_dir_or_trace: str) -> str:
    """Resolve a run directory or a direct trace file path.

    A run directory is any directory containing ``frontier_trace.jsonl``
    (typically the normalized metrics output dir for a run).
    """
    if os.path.isfile(run_dir_or_trace):
        return run_dir_or_trace
    if os.path.isdir(run_dir_or_trace):
        candidate = os.path.join(run_dir_or_trace, "frontier_trace.jsonl")
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(
            f"No frontier_trace.jsonl found in directory: {run_dir_or_trace}"
        )
    raise FileNotFoundError(f"Path does not exist: {run_dir_or_trace}")
