"""Export unified structured traces to standard formats."""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List

from frontier.trace.export.csv import write_events_csv, write_spans_csv
from frontier.trace.export.perfetto import to_perfetto
from frontier.trace.export.speedscope import to_speedscope
from frontier.trace.io import iter_trace_records, resolve_trace_path

SUPPORTED_FORMATS = ("perfetto", "speedscope", "csv")
ALL_FORMATS = set(SUPPORTED_FORMATS)


def _normalize_formats(formats: Iterable[str]) -> List[str]:
    normalized = set()
    for fmt in formats:
        fmt = str(fmt).strip().lower()
        if fmt == "all":
            normalized.update(ALL_FORMATS)
        elif fmt in ALL_FORMATS:
            normalized.add(fmt)
        else:
            raise ValueError(
                f"Unsupported export format: {fmt!r}. "
                f"Expected one of {sorted(ALL_FORMATS)} or 'all'."
            )
    return sorted(normalized)


def export_run(
    run_dir_or_trace: str,
    formats: Iterable[str] = ("all",),
    output_dir: str | None = None,
) -> Dict[str, str]:
    """Export a unified trace into standard format files.

    Returns a mapping of format name -> written file path.
    """
    trace_path = resolve_trace_path(run_dir_or_trace)
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(trace_path), "export")
    os.makedirs(output_dir, exist_ok=True)

    records = list(iter_trace_records(trace_path))
    formats = _normalize_formats(formats)
    written: Dict[str, str] = {}

    if "perfetto" in formats:
        perfetto_path = os.path.join(output_dir, "perfetto_trace.json")
        with open(perfetto_path, "w", encoding="utf-8") as handle:
            json.dump(to_perfetto(records), handle)
        written["perfetto"] = perfetto_path

    if "speedscope" in formats:
        speedscope_path = os.path.join(output_dir, "speedscope_trace.json")
        with open(speedscope_path, "w", encoding="utf-8") as handle:
            json.dump(to_speedscope(records), handle)
        written["speedscope"] = speedscope_path

    if "csv" in formats:
        spans_path = os.path.join(output_dir, "spans.csv")
        events_path = os.path.join(output_dir, "events.csv")
        write_spans_csv(records, spans_path)
        write_events_csv(records, events_path)
        written["csv_spans"] = spans_path
        written["csv_events"] = events_path

    return written
