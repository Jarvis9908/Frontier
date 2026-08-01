"""Self-contained HTML trace report builder (Phase 2)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, Optional

from frontier.trace.io import iter_trace_records, resolve_trace_path
from frontier.trace.report.data import build_report_data

DEFAULT_REPORT_FILENAME = "trace_report.html"


def _load_template() -> str:
    template_path = os.path.join(os.path.dirname(__file__), "report_template.html")
    with open(template_path, "r", encoding="utf-8") as handle:
        return handle.read()


def build_report(
    run_dir_or_trace: str,
    output_path: Optional[str] = None,
    attrs_mode: str = "summary",
) -> str:
    """Build a self-contained HTML report for a structured trace run.

    Returns the written HTML file path.
    """
    if attrs_mode not in ("summary", "full"):
        raise ValueError(
            f"attrs_mode must be 'summary' or 'full', got {attrs_mode!r}"
        )
    trace_path = resolve_trace_path(run_dir_or_trace)
    records = iter_trace_records(trace_path)
    data = build_report_data(records, attrs_mode=attrs_mode)

    if output_path is None:
        output_dir = os.path.join(os.path.dirname(trace_path), "export")
        output_path = os.path.join(output_dir, DEFAULT_REPORT_FILENAME)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    title = data.get("meta", {}).get("title") or "Frontier Trace Report"
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    html = (
        _load_template()
        .replace("__FRONTIER_TITLE__", title)
        .replace("__FRONTIER_TRACE_DATA__", payload)
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(html)
    return output_path
