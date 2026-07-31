#!/usr/bin/env python3
"""Validate an experiment op_chrome_trace.json artifact."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable


BASE_REQUIRED_FIELDS = ("name", "cat", "ph", "ts", "dur", "pid", "tid", "args")
REQUIRED_ARGS_BY_CATEGORY = {
    "COMPUTE": ("request_ids", "model_name", "parallel_context"),
    "COMM": ("request_ids", "model_name", "parallel_context"),
    "KV_LOAD": (
        "request_ids",
        "load_size_bytes",
        "bw_latency_ms",
        "gc_queue_wait_ms",
        "dp_id",
        "gds_enabled",
    ),
    "KV_STORE": (
        "request_ids",
        "store_size_bytes",
        "bw_latency_ms",
        "gc_queue_wait_ms",
        "dp_id",
    ),
    "GC": (
        "stall_ms",
        "gc_threshold_bytes",
        "write_counter_at_fire",
        "io_queue_depth_at_start",
        "dp_id",
    ),
}


def validate_op_chrome_trace(
    trace_path: Path,
    required_categories: Iterable[str] = ("COMPUTE", "KV_STORE"),
) -> dict[str, object]:
    """Return a machine-readable validation report without mutating the trace."""

    trace_path = trace_path.resolve()
    required = sorted({value.strip().upper() for value in required_categories if value})
    errors: list[str] = []
    warnings: list[str] = []
    events: list[dict] = []

    if not trace_path.is_file():
        errors.append(f"missing trace file: {trace_path}")
    else:
        try:
            document = json.loads(trace_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"invalid JSON: {exc}")
        else:
            if not isinstance(document, dict):
                errors.append("root must be a JSON object")
            elif not isinstance(document.get("traceEvents"), list):
                errors.append("root.traceEvents must be a JSON array")
            else:
                events = document["traceEvents"]

    if not events and not errors:
        errors.append("traceEvents must not be empty")

    category_counts: Counter[str] = Counter()
    name_counts: Counter[str] = Counter()
    timestamps: list[float] = []
    end_timestamps: list[float] = []
    malformed_event_count = 0

    for index, event in enumerate(events):
        prefix = f"traceEvents[{index}]"
        if not isinstance(event, dict):
            errors.append(f"{prefix} must be an object")
            malformed_event_count += 1
            continue
        missing = [field for field in BASE_REQUIRED_FIELDS if field not in event]
        if missing:
            errors.append(f"{prefix} missing fields: {','.join(missing)}")
            malformed_event_count += 1
            continue

        category = event["cat"]
        name = event["name"]
        if not isinstance(category, str) or not category:
            errors.append(f"{prefix}.cat must be a non-empty string")
            malformed_event_count += 1
            continue
        if not isinstance(name, str) or not name:
            errors.append(f"{prefix}.name must be a non-empty string")
        if event["ph"] != "X":
            errors.append(f"{prefix}.ph must be 'X', got {event['ph']!r}")
        for field in ("pid", "tid"):
            value = event[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                errors.append(f"{prefix}.{field} must be an integer >= 0")

        try:
            timestamp = float(event["ts"])
            duration = float(event["dur"])
        except (TypeError, ValueError):
            errors.append(f"{prefix}.ts and .dur must be numeric")
            malformed_event_count += 1
            continue
        if not math.isfinite(timestamp) or timestamp < 0:
            errors.append(f"{prefix}.ts must be finite and >= 0")
        if not math.isfinite(duration) or duration <= 0:
            errors.append(f"{prefix}.dur must be finite and > 0")

        args = event["args"]
        if not isinstance(args, dict):
            errors.append(f"{prefix}.args must be an object")
            malformed_event_count += 1
            continue
        required_args = REQUIRED_ARGS_BY_CATEGORY.get(category, ())
        missing_args = [field for field in required_args if field not in args]
        if missing_args:
            errors.append(
                f"{prefix} category {category} missing args: {','.join(missing_args)}"
            )

        category_counts[category] += 1
        name_counts[name] += 1
        timestamps.append(timestamp)
        end_timestamps.append(timestamp + duration)

    for category in required:
        if category_counts[category] == 0:
            errors.append(f"required category has no events: {category}")

    backwards = sum(
        current < previous for previous, current in zip(timestamps, timestamps[1:])
    )
    if backwards:
        warnings.append(
            f"{backwards} events are not timestamp-sorted; Chrome/Perfetto can still load them"
        )

    return {
        "schema_version": 1,
        "status": "pass" if not errors else "fail",
        "trace_file": str(trace_path),
        "event_count": len(events),
        "malformed_event_count": malformed_event_count,
        "required_categories": required,
        "category_counts": dict(sorted(category_counts.items())),
        "name_counts": dict(sorted(name_counts.items())),
        "timeline_start_us": min(timestamps) if timestamps else None,
        "timeline_end_us": max(end_timestamps) if end_timestamps else None,
        "errors": errors,
        "warnings": warnings,
    }


def write_validation_report(report: dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--required-categories",
        default="COMPUTE,KV_STORE",
        help="Comma-separated Chrome trace categories that must be present.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Default: <trace directory>/op_chrome_trace_validation.json",
    )
    args = parser.parse_args()

    required = [
        value.strip()
        for value in args.required_categories.split(",")
        if value.strip()
    ]
    report = validate_op_chrome_trace(args.trace, required)
    report_path = (
        args.report
        if args.report is not None
        else args.trace.parent / "op_chrome_trace_validation.json"
    )
    write_validation_report(report, report_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Wrote validation report to {report_path}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
