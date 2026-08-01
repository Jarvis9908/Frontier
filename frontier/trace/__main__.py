"""CLI entry point for Frontier trace tooling.

Phase 1: ``python -m frontier.trace export <run_dir|trace_file>``.
Phase 2: ``python -m frontier.trace report <run_dir|trace_file>``.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from frontier.trace.export import SUPPORTED_FORMATS, export_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m frontier.trace",
        description="Frontier structured trace tooling.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser(
        "export",
        help="Export a unified trace to standard formats.",
    )
    export_parser.add_argument(
        "run_dir_or_trace",
        help="Run directory containing frontier_trace.jsonl, or the trace file itself.",
    )
    export_parser.add_argument(
        "--format",
        choices=["all"] + list(SUPPORTED_FORMATS),
        default=None,
        help="Export format(s); repeatable, default: all.",
        action="append",
    )
    export_parser.add_argument(
        "--output",
        default=None,
        help="Output directory (default: <trace_dir>/export).",
    )
    report_parser = subparsers.add_parser(
        "report",
        help="Build a self-contained HTML report (timeline + replay).",
    )
    report_parser.add_argument(
        "run_dir_or_trace",
        help="Run directory containing frontier_trace.jsonl, or the trace file itself.",
    )
    report_parser.add_argument(
        "--output",
        default=None,
        help="Output HTML path (default: <trace_dir>/export/trace_report.html).",
    )
    report_parser.add_argument(
        "--attrs",
        choices=["summary", "full"],
        default="summary",
        help="Span attrs embedded in the report (default: summary).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "export":
        try:
            formats = args.format or ["all"]
            written = export_run(
                args.run_dir_or_trace,
                formats=formats,
                output_dir=args.output,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        for fmt, path in sorted(written.items()):
            print(f"{fmt}: {path}")
        return 0

    if args.command == "report":
        try:
            from frontier.trace.report import build_report

            path = build_report(
                args.run_dir_or_trace,
                output_path=args.output,
                attrs_mode=args.attrs,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"report: {path}")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
