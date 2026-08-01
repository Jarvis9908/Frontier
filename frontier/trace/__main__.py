"""CLI entry point for Frontier trace tooling.

Phase 1: ``python -m frontier.trace export <run_dir|trace_file>``.
Phase 2: ``python -m frontier.trace report <run_dir|trace_file>``.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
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
    query_parser = subparsers.add_parser(
        "query",
        help="Run read-only SQL against a trace (SQLite).",
    )
    query_parser.add_argument("run_dir_or_trace", help="Run dir or trace file.")
    query_parser.add_argument("sql", help="SQL statement (SELECT/WITH only).")
    query_parser.add_argument("--db", default=None, help="SQLite cache path.")
    query_parser.add_argument("--rebuild", action="store_true", help="Force rebuild.")
    query_parser.add_argument(
        "--format", choices=["table", "json", "csv"], default="table"
    )
    query_parser.add_argument("--limit", type=int, default=200)

    check_parser = subparsers.add_parser(
        "check", help="Validate trace invariants."
    )
    check_parser.add_argument("run_dir_or_trace", help="Run dir or trace file.")
    check_parser.add_argument("--db", default=None, help="SQLite cache path.")
    check_parser.add_argument("--rebuild", action="store_true", help="Force rebuild.")
    check_parser.add_argument(
        "--rules", action="append", default=None, help="Rule ids to run (repeatable)."
    )
    check_parser.add_argument(
        "--skip-rules", action="append", default=None, help="Rule ids to skip (repeatable)."
    )
    check_parser.add_argument(
        "--strict", action="store_true", help="Promote warn rules to failures."
    )
    check_parser.add_argument("--show", type=int, default=5)
    check_parser.add_argument("--json", action="store_true")

    diff_parser = subparsers.add_parser(
        "diff", help="Compare two trace runs."
    )
    diff_parser.add_argument("run_a", help="First run dir or trace file.")
    diff_parser.add_argument("run_b", help="Second run dir or trace file.")
    diff_parser.add_argument("--db-a", default=None, help="SQLite cache path for A.")
    diff_parser.add_argument("--db-b", default=None, help="SQLite cache path for B.")
    diff_parser.add_argument("--rebuild", action="store_true", help="Force rebuild.")
    diff_parser.add_argument("--top", type=int, default=20)
    diff_parser.add_argument("--json", action="store_true")
    return parser


def _split_rules(values: Optional[List[str]]) -> Optional[List[str]]:
    if not values:
        return None
    rules = []
    for value in values:
        rules.extend(item.strip() for item in value.split(",") if item.strip())
    return rules or None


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

    if args.command == "query":
        try:
            from frontier.trace.db import connect_database
            from frontier.trace.query import (
                format_csv,
                format_json,
                format_table,
                run_query,
            )

            conn = connect_database(
                args.run_dir_or_trace, db_path=args.db, force=args.rebuild
            )
            with conn:
                columns, rows, truncated = run_query(conn, args.sql, limit=args.limit)
        except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if args.format == "json":
            print(format_json(columns, rows, truncated))
        elif args.format == "csv":
            sys.stdout.write(format_csv(columns, rows))
        else:
            print(format_table(columns, rows))
            if truncated:
                print(
                    f"(truncated to {args.limit} rows; use --limit 0 for all)",
                    file=sys.stderr,
                )
        return 0

    if args.command == "check":
        try:
            from frontier.trace.check import checks_failed, format_checks, run_checks
            from frontier.trace.db import connect_database
            from frontier.trace.io import resolve_trace_path

            trace_path = resolve_trace_path(args.run_dir_or_trace)
            conn = connect_database(trace_path, db_path=args.db, force=args.rebuild)
            with conn:
                results = run_checks(
                    conn,
                    run_dir=os.path.dirname(trace_path),
                    rules=_split_rules(args.rules),
                    skip_rules=_split_rules(args.skip_rules),
                    strict=args.strict,
                )
        except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "id": r["id"],
                            "level": r["level"],
                            "name": r["name"],
                            "status": r["status"],
                            "count": r["count"],
                            "violations": r["violations"][: args.show],
                        }
                        for r in results
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(format_checks(results, show=args.show))
        return 1 if checks_failed(results) else 0

    if args.command == "diff":
        try:
            from frontier.trace.db import connect_database
            from frontier.trace.diff import compare_runs, format_diff

            conn_a = connect_database(args.run_a, db_path=args.db_a, force=args.rebuild)
            conn_b = connect_database(args.run_b, db_path=args.db_b, force=args.rebuild)
            with conn_a, conn_b:
                result = compare_runs(conn_a, conn_b, top=args.top)
        except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        else:
            print(format_diff(result))
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
