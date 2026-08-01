"""query subcommand: run read-only SQL against a trace database."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from typing import Any, List, Optional, Tuple


def validate_select(sql: str) -> bool:
    stripped = sql.strip().lstrip("(").lstrip()
    upper = stripped.upper()
    return upper.startswith("SELECT") or upper.startswith("WITH")


def run_query(
    conn: sqlite3.Connection,
    sql: str,
    limit: int = 200,
) -> Tuple[List[str], List[Tuple[Any, ...]], bool]:
    """Execute a read-only query and return (columns, rows, truncated)."""
    if not validate_select(sql):
        raise ValueError("Only SELECT statements are allowed")
    if limit < 0:
        raise ValueError("--limit must be >= 0 (0 = unlimited)")
    cursor = conn.execute(sql)
    columns = [description[0] for description in cursor.description or ()]
    if limit == 0:
        rows = [tuple(row) for row in cursor.fetchall()]
        return columns, rows, False
    rows = [tuple(row) for row in cursor.fetchmany(limit + 1)]
    truncated = len(rows) > limit
    return columns, rows[:limit], truncated


def _cell_text(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def format_table(
    columns: List[str], rows: List[Tuple[Any, ...]]
) -> str:
    if not columns:
        return "(no columns)"
    text_rows = [[_cell_text(v) for v in row] for row in rows]
    widths = [
        max([len(columns[i])] + [len(row[i]) for row in text_rows])
        for i in range(len(columns))
    ]
    lines: List[str] = []

    def render(values: List[str]) -> str:
        return "  ".join(
            value.ljust(widths[i]) for i, value in enumerate(values)
        ).rstrip()

    lines.append(render(list(columns)))
    lines.append("  ".join("-" * widths[i] for i in range(len(columns))))
    for row in text_rows:
        lines.append(render(row))
    if not rows:
        lines.append("(0 rows)")
    return "\n".join(lines)


def format_json(
    columns: List[str], rows: List[Tuple[Any, ...]], truncated: bool
) -> str:
    return json.dumps(
        {"columns": columns, "rows": rows, "truncated": truncated},
        ensure_ascii=False,
        default=str,
    )


def format_csv(columns: List[str], rows: List[Tuple[Any, ...]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    if columns:
        writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if value is None else value for value in row])
    return buffer.getvalue()
