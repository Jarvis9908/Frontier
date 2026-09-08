#!/usr/bin/env python3
"""Create one wait-only/analytic comparison chart per model and tail arm.

The input is the detailed ``summary_metrics.csv`` emitted by a tail-group
experiment.  Each chart contains exactly one paired experiment across input
lengths: the corresponding wait-only (always LOAD) series, the analytic
series, and the positive ratio ``analytic / wait_only * 100``.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path
from typing import Any


DEFAULT_GROUP = "g2"
MODELS = ("v4", "k3")
ARMS = ("avg", "p999", "p9999", "p99999")
LENGTHS = (32768, 65536, 131072, 262144, 524288, 1048576)
MODEL_NAMES = {"v4": "DeepSeek-V4-Pro", "k3": "Kimi-K3"}
TAIL_LATENCIES = {
    "g1": {"avg": 0.065, "p999": 2.0, "p9999": 4.0, "p99999": 8.0},
    "g2": {"avg": 0.065, "p999": 8.0, "p9999": 16.0, "p99999": 32.0},
    "g3": {"avg": 0.065, "p999": 32.0, "p9999": 64.0, "p99999": 128.0},
    "g4": {"avg": 0.065, "p999": 128.0, "p9999": 256.0, "p99999": 512.0},
}
ARM_COLORS = {
    "avg": "#2563eb",
    "p999": "#dc2626",
    "p9999": "#d97706",
    "p99999": "#7c3aed",
}
PHASE_NAMES = {
    "controlled": "controlled",
    "online_stress": "online stress",
}


def _arm_label(group: str, arm: str) -> str:
    latency_ms = TAIL_LATENCIES[group][arm]
    return f"{arm} ({latency_ms:g} ms/chunk)"


def _nice_ticks(low: float, high: float, count: int = 6) -> list[float]:
    if math.isclose(low, high):
        high = low + 1.0
    step = (high - low) / max(count - 1, 1)
    magnitude = 10 ** math.floor(math.log10(abs(step)))
    normalized = step / magnitude
    if normalized <= 1.0:
        nice_step = magnitude
    elif normalized <= 2.0:
        nice_step = 2.0 * magnitude
    elif normalized <= 5.0:
        nice_step = 5.0 * magnitude
    else:
        nice_step = 10.0 * magnitude
    start = math.floor(low / nice_step) * nice_step
    stop = math.ceil(high / nice_step) * nice_step
    ticks: list[float] = []
    value = start
    while value <= stop + nice_step * 0.01 and len(ticks) < 10:
        ticks.append(value)
        value += nice_step
    return ticks


def _fmt(value: float, suffix: str = "") -> str:
    if abs(value) >= 10000:
        text = f"{value / 1000:.1f}K"
    elif abs(value) >= 1000:
        text = f"{value / 1000:.2f}K"
    else:
        text = f"{value:.1f}"
    return text + suffix


def _path(points: list[tuple[float, float]]) -> str:
    return " ".join(
        ("M" if index == 0 else "L") + f" {x:.2f} {y:.2f}"
        for index, (x, y) in enumerate(points)
    )


def _read_pairs(
    input_path: Path, group: str, phase: str
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    with input_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    by_key: dict[tuple[str, str, int, str], dict[str, str]] = {}
    for row in rows:
        if (
            row.get("tail_group") == group
            and row.get("phase") == phase
            and row.get("model") in MODELS
            and row.get("arm") in ARMS
            and row.get("strategy") in ("wait_only", "analytic")
        ):
            key = (
                row["model"],
                row["arm"],
                int(row["length_tokens"]),
                row["strategy"],
            )
            by_key[key] = row

    pairs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for model in MODELS:
        for arm in ARMS:
            records: list[dict[str, Any]] = []
            for length in LENGTHS:
                wait = by_key.get((model, arm, length, "wait_only"))
                analytic = by_key.get((model, arm, length, "analytic"))
                if wait is None or analytic is None:
                    missing = []
                    if wait is None:
                        missing.append("wait_only")
                    if analytic is None:
                        missing.append("analytic")
                    raise RuntimeError(
                        f"missing {group}/{phase}/{model}/{arm}/{length}: "
                        + ", ".join(missing)
                    )
                wait_mean = float(wait["mean_ttft_ms"])
                analytic_mean = float(analytic["mean_ttft_ms"])
                if wait_mean <= 0 or analytic_mean <= 0:
                    raise RuntimeError(
                        f"non-positive TTFT at {group}/{phase}/{model}/{arm}/{length}"
                    )
                records.append(
                    {
                        "phase": phase,
                        "model": model,
                        "arm": arm,
                        "length_tokens": length,
                        "length_label": "1M" if length == 1048576 else f"{length // 1024}K",
                        "wait_mean_ms": wait_mean,
                        "analytic_mean_ms": analytic_mean,
                        "wait_p99_ms": float(wait["p99_ttft_ms"]),
                        "analytic_p99_ms": float(analytic["p99_ttft_ms"]),
                        "ratio_pct": analytic_mean / wait_mean * 100.0,
                        "delta_ms": analytic_mean - wait_mean,
                    }
                )
            pairs[(model, arm)] = records
    return pairs


def _svg(records: list[dict[str, Any]], group: str, model: str, arm: str, phase: str) -> str:
    width, height = 980, 520
    left, right, top, bottom = 92, 865, 70, 390
    plot_width = right - left
    plot_height = bottom - top
    wait_values = [float(row["wait_mean_ms"]) for row in records]
    analytic_values = [float(row["analytic_mean_ms"]) for row in records]
    ratio_values = [float(row["ratio_pct"]) for row in records]

    left_ticks = _nice_ticks(0.0, max(wait_values + analytic_values) * 1.08)
    left_low, left_high = left_ticks[0], left_ticks[-1]
    ratio_span = max(max(ratio_values) - min(ratio_values), 1.0)
    right_low = max(0.0, min(ratio_values) - ratio_span * 0.08)
    right_high = max(ratio_values) + ratio_span * 0.08
    right_ticks = _nice_ticks(right_low, right_high)
    right_low, right_high = right_ticks[0], right_ticks[-1]

    def x_at(index: int) -> float:
        return left + index * plot_width / (len(records) - 1)

    def y_left(value: float) -> float:
        return bottom - (value - left_low) / max(left_high - left_low, 1e-9) * plot_height

    def y_right(value: float) -> float:
        return bottom - (value - right_low) / max(right_high - right_low, 1e-9) * plot_height

    color = ARM_COLORS[arm]
    wait_points = [
        (x_at(index), y_left(float(row["wait_mean_ms"])))
        for index, row in enumerate(records)
    ]
    analytic_points = [
        (x_at(index), y_left(float(row["analytic_mean_ms"])))
        for index, row in enumerate(records)
    ]
    ratio_points = [
        (x_at(index), y_right(float(row["ratio_pct"])))
        for index, row in enumerate(records)
    ]

    lines = [
        f'<svg class="pair-chart" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{group.upper()} {html.escape(MODEL_NAMES[model])} {html.escape(_arm_label(group, arm))} wait-only versus analytic</title>',
        f'<desc id="desc">Paired wait-only and analytic TTFT results for six input lengths, with a positive analytic to wait-only ratio.</desc>',
        f'<text class="title" x="{width / 2:.1f}" y="28" text-anchor="middle">{group.upper()} · {html.escape(MODEL_NAMES[model])} · {html.escape(_arm_label(group, arm))}</text>',
        f'<text class="axis-title" data-axis="y" x="23" y="230" text-anchor="middle" transform="rotate(-90 23 230)">TTFT (ms)</text>',
        f'<text class="axis-title" data-axis="y-right" x="950" y="230" text-anchor="middle" transform="rotate(90 950 230)">analytic / wait-only (%)</text>',
    ]
    for tick in left_ticks:
        y = y_left(tick)
        lines.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}"></line>')
        lines.append(f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end">{html.escape(_fmt(tick))}</text>')
    for tick in right_ticks:
        y = y_right(tick)
        lines.append(f'<text x="{right + 10}" y="{y + 4:.2f}" text-anchor="start">{html.escape(_fmt(tick, "%"))}</text>')

    lines += [
        f'<line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"></line>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"></line>',
        f'<line class="axis" x1="{right}" y1="{top}" x2="{right}" y2="{bottom}"></line>',
    ]
    if right_low <= 100.0 <= right_high:
        y = y_right(100.0)
        lines.append(f'<line class="reference" x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}"></line>')
        lines.append(f'<text class="reference-label" x="{right - 5}" y="{y - 6:.2f}" text-anchor="end">100% unchanged</text>')

    for index, row in enumerate(records):
        x = x_at(index)
        lines.append(f'<text x="{x:.2f}" y="{bottom + 24}" text-anchor="middle">{row["length_label"]}</text>')

    lines += [
        f'<path class="wait" d="{_path(wait_points)}"></path>',
        f'<path class="analytic" d="{_path(analytic_points)}"></path>',
        f'<path class="ratio" d="{_path(ratio_points)}"></path>',
    ]
    for row, wait_point, analytic_point, ratio_point in zip(records, wait_points, analytic_points, ratio_points):
        tooltip = html.escape(
            f'{row["length_label"]}: wait-only {row["wait_mean_ms"]:.2f} ms; '
            f'analytic {row["analytic_mean_ms"]:.2f} ms; '
            f'ratio analytic/wait-only {row["ratio_pct"]:.2f}%'
        )
        lines.append(f'<circle class="wait-point" cx="{wait_point[0]:.2f}" cy="{wait_point[1]:.2f}" r="4" data-tooltip="{tooltip}"></circle>')
        lines.append(f'<circle class="analytic-point" cx="{analytic_point[0]:.2f}" cy="{analytic_point[1]:.2f}" r="4" data-tooltip="{tooltip}"></circle>')
        lines.append(f'<circle class="ratio-point" cx="{ratio_point[0]:.2f}" cy="{ratio_point[1]:.2f}" r="4" data-tooltip="{tooltip}"></circle>')

    legend_y = height - 55
    lines += [
        f'<line class="legend wait" x1="{left}" y1="{legend_y}" x2="{left + 28}" y2="{legend_y}"></line>',
        f'<text class="legend-label" x="{left + 36}" y="{legend_y + 4}">wait-only (always LOAD)</text>',
        f'<line class="legend analytic" x1="{left + 210}" y1="{legend_y}" x2="{left + 238}" y2="{legend_y}"></line>',
        f'<text class="legend-label" x="{left + 246}" y="{legend_y + 4}">analytic</text>',
        f'<line class="legend ratio" x1="{left + 355}" y1="{legend_y}" x2="{left + 383}" y2="{legend_y}"></line>',
        f'<text class="legend-label" x="{left + 391}" y="{legend_y + 4}">positive pair ratio</text>',
        f'<text class="axis-title" data-axis="x" x="{width / 2:.1f}" y="{height - 18}" text-anchor="middle">Input length</text>',
        '</svg>',
    ]
    return "\n".join(lines)


def _table_html(records: list[dict[str, Any]]) -> str:
    rows = []
    for row in records:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(row['length_label']))}</td>"
            f"<td>{row['wait_mean_ms']:.2f}</td>"
            f"<td>{row['analytic_mean_ms']:.2f}</td>"
            f"<td>{row['ratio_pct']:.2f}%</td>"
            f"<td>{row['delta_ms']:+.2f}</td>"
            f"<td>{row['wait_p99_ms']:.2f}</td>"
            f"<td>{row['analytic_p99_ms']:.2f}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Input</th><th>wait-only mean (ms)</th><th>analytic mean (ms)</th>"
        "<th>analytic / wait-only</th><th>analytic - wait (ms)</th>"
        "<th>wait-only p99 (ms)</th><th>analytic p99 (ms)</th>"
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _html_document(records: list[dict[str, Any]], group: str, model: str, arm: str, phase: str) -> str:
    color = ARM_COLORS[arm]
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>{group.upper()} {html.escape(MODEL_NAMES[model])} {html.escape(_arm_label(group, arm))}</title>
<style>
  :root {{ color-scheme: light; font-family: Arial, sans-serif; color: #1f2937; background: #ffffff; }}
  body {{ margin: 24px; max-width: 1100px; }}
  svg.pair-chart {{ display: block; width: 100%; height: auto; overflow: visible; }}
  text {{ fill: #1f2937; font-size: 12px; }}
  .title {{ font-size: 19px; font-weight: 600; }}
  .axis-title {{ font-size: 12px; }}
  .grid {{ stroke: #d1d5db; stroke-opacity: .7; stroke-width: 1; }}
  .axis {{ stroke: #374151; stroke-width: 1; }}
  .reference {{ stroke: #6b7280; stroke-dasharray: 2 4; stroke-width: 1; opacity: .75; }}
  .reference-label {{ fill: #6b7280; font-size: 11px; }}
  .wait {{ fill: none; stroke: #6b7280; stroke-width: 2.4; stroke-dasharray: 3 4; }}
  .analytic {{ fill: none; stroke: {color}; stroke-width: 2.8; }}
  .ratio {{ fill: none; stroke: {color}; stroke-width: 2.5; stroke-dasharray: 8 5; }}
  .wait-point {{ fill: #6b7280; stroke: #ffffff; stroke-width: 1.5; }}
  .analytic-point, .ratio-point {{ fill: {color}; stroke: #ffffff; stroke-width: 1.5; }}
  .legend {{ stroke-width: 2.5; }}
  .legend.wait {{ stroke-dasharray: 3 4; }}
  .legend.ratio {{ stroke-dasharray: 8 5; }}
  .legend-label {{ dominant-baseline: middle; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 8px; font-variant-numeric: tabular-nums; }}
  th, td {{ border-bottom: 1px solid #d1d5db; padding: 6px 8px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ font-weight: 600; }}
  .caption {{ color: #6b7280; font-size: 13px; margin: 2px 0 12px; }}
</style>
<body>
{_svg(records, group, model, arm, phase)}
<div class="caption">{html.escape(PHASE_NAMES[phase])} · one paired experiment: wait-only always LOAD versus analytic policy · ratio = analytic / wait-only</div>
{_table_html(records)}
</body>
</html>
"""


def _write_tables(
    output_root: Path,
    group: str,
    phase: str,
    pairs: dict[tuple[str, str], list[dict[str, Any]]],
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / f"{group}_pair_comparisons_{phase}.csv"
    fieldnames = [
        "phase",
        "model",
        "arm",
        "length_tokens",
        "length_label",
        "wait_only_mean_ttft_ms",
        "analytic_mean_ttft_ms",
        "positive_ratio_analytic_over_wait_only_pct",
        "analytic_minus_wait_only_ms",
        "wait_only_p99_ttft_ms",
        "analytic_p99_ttft_ms",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for (model, arm), records in pairs.items():
            for row in records:
                writer.writerow(
                    {
                        "phase": phase,
                        "model": model,
                        "arm": arm,
                        "length_tokens": row["length_tokens"],
                        "length_label": row["length_label"],
                        "wait_only_mean_ttft_ms": f"{row['wait_mean_ms']:.6f}",
                        "analytic_mean_ttft_ms": f"{row['analytic_mean_ms']:.6f}",
                        "positive_ratio_analytic_over_wait_only_pct": f"{row['ratio_pct']:.6f}",
                        "analytic_minus_wait_only_ms": f"{row['delta_ms']:.6f}",
                        "wait_only_p99_ttft_ms": f"{row['wait_p99_ms']:.6f}",
                        "analytic_p99_ttft_ms": f"{row['analytic_p99_ms']:.6f}",
                    }
                )

    md_path = output_root / f"{group}_pair_comparisons_{phase}.md"
    lines = [
        f"# {group.upper()} paired wait-only vs analytic comparisons ({PHASE_NAMES[phase]})",
        "",
        "Ratio is `analytic TTFT / wait-only TTFT × 100%`; 100% means unchanged, below 100% means analytic is faster, above 100% means analytic is slower.",
        "",
    ]
    for (model, arm), records in pairs.items():
        lines += [
            f"## {MODEL_NAMES[model]} · {_arm_label(group, arm)}",
            "",
            "| input | wait-only mean (ms) | analytic mean (ms) | ratio (%) | analytic - wait (ms) | wait-only p99 (ms) | analytic p99 (ms) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in records:
            lines.append(
                f"| {row['length_label']} | {row['wait_mean_ms']:.2f} | {row['analytic_mean_ms']:.2f} | "
                f"{row['ratio_pct']:.2f} | {row['delta_ms']:+.2f} | {row['wait_p99_ms']:.2f} | {row['analytic_p99_ms']:.2f} |"
            )
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path


def _write_index(
    output_root: Path,
    group: str,
    phases: list[str],
    chart_paths: dict[tuple[str, str, str], Path],
    table_paths: dict[str, Path],
) -> None:
    lines = [
        f"# {group.upper()} pair comparison outputs",
        "",
        "Each chart is one model × tail-arm paired experiment: wait-only (always LOAD) versus analytic.",
        "",
    ]
    for phase in phases:
        lines += [f"## {PHASE_NAMES[phase]}", ""]
        lines.append(f"- [CSV table]({table_paths[phase].name})")
        lines.append(f"- [Markdown tables]({table_paths[phase].with_suffix('.md').name})")
        lines.append("")
        lines.append("| model | arm | chart |")
        lines.append("|---|---|---|")
        for model in MODELS:
            for arm in ARMS:
                chart = chart_paths[(phase, model, arm)]
                lines.append(
                    f"| {MODEL_NAMES[model]} | {_arm_label(group, arm)} | [{chart.stem}]({chart.relative_to(output_root).as_posix()}) |"
                )
        lines.append("")
    (output_root / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/experiments/ssd_tail_latency_groups_chunk_tail_g2_rerun/summary_metrics.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/experiments/ssd_tail_latency_groups_chunk_tail_g2_rerun/pair_comparisons"),
    )
    parser.add_argument("--group", choices=tuple(TAIL_LATENCIES), default=DEFAULT_GROUP)
    parser.add_argument(
        "--phase",
        choices=("controlled", "online_stress", "both"),
        default="both",
    )
    args = parser.parse_args()
    phases = ["controlled", "online_stress"] if args.phase == "both" else [args.phase]

    chart_paths: dict[tuple[str, str, str], Path] = {}
    table_paths: dict[str, Path] = {}
    for phase in phases:
        pairs = _read_pairs(args.input, args.group, phase)
        phase_root = args.output_root / phase
        phase_root.mkdir(parents=True, exist_ok=True)
        for (model, arm), records in pairs.items():
            path = phase_root / f"{model}_{arm}.html"
            path.write_text(_html_document(records, args.group, model, arm, phase), encoding="utf-8")
            chart_paths[(phase, model, arm)] = path
        table_paths[phase] = _write_tables(args.output_root, args.group, phase, pairs)
        print(f"{phase}: wrote {len(pairs)} pair charts and table outputs")
    _write_index(args.output_root, args.group, phases, chart_paths, table_paths)
    print(f"index: {args.output_root / 'index.md'}")


if __name__ == "__main__":
    main()
