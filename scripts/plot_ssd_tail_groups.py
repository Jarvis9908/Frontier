#!/usr/bin/env python3
"""Plot one dual-axis chart per tail group with separate models and arms."""

from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path


GROUPS = ("g0", "g1", "g2", "g3", "g4")
MODELS = ("v4", "k3")
ARMS = ("avg", "p999", "p9999", "p99999")
ARM_COLORS = {
    "avg": "#2563eb",
    "p999": "#dc2626",
    "p9999": "#d97706",
    "p99999": "#7c3aed",
}
LENGTHS = (32768, 65536, 131072, 262144, 524288, 1048576)
GROUP_NAMES = {
    "g0": "original probability",
    "g1": "low tail",
    "g2": "transition tail",
    "g3": "high tail",
    "g4": "extreme tail",
}
MODEL_NAMES = {"v4": "DeepSeek-V4-Pro", "k3": "Kimi-K3"}


def _nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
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
    while value <= stop + nice_step * 0.01 and len(ticks) < 9:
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


def _load_series(
    rows: list[dict[str, str]], group: str, phase: str
) -> tuple[
    dict[str, dict[str, dict[int, dict[str, float]]]],
    dict[str, dict[str, dict[int, float]]],
]:
    series: dict[str, dict[str, dict[int, dict[str, float]]]] = {
        model: {arm: {} for arm in ARMS} for model in MODELS
    }
    baseline: dict[str, dict[str, dict[int, float]]] = {
        model: {arm: {} for arm in ARMS} for model in MODELS
    }
    analytic_rows: list[dict[str, str]] = []
    for row in rows:
        if row.get("tail_group") != group:
            continue
        if row.get("phase") != phase:
            continue
        model = row["model"]
        arm = row["arm"]
        length = int(row["length_tokens"])
        if model not in series or arm not in series[model]:
            continue
        if row.get("strategy") == "wait_only":
            baseline[model][arm][length] = float(row["mean_ttft_ms"])
        elif row.get("strategy") == "analytic":
            analytic_rows.append(row)

    for row in analytic_rows:
        model = row["model"]
        arm = row["arm"]
        length = int(row["length_tokens"])
        ttft_ms = float(row["mean_ttft_ms"])
        wait_only_ms = baseline[model][arm][length]
        series[model][arm][length] = {
            "ttft": ttft_ms,
            # Use a positive relative-TTFT ratio for the chart.  100% means
            # the analytic policy matches wait-only; below 100% is faster and
            # above 100% is slower.  Keep the signed improvement_pct in the
            # experiment CSVs for loss/regression analysis.
            "ratio": (ttft_ms / wait_only_ms) * 100.0,
        }
    for model in MODELS:
        for arm in ARMS:
            if set(series[model][arm]) != set(LENGTHS):
                raise RuntimeError(
                    f"{group}/{model}/{arm}: expected all six input lengths"
                )
            if set(baseline[model][arm]) != set(LENGTHS):
                raise RuntimeError(
                    f"{group}/{model}/{arm}: expected all six baseline lengths"
                )
    return series, baseline


def _panel_svg(
    root_id: str,
    group: str,
    model: str,
    series: dict[str, dict[int, dict[str, float]]],
    baseline: dict[str, dict[int, float]],
    show_legend: bool,
) -> str:
    width, height = 930, 430
    left, right, top, bottom = 90, 840, 76, 335
    plot_width = right - left
    plot_height = bottom - top
    ttft_values = [series[arm][length]["ttft"] for arm in ARMS for length in LENGTHS]
    ttft_values += [baseline[arm][length] for arm in ARMS for length in LENGTHS]
    ratio_values = [series[arm][length]["ratio"] for arm in ARMS for length in LENGTHS]

    left_ticks = _nice_ticks(0.0, max(ttft_values) * 1.08)
    left_low, left_high = left_ticks[0], left_ticks[-1]
    ratio_span = max(max(ratio_values) - min(ratio_values), 1.0)
    ratio_low = min(0.0, min(ratio_values)) - ratio_span * 0.08
    ratio_high = max(0.0, max(ratio_values)) + ratio_span * 0.08
    right_ticks = _nice_ticks(ratio_low, ratio_high)
    right_low, right_high = right_ticks[0], right_ticks[-1]

    def x_at(index: int) -> float:
        return left + index * plot_width / (len(LENGTHS) - 1)

    def y_left(value: float) -> float:
        return bottom - (value - left_low) / max(left_high - left_low, 1e-9) * plot_height

    def y_right(value: float) -> float:
        return bottom - (value - right_low) / max(right_high - right_low, 1e-9) * plot_height

    arm_class = {arm: f"arm-{arm}" for arm in ARMS}
    lines: list[str] = [
        f'    <svg class="panel" viewBox="0 0 {width} {height}" role="img" aria-labelledby="{root_id}-{model}-title {root_id}-{model}-desc">',
        f'      <title id="{root_id}-{model}-title">{html.escape(GROUP_NAMES[group])} · {html.escape(MODEL_NAMES[model])}</title>',
        f'      <desc id="{root_id}-{model}-desc">Paired wait-only and analytic TTFT results for avg, p999, p9999, and p99999, plus the positive analytic-to-wait-only ratio.</desc>',
        f'      <text class="panel-title" x="{width / 2:.1f}" y="28" text-anchor="middle">{html.escape(MODEL_NAMES[model])}</text>',
        f'      <text class="axis-title" data-axis="y" x="23" y="215" text-anchor="middle" transform="rotate(-90 23 215)">TTFT (ms)</text>',
        f'      <text class="axis-title" data-axis="y-right" x="905" y="215" text-anchor="middle" transform="rotate(90 905 215)">TTFT ratio: analytic / wait-only (%)</text>',
    ]

    for tick in left_ticks:
        y = y_left(tick)
        lines.append(
            f'      <line class="grid" x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}"></line>'
        )
        lines.append(
            f'      <text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end">{html.escape(_fmt(tick))}</text>'
        )
    for tick in right_ticks:
        y = y_right(tick)
        lines.append(
            f'      <text x="{right + 10}" y="{y + 4:.2f}" text-anchor="start">{html.escape(_fmt(tick, "%"))}</text>'
        )

    lines += [
        f'      <line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"></line>',
        f'      <line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"></line>',
        f'      <line class="axis" x1="{right}" y1="{top}" x2="{right}" y2="{bottom}"></line>',
    ]

    for index, length in enumerate(LENGTHS):
        x = x_at(index)
        label = f"{length // 1024}K" if length < 1048576 else "1M"
        lines.append(
            f'      <text x="{x:.2f}" y="{bottom + 24}" text-anchor="middle">{label}</text>'
        )

    for arm in ARMS:
        baseline_points = [
            (x_at(index), y_left(baseline[arm][length]))
            for index, length in enumerate(LENGTHS)
        ]
        lines.append(
            f'      <path class="baseline {arm_class[arm]}" d="{_path(baseline_points)}"></path>'
        )
        ttft_points = [
            (x_at(index), y_left(series[arm][length]["ttft"]))
            for index, length in enumerate(LENGTHS)
        ]
        ratio_points = [
            (x_at(index), y_right(series[arm][length]["ratio"]))
            for index, length in enumerate(LENGTHS)
        ]
        lines.append(
            f'      <path class="ttft {arm_class[arm]}" d="{_path(ttft_points)}"></path>'
        )
        lines.append(
            f'      <path class="ratio {arm_class[arm]}" d="{_path(ratio_points)}"></path>'
        )
        for index, length in enumerate(LENGTHS):
            point = series[arm][length]
            tooltip = html.escape(
                f"{MODEL_NAMES[model]} {arm} {length // 1024 if length < 1048576 else 1024}K: "
                f"analytic TTFT {point['ttft']:.1f} ms; always-load {baseline[arm][length]:.1f} ms; "
                f"ratio analytic/wait-only {point['ratio']:.2f}%"
            )
            x = x_at(index)
            lines.append(
                f'      <circle class="point {arm_class[arm]}" cx="{x:.2f}" cy="{y_left(point["ttft"]):.2f}" r="3.5" data-tooltip="{tooltip}"></circle>'
            )
            lines.append(
                f'      <circle class="point ratio-point {arm_class[arm]}" cx="{x:.2f}" cy="{y_right(point["ratio"]):.2f}" r="3.5" data-tooltip="{tooltip}"></circle>'
            )

    if show_legend:
        legend_y = height - 53
        x = left
        for arm in ARMS:
            lines.append(
                f'      <line class="legend-line {arm_class[arm]}" x1="{x}" y1="{legend_y}" x2="{x + 28}" y2="{legend_y}"></line>'
            )
            lines.append(
            f'      <text class="legend-label" x="{x + 35}" y="{legend_y + 4}">{arm} pair</text>'
            )
            x += 105
        lines += [
            f'      <line class="style-key" x1="{x + 10}" y1="{legend_y}" x2="{x + 38}" y2="{legend_y}"></line>',
            f'      <text class="legend-label" x="{x + 45}" y="{legend_y + 4}">analytic TTFT</text>',
            f'      <line class="style-key ratio-key" x1="{x + 95}" y1="{legend_y}" x2="{x + 123}" y2="{legend_y}"></line>',
            f'      <text class="legend-label" x="{x + 130}" y="{legend_y + 4}">pair ratio</text>',
            f'      <line class="style-key baseline-key" x1="{x + 225}" y1="{legend_y}" x2="{x + 253}" y2="{legend_y}"></line>',
            f'      <text class="legend-label" x="{x + 260}" y="{legend_y + 4}">wait-only</text>',
        ]

    lines += [
        f'      <text class="axis-title" data-axis="x" x="{width / 2:.1f}" y="{height - 17}" text-anchor="middle">Input length</text>',
        "    </svg>",
    ]
    return "\n".join(lines)


def _chart_fragment(
    group: str,
    series: dict[str, dict[str, dict[int, dict[str, float]]]],
    baseline: dict[str, dict[str, dict[int, float]]],
    phase: str,
) -> str:
    root_id = f"ssd-tail-{group}-detailed-chart"
    css = [
        f"#{root_id} {{ color: var(--foreground, #1f2937); font-family: inherit; width: 100%; }}",
        f"#{root_id} figure {{ margin: 0; }}",
        f"#{root_id} .chart-title {{ color: var(--foreground, #1f2937); font-size: 18px; font-weight: 500; margin-bottom: .15rem; }}",
        f"#{root_id} .chart-subtitle {{ color: var(--muted-foreground, #6b7280); font-size: 12px; margin-bottom: .25rem; }}",
        f"#{root_id} svg.panel {{ display: block; width: 100%; height: auto; overflow: visible; margin-block: .4rem; }}",
        f"#{root_id} text {{ fill: var(--foreground, #1f2937); font-size: 12px; }}",
        f"#{root_id} .panel-title {{ font-size: 17px; font-weight: 500; }}",
        f"#{root_id} .grid {{ stroke: var(--border, #d1d5db); stroke-opacity: .6; stroke-width: 1; }}",
        f"#{root_id} .axis {{ stroke: currentColor; stroke-opacity: .75; stroke-width: 1; }}",
        f"#{root_id} .ttft {{ fill: none; stroke-width: 2.5; }}",
        f"#{root_id} .baseline {{ fill: none; stroke-width: 1.8; stroke-dasharray: 3 4; opacity: .55; }}",
        f"#{root_id} .ratio {{ fill: none; stroke-width: 2.5; stroke-dasharray: 8 5; }}",
        f"#{root_id} .point {{ stroke: var(--background, #ffffff); stroke-width: 1.5; }}",
        f"#{root_id} .ratio-point {{ opacity: .95; }}",
        f"#{root_id} .legend-label {{ dominant-baseline: middle; }}",
        f"#{root_id} .style-key {{ stroke: currentColor; stroke-width: 2.5; }}",
        f"#{root_id} .ratio-key {{ stroke-dasharray: 8 5; }}",
        f"#{root_id} .baseline-key {{ stroke-dasharray: 3 4; opacity: .55; }}",
    ]
    for index, arm in enumerate(ARMS, start=1):
        css += [
            # Keep a fallback color so the generated fragment also renders
            # when opened as a standalone HTML file outside the visualization
            # host, where --viz-series-* is not defined.
            f"#{root_id} .arm-{arm} {{ stroke: var(--viz-series-{index}, {ARM_COLORS[arm]}); }}",
            f"#{root_id} circle.arm-{arm} {{ fill: var(--viz-series-{index}, {ARM_COLORS[arm]}); }}",
        ]
    parts = [
        f'<div id="{root_id}" class="ssd-tail-detailed-chart">',
        "  <style>",
        *[f"    {line}" for line in css],
        "  </style>",
        "  <figure>",
        f'    <div class="chart-title">{html.escape(group.upper())} · {html.escape(GROUP_NAMES[group])}</div>',
        f'    <div class="chart-subtitle">{html.escape(phase)} · each color is one wait-only vs analytic pair · solid = analytic TTFT, dotted = wait-only, dashed = positive analytic/wait-only ratio; 100% = unchanged</div>',
        _panel_svg(root_id, group, "v4", series["v4"], baseline["v4"], show_legend=True),
        _panel_svg(root_id, group, "k3", series["k3"], baseline["k3"], show_legend=False),
        "  </figure>",
        "</div>",
        "",
    ]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/experiments/ssd_tail_latency_groups/summary_metrics.csv"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/experiments/ssd_tail_latency_groups/charts"),
    )
    parser.add_argument(
        "--phase",
        choices=("online_stress", "controlled"),
        default="online_stress",
        help="Experiment phase to plot; each arm is paired wait-only vs analytic.",
    )
    parser.add_argument(
        "--groups",
        default=",".join(GROUPS),
        help="Comma-separated tail groups to render; useful for a partial rerun.",
    )
    parser.add_argument("--visual-root", type=Path, required=True)
    args = parser.parse_args()

    groups = tuple(item.strip() for item in str(args.groups).split(",") if item.strip())
    unknown = [group for group in groups if group not in GROUPS]
    if unknown:
        parser.error(f"unknown groups: {', '.join(unknown)}")
    if not groups:
        parser.error("--groups must select at least one group")

    with args.input.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.visual_root.mkdir(parents=True, exist_ok=True)

    for group in groups:
        series, baseline = _load_series(rows, group, args.phase)
        fragment = _chart_fragment(group, series, baseline, args.phase)
        filename = (
            f"{group}-tail-ttft-optimization.html"
            if args.phase == "online_stress"
            else f"{group}-tail-ttft-optimization-controlled.html"
        )
        (args.visual_root / filename).write_text(fragment, encoding="utf-8")
        (args.output_root / filename).write_text(fragment, encoding="utf-8")

    print(f"wrote {len(groups)} detailed group charts to {args.visual_root}")


if __name__ == "__main__":
    main()
