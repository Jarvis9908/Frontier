#!/usr/bin/env python3
"""Analyze the completed DeepSeek-V3 SSD/GC sensitivity matrix.

The analysis is deliberately paired by seed.  It reports percentile bootstrap
confidence intervals, but also records that three seeds provide weak interval
precision and that SSD profile is a compound treatment (media + path + GC).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

METRICS = (
    "achieved_qps",
    "ttft_p99_ms",
    "e2e_p99_ms",
    "gc_blocked_load_rate",
    "kv_load_gc_blocked_max_ms",
    "layerwise_hidden_p99_ms",
)
LOAD_COLORS = {
    "a_native/off": "#2563eb",
    "a_native/mild": "#16a34a",
    "a_native/severe": "#dc2626",
    "b_native/off": "#7c3aed",
    "b_native/mild": "#ea580c",
    "b_native/severe": "#111827",
}


def bootstrap_mean_ci(
    values: Iterable[float], *, samples: int, seed: int
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(array, size=(samples, array.size), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def aggregate(df: pd.DataFrame, samples: int, seed: int) -> pd.DataFrame:
    keys = ["load_fraction", "profile", "gc_level", "layerwise"]
    rows: list[dict[str, object]] = []
    for group_key, group in df.groupby(keys, sort=True):
        row = dict(zip(keys, group_key))
        row["n_seeds"] = int(group.seed.nunique())
        for index, metric in enumerate(METRICS):
            values = group[metric].astype(float)
            low, high = bootstrap_mean_ci(
                values, samples=samples, seed=seed + index
            )
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1))
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_effect(
    df: pd.DataFrame,
    *,
    comparison: str,
    left_filter: dict[str, object],
    right_filter: dict[str, object],
    group_fields: list[str],
    samples: int,
    seed: int,
) -> list[dict[str, object]]:
    left = df.copy()
    right = df.copy()
    for key, value in left_filter.items():
        left = left[left[key] == value]
    for key, value in right_filter.items():
        right = right[right[key] == value]
    join_fields = [*group_fields, "seed"]
    merged = left.merge(right, on=join_fields, suffixes=("_left", "_right"))
    rows: list[dict[str, object]] = []
    for group_key, group in merged.groupby(group_fields, sort=True):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        base = dict(zip(group_fields, group_key))
        for metric_index, metric in enumerate(METRICS):
            delta = group[f"{metric}_left"] - group[f"{metric}_right"]
            low, high = bootstrap_mean_ci(
                delta, samples=samples, seed=seed + metric_index
            )
            rows.append(
                {
                    "comparison": comparison,
                    **base,
                    "metric": metric,
                    "n_pairs": int(len(delta)),
                    "left_mean": float(group[f"{metric}_left"].mean()),
                    "right_mean": float(group[f"{metric}_right"].mean()),
                    "mean_paired_delta": float(delta.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return rows


def paired_effects(
    df: pd.DataFrame, *, samples: int, seed: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for gc_level in ("mild", "severe"):
        rows.extend(
            _paired_effect(
                df,
                comparison=f"gc_{gc_level}_minus_off",
                left_filter={"gc_level": gc_level},
                right_filter={"gc_level": "off"},
                group_fields=["load_fraction", "profile", "layerwise"],
                samples=samples,
                seed=seed,
            )
        )
    rows.extend(
        _paired_effect(
            df,
            comparison="ssd_a_minus_b",
            left_filter={"profile": "a_native"},
            right_filter={"profile": "b_native"},
            group_fields=["load_fraction", "gc_level", "layerwise"],
            samples=samples,
            seed=seed + 100,
        )
    )
    rows.extend(
        _paired_effect(
            df,
            comparison="layerwise_on_minus_off",
            left_filter={"layerwise": True},
            right_filter={"layerwise": False},
            group_fields=["load_fraction", "profile", "gc_level"],
            samples=samples,
            seed=seed + 200,
        )
    )
    return pd.DataFrame(rows)


def _svg_line_chart(
    series: dict[str, tuple[list[float], list[float]]],
    *,
    title: str,
    x_label: str,
    y_label: str,
    output: Path,
) -> None:
    width, height = 980, 600
    left, right, top, bottom = 90, 220, 65, 75
    plot_w, plot_h = width - left - right, height - top - bottom
    xs = np.asarray([x for points in series.values() for x in points[0]], dtype=float)
    ys = np.asarray([y for points in series.values() for y in points[1]], dtype=float)
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = min(0.0, float(ys.min())), float(ys.max())
    y_max = y_max * 1.08 if y_max else 1.0

    def px(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def py(y: float) -> float:
        return top + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#111827}'
        '.grid{stroke:#e5e7eb;stroke-width:1}.axis{stroke:#374151;stroke-width:1.5}'
        '.line{fill:none;stroke-width:2.5}</style>',
        f'<text x="{width/2}" y="32" text-anchor="middle" '
        f'font-size="20" font-weight="bold">{title}</text>',
    ]
    for tick in np.linspace(y_min, y_max, 6):
        y = py(float(tick))
        parts.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{left+plot_w}" y2="{y:.2f}"/>')
        parts.append(f'<text x="{left-10}" y="{y+5:.2f}" text-anchor="end" font-size="12">{tick:.2f}</text>')
    for tick in sorted(set(xs)):
        x = px(float(tick))
        parts.append(f'<line class="grid" x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+plot_h}"/>')
        parts.append(f'<text x="{x:.2f}" y="{top+plot_h+24}" text-anchor="middle" font-size="12">{tick:.2f}</text>')
    parts.extend(
        [
            f'<line class="axis" x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}"/>',
            f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}"/>',
            f'<text x="{left+plot_w/2}" y="{height-18}" text-anchor="middle" font-size="14">{x_label}</text>',
            f'<text x="20" y="{top+plot_h/2}" text-anchor="middle" font-size="14" transform="rotate(-90 20 {top+plot_h/2})">{y_label}</text>',
        ]
    )
    for series_index, (name, (x_values, y_values)) in enumerate(series.items()):
        color = LOAD_COLORS.get(name, f"hsl({series_index * 47 % 360},65%,45%)")
        points = " ".join(
            f"{px(float(x)):.2f},{py(float(y)):.2f}"
            for x, y in zip(x_values, y_values)
        )
        parts.append(f'<polyline class="line" stroke="{color}" points="{points}"/>')
        for x, y in zip(x_values, y_values):
            parts.append(f'<circle cx="{px(float(x)):.2f}" cy="{py(float(y)):.2f}" r="3.5" fill="{color}"/>')
        legend_y = top + 24 * series_index
        parts.append(f'<line x1="{left+plot_w+25}" y1="{legend_y}" x2="{left+plot_w+55}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{left+plot_w+63}" y="{legend_y+5}" font-size="12">{name}</text>')
    parts.append("</svg>")
    output.write_text("\n".join(parts), encoding="utf-8")


def create_plots(aggregate_df: pd.DataFrame, output_dir: Path) -> list[str]:
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    base = aggregate_df[aggregate_df.layerwise == False]  # noqa: E712
    outputs: list[str] = []
    for metric, title, y_label, filename in (
        ("achieved_qps_mean", "Throughput vs offered load", "Achieved QPS", "throughput_vs_load.svg"),
        ("ttft_p99_ms_mean", "TTFT P99 vs offered load", "TTFT P99 (ms)", "ttft_p99_vs_load.svg"),
        ("gc_blocked_load_rate_mean", "GC-blocked KV loads", "Blocked load fraction", "gc_blocked_rate_vs_load.svg"),
    ):
        series = {}
        for (profile, gc), group in base.groupby(["profile", "gc_level"], sort=True):
            group = group.sort_values("load_fraction")
            series[f"{profile}/{gc}"] = (
                group.load_fraction.tolist(),
                group[metric].tolist(),
            )
        path = plot_dir / filename
        _svg_line_chart(
            series,
            title=title,
            x_label="Load / saturation reference",
            y_label=y_label,
            output=path,
        )
        outputs.append(str(path))
    layerwise = aggregate_df[aggregate_df.layerwise == True]  # noqa: E712
    series = {}
    for profile, group in layerwise.groupby("profile", sort=True):
        group = group.groupby("load_fraction", as_index=False)[
            "layerwise_hidden_p99_ms_mean"
        ].mean()
        series[str(profile)] = (
            group.load_fraction.tolist(),
            group.layerwise_hidden_p99_ms_mean.tolist(),
        )
    path = plot_dir / "layerwise_hidden_vs_load.svg"
    _svg_line_chart(
        series,
        title="Layer-wise overlap hidden latency",
        x_label="Load / saturation reference",
        y_label="Hidden P99 latency (ms)",
        output=path,
    )
    outputs.append(str(path))
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "outputs/deepseek_v3_formal_sensitivity/s1_sensitivity_summary.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/deepseek_v3_formal_sensitivity/analysis"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    required = {
        "load_fraction",
        "profile",
        "gc_level",
        "layerwise",
        "seed",
        *METRICS,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"missing required columns: {missing}")
    if len(df) != 216 or df.run_id.nunique() != 216:
        raise SystemExit("analysis requires the complete 216-run S1 matrix")
    if (df.completion_rate < 1.0).any():
        raise SystemExit("analysis refuses incomplete simulation runs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_df = aggregate(
        df, samples=args.bootstrap_samples, seed=args.bootstrap_seed
    )
    effects_df = paired_effects(
        df, samples=args.bootstrap_samples, seed=args.bootstrap_seed
    )
    aggregate_path = args.output_dir / "aggregate_with_bootstrap_ci.csv"
    effects_path = args.output_dir / "paired_effects_with_bootstrap_ci.csv"
    aggregate_df.to_csv(aggregate_path, index=False)
    effects_df.to_csv(effects_path, index=False)
    plots = create_plots(aggregate_df, args.output_dir)
    report = {
        "status": "hypothesis-sensitivity-not-device-calibrated",
        "input": str(args.input.resolve()),
        "run_count": int(len(df)),
        "seed_count": int(df.seed.nunique()),
        "bootstrap": {
            "method": "paired percentile bootstrap for contrasts",
            "samples": args.bootstrap_samples,
            "seed": args.bootstrap_seed,
            "warning": "Only three seeds; confidence intervals are low precision.",
        },
        "identifiability_warning": (
            "a_native versus b_native is a compound SSD-profile contrast. "
            "Bandwidth, GDS path, and GC mitigation cannot be identified as "
            "separate causal effects from this matrix."
        ),
        "severe_gc_warning": (
            "The severe GC profile is an extreme hypothesis upper bound, not "
            "a measured characteristic of SSD-A or SSD-B."
        ),
        "artifacts": {
            "aggregate_csv": str(aggregate_path),
            "paired_effects_csv": str(effects_path),
            "plots": plots,
        },
    }
    (args.output_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
