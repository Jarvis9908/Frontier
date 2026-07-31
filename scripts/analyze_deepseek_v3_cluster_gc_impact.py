#!/usr/bin/env python3
"""Reframe the DeepSeek-V3 SSD/GC matrix around cluster-level impact.

The input matrix is paired by seed.  The primary estimands are the changes
from the matched GC-off run: achieved-throughput retention and TTFT P99
increase.  SSD profiles are shown separately because the matrix confounds
media, path, bandwidth, and GC parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


COLORS = {
    "a_native/mild": "#16a34a",
    "a_native/severe": "#dc2626",
    "b_native/mild": "#ea580c",
    "b_native/severe": "#111827",
    "a_native/off": "#2563eb",
    "b_native/off": "#7c3aed",
}


def bootstrap_ci(values: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(draws, [0.025, 0.975]))


def paired_impacts(df: pd.DataFrame, samples: int, seed: int) -> pd.DataFrame:
    base = df[df.layerwise == False].copy()  # noqa: E712
    off = base[base.gc_level == "off"]
    rows: list[dict[str, object]] = []
    for gc in ("mild", "severe"):
        current = base[base.gc_level == gc]
        keys = ["profile", "load_fraction", "seed"]
        merged = current.merge(off, on=keys, suffixes=("_gc", "_off"))
        for (profile, load), group in merged.groupby(["profile", "load_fraction"], sort=True):
            retention = 100.0 * group.achieved_qps_gc.to_numpy() / group.achieved_qps_off.to_numpy()
            qps_loss = 100.0 - retention
            ttft_delta_s = (group.ttft_p99_ms_gc.to_numpy() - group.ttft_p99_ms_off.to_numpy()) / 1000.0
            ttft_ratio = group.ttft_p99_ms_gc.to_numpy() / group.ttft_p99_ms_off.to_numpy()
            blocked = group.gc_blocked_load_rate_gc.to_numpy()
            values = {
                "throughput_retention_pct": retention,
                "throughput_loss_pct": qps_loss,
                "ttft_p99_delta_s": ttft_delta_s,
                "ttft_p99_multiplier": ttft_ratio,
                "gc_blocked_load_rate": blocked,
            }
            row: dict[str, object] = {
                "profile": profile,
                "gc_level": gc,
                "load_fraction": load,
                "n_pairs": len(group),
                "off_achieved_qps_mean": float(group.achieved_qps_off.mean()),
                "gc_achieved_qps_mean": float(group.achieved_qps_gc.mean()),
                "off_ttft_p99_s_mean": float(group.ttft_p99_ms_off.mean() / 1000.0),
                "gc_ttft_p99_s_mean": float(group.ttft_p99_ms_gc.mean() / 1000.0),
            }
            for index, (name, array) in enumerate(values.items()):
                low, high = bootstrap_ci(array, samples, seed + index)
                row[f"{name}_mean"] = float(array.mean())
                row[f"{name}_ci95_low"] = low
                row[f"{name}_ci95_high"] = high
            rows.append(row)
    return pd.DataFrame(rows)


def pooled_impacts(impact: pd.DataFrame) -> pd.DataFrame:
    metric_names = [
        "throughput_retention_pct",
        "throughput_loss_pct",
        "ttft_p99_delta_s",
        "ttft_p99_multiplier",
        "gc_blocked_load_rate",
    ]
    rows = []
    for (gc, load), group in impact.groupby(["gc_level", "load_fraction"], sort=True):
        row = {"scope": "a+b_profiles", "gc_level": gc, "load_fraction": load}
        for metric in metric_names:
            row[f"{metric}_mean"] = float(group[f"{metric}_mean"].mean())
            row[f"{metric}_ci95_low"] = float(group[f"{metric}_ci95_low"].min())
            row[f"{metric}_ci95_high"] = float(group[f"{metric}_ci95_high"].max())
        row["off_achieved_qps_mean"] = float(group.off_achieved_qps_mean.mean())
        row["gc_achieved_qps_mean"] = float(group.gc_achieved_qps_mean.mean())
        row["off_ttft_p99_s_mean"] = float(group.off_ttft_p99_s_mean.mean())
        row["gc_ttft_p99_s_mean"] = float(group.gc_ttft_p99_s_mean.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def svg_lines(series: dict[str, tuple[list[float], list[float]]], title: str, y_label: str, path: Path, y_max: float | None = None) -> None:
    width, height = 1040, 620
    left, right, top, bottom = 95, 250, 65, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    xs = np.array([x for points in series.values() for x in points[0]], dtype=float)
    ys = np.array([y for points in series.values() for y in points[1]], dtype=float)
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = 0.0, float(y_max or max(1.0, ys.max() * 1.1))

    def px(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def py(y: float) -> float:
        return top + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#111827}.grid{stroke:#e5e7eb}.axis{stroke:#374151}.line{fill:none;stroke-width:3}</style>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-size="20" font-weight="bold">{title}</text>',
    ]
    for tick in np.linspace(y_min, y_max, 6):
        y = py(float(tick))
        out.append(f'<line class="grid" x1="{left}" y1="{y:.2f}" x2="{left+plot_w}" y2="{y:.2f}"/>')
        out.append(f'<text x="{left-10}" y="{y+5:.2f}" text-anchor="end" font-size="12">{tick:.1f}</text>')
    for tick in sorted(set(xs)):
        x = px(float(tick))
        out.append(f'<line class="grid" x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top+plot_h}"/>')
        out.append(f'<text x="{x:.2f}" y="{top+plot_h+24}" text-anchor="middle" font-size="12">{tick:.2f}</text>')
    out += [
        f'<line class="axis" x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}"/>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}"/>',
        f'<text x="{left+plot_w/2}" y="{height-20}" text-anchor="middle" font-size="14">Load / S0 saturation reference</text>',
        f'<text x="20" y="{top+plot_h/2}" text-anchor="middle" font-size="14" transform="rotate(-90 20 {top+plot_h/2})">{y_label}</text>',
    ]
    for index, (name, (xv, yv)) in enumerate(series.items()):
        color = COLORS.get(name, "#6b7280")
        points = " ".join(f"{px(x):.2f},{py(y):.2f}" for x, y in zip(xv, yv))
        out.append(f'<polyline class="line" stroke="{color}" points="{points}"/>')
        for x, y in zip(xv, yv):
            out.append(f'<circle cx="{px(x):.2f}" cy="{py(y):.2f}" r="4" fill="{color}"/>')
        ly = top + 25 * index
        out.append(f'<line x1="{left+plot_w+20}" y1="{ly}" x2="{left+plot_w+50}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
        out.append(f'<text x="{left+plot_w+58}" y="{ly+5}" font-size="12">{name}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out), encoding="utf-8")


def create_plots(impact: pd.DataFrame, base: pd.DataFrame, plot_dir: Path) -> list[str]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for metric, title, label, filename, ymax in [
        ("throughput_retention_pct_mean", "Cluster throughput retention after SSD GC", "Achieved QPS / GC-off QPS (%)", "cluster_throughput_retention_vs_load.svg", 110),
        ("ttft_p99_delta_s_mean", "Cluster TTFT P99 increase after SSD GC", "TTFT P99 increase (s)", "cluster_ttft_p99_delta_vs_load.svg", None),
    ]:
        series = {}
        for (profile, gc), group in impact.groupby(["profile", "gc_level"], sort=True):
            group = group.sort_values("load_fraction")
            series[f"{profile}/{gc}"] = (group.load_fraction.tolist(), group[metric].tolist())
        path = plot_dir / filename
        svg_lines(series, title, label, path, ymax)
        outputs.append(str(path))

    series = {}
    off = base[base.gc_level == "off"]
    for profile, gc, name in [("a_native", "off", "a_native/off"), ("a_native", "mild", "a_native/mild"), ("a_native", "severe", "a_native/severe"), ("b_native", "off", "b_native/off"), ("b_native", "mild", "b_native/mild"), ("b_native", "severe", "b_native/severe")]:
        group = base[(base.profile == profile) & (base.gc_level == gc)].groupby("load_fraction", as_index=False).achieved_qps.mean().sort_values("load_fraction")
        series[name] = (group.load_fraction.tolist(), group.achieved_qps.tolist())
    path = plot_dir / "cluster_offered_vs_achieved_qps.svg"
    svg_lines(series, "Offered load versus achieved cluster throughput", "Achieved QPS", path, None)
    outputs.append(str(path))
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("outputs/deepseek_v3_formal_sensitivity/s1_sensitivity_summary.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/deepseek_v3_formal_sensitivity/analysis"))
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260731)
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    if len(df) != 216 or df.run_id.nunique() != 216:
        raise SystemExit("analysis requires the complete 216-run S1 matrix")
    impact = paired_impacts(df, args.bootstrap_samples, args.bootstrap_seed)
    pooled = pooled_impacts(impact)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    impact_path = args.output_dir / "cluster_gc_impact_by_profile.csv"
    pooled_path = args.output_dir / "cluster_gc_impact_pooled.csv"
    impact.to_csv(impact_path, index=False)
    pooled.to_csv(pooled_path, index=False)
    plots = create_plots(impact, df[df.layerwise == False], args.output_dir / "plots")  # noqa: E712
    severe_085 = pooled[(pooled.gc_level == "severe") & (pooled.load_fraction == 0.85)].iloc[0]
    summary = {
        "question": "How does cluster inference performance change when SSD GC creates long-tail latency?",
        "run_count": int(len(df)),
        "analysis_scope": "layerwise_off, paired by seed, pooled across a_native and b_native for cluster conclusion",
        "headline_85pct_load": {
            "throughput_retention_pct": float(severe_085.throughput_retention_pct_mean),
            "throughput_loss_pct": float(severe_085.throughput_loss_pct_mean),
            "ttft_p99_delta_s": float(severe_085.ttft_p99_delta_s_mean),
            "ttft_p99_multiplier": float(severe_085.ttft_p99_multiplier_mean),
        },
        "caveats": [
            "severe GC is an intentionally constructed upper-bound stress condition, not a device measurement",
            "a_native versus b_native is a compound profile contrast",
            "three seeds provide low-precision confidence intervals",
            "dummy compute and 512 input/2 output tokens limit external validity",
        ],
        "artifacts": {"by_profile": str(impact_path), "pooled": str(pooled_path), "plots": plots},
    }
    report_path = args.output_dir / "cluster_gc_impact_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
