#!/usr/bin/env python3
"""Analyze theory-only DeepSeek-V3 service experiment outputs.

The analyzer keeps seed pairing intact: each contrast compares runs generated
from the same arrival/workload seed.  It reports p99 effects only; the default
run count is intentionally not presented as sufficient evidence for p999.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap_ci(values: pd.Series, draws: int = 10_000) -> tuple[float, float]:
    values = values.dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(20260731)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def read_summary(root: Path) -> pd.DataFrame:
    path = root / "service_summary.csv"
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"empty service summary: {path}")
    if "ep_capacity_mode" not in frame.columns:
        frame["ep_capacity_mode"] = "independent"
    if "mean_ep_queue_ms" not in frame.columns:
        frame["mean_ep_queue_ms"] = 0.0
    return frame


def paired_contrast(
    frame: pd.DataFrame,
    *,
    left_scenario: str,
    right_scenario: str,
    label: str,
) -> pd.DataFrame:
    keys = [
        "efficiency_case",
        "ep_capacity_mode",
        "gc_enabled",
        "layerwise",
        "qps",
        "seed",
    ]
    metrics = [
        "ttft_p99_ms",
        "throughput_requests_per_second",
        "mean_ep_queue_ms",
        "mean_gc_blocked_ms",
        "mask_failure_layer_rate",
    ]
    left = frame[frame["scenario"] == left_scenario][keys + metrics].copy()
    right = frame[frame["scenario"] == right_scenario][keys + metrics].copy()
    joined = left.merge(right, on=keys, suffixes=("_left", "_right"))
    rows: list[dict[str, object]] = []
    for grouped_keys, group in joined.groupby(keys[:-1], dropna=False):
        base = dict(zip(keys[:-1], grouped_keys if isinstance(grouped_keys, tuple) else (grouped_keys,)))
        ttft_ratio = group["ttft_p99_ms_right"] / group["ttft_p99_ms_left"]
        throughput_ratio = group["throughput_requests_per_second_right"] / group["throughput_requests_per_second_left"]
        for metric, values in (("ttft_p99_ratio_right_over_left", ttft_ratio), ("throughput_ratio_right_over_left", throughput_ratio)):
            low, high = bootstrap_ci(values)
            rows.append({
                "contrast": label,
                "metric": metric,
                "matched_seeds": len(values),
                "effect_mean": float(values.mean()),
                "bootstrap_ci95_low": low,
                "bootstrap_ci95_high": high,
                **base,
            })
    return pd.DataFrame(rows)


def gc_effect(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "efficiency_case",
        "ep_capacity_mode",
        "scenario",
        "layerwise",
        "qps",
        "seed",
    ]
    metrics = ["ttft_p99_ms", "throughput_requests_per_second", "mean_gc_blocked_ms"]
    off = frame[frame["gc_enabled"] == 0][keys + metrics]
    on = frame[frame["gc_enabled"] == 1][keys + metrics]
    joined = off.merge(on, on=keys, suffixes=("_off", "_on"))
    rows: list[dict[str, object]] = []
    for grouped_keys, group in joined.groupby(keys[:-1], dropna=False):
        base = dict(zip(keys[:-1], grouped_keys if isinstance(grouped_keys, tuple) else (grouped_keys,)))
        values = group["ttft_p99_ms_on"] - group["ttft_p99_ms_off"]
        low, high = bootstrap_ci(values)
        rows.append({
            "metric": "ttft_p99_gc_on_minus_off_ms",
            "matched_seeds": len(values),
            "effect_mean": float(values.mean()),
            "bootstrap_ci95_low": low,
            "bootstrap_ci95_high": high,
            **base,
        })
    return pd.DataFrame(rows)


def severe_gc_effect(normal: pd.DataFrame, severe: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "efficiency_case",
        "ep_capacity_mode",
        "scenario",
        "gc_enabled",
        "layerwise",
        "qps",
        "seed",
    ]
    metrics = ["ttft_p99_ms", "throughput_requests_per_second"]
    normal = normal[normal["gc_enabled"] == 1]
    severe = severe[severe["gc_enabled"] == 1]
    joined = normal[keys + metrics].merge(severe[keys + metrics], on=keys, suffixes=("_normal", "_severe"))
    rows: list[dict[str, object]] = []
    for grouped_keys, group in joined.groupby(keys[:-1], dropna=False):
        base = dict(zip(keys[:-1], grouped_keys if isinstance(grouped_keys, tuple) else (grouped_keys,)))
        values = group["ttft_p99_ms_severe"] / group["ttft_p99_ms_normal"]
        low, high = bootstrap_ci(values)
        rows.append({
            "metric": "ttft_p99_severe_over_native_gc",
            "matched_seeds": len(values),
            "effect_mean": float(values.mean()),
            "bootstrap_ci95_low": low,
            "bootstrap_ci95_high": high,
            **base,
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--factorial-root", type=Path, required=True)
    parser.add_argument("--efficiency-root", type=Path, required=True)
    parser.add_argument("--severe-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    factorial = read_summary(args.factorial_root)
    efficiency = read_summary(args.efficiency_root)
    severe = read_summary(args.severe_root)
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)

    native = paired_contrast(factorial, left_scenario="a_native", right_scenario="b_native", label="B_native_over_A_native")
    gds = paired_contrast(factorial, left_scenario="a_no_gds", right_scenario="a_native", label="A_GDS_over_A_no_GDS")
    gc_swap = paired_contrast(factorial, left_scenario="a_native", right_scenario="a_with_b_gc", label="A_with_B_GC_over_A_native")
    contrasts = pd.concat([native, gds, gc_swap], ignore_index=True)
    contrasts.to_csv(output / "paired_contrasts.csv", index=False)
    gc = gc_effect(factorial)
    gc.to_csv(output / "gc_on_off_effects.csv", index=False)
    robustness = paired_contrast(efficiency, left_scenario="a_native", right_scenario="b_native", label="B_native_over_A_native")
    robustness.to_csv(output / "efficiency_robustness.csv", index=False)
    severe_effects = severe_gc_effect(factorial, severe)
    severe_effects.to_csv(output / "severe_gc_effects.csv", index=False)
    metadata = {
        "status": "theory-only-conditional",
        "inputs": {
            "factorial": str(args.factorial_root.resolve()),
            "efficiency": str(args.efficiency_root.resolve()),
            "severe": str(args.severe_root.resolve()),
        },
        "method": "matched-seed contrasts with nonparametric bootstrap 95% confidence intervals",
        "tail_boundary": "p99 is reported. The available sample size is insufficient to claim p999.",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(contrasts.to_string(index=False))
    print(f"Wrote analysis to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
