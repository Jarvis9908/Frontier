#!/usr/bin/env python3
"""Analyze the DeepSeek-V3 independent-DP vs shared-EP capacity envelope."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_KEYS = [
    "efficiency_case",
    "scenario",
    "ep_capacity_mode",
    "gc_enabled",
    "layerwise",
    "qps",
]
METRICS = [
    "ttft_p99_ms",
    "throughput_requests_per_second",
    "mean_ep_queue_ms",
    "mean_ep_service_ms",
    "shared_ep_capacity_requests_per_second",
    "ep_queue_request_rate",
    "mean_gc_blocked_ms",
    "mask_failure_layer_rate",
]


def bootstrap_ci(values: pd.Series, draws: int = 10_000) -> tuple[float, float]:
    array = values.dropna().to_numpy(dtype=float)
    if len(array) == 0:
        return float("nan"), float("nan")
    if len(array) == 1:
        return float(array[0]), float(array[0])
    rng = np.random.default_rng(20260731)
    samples = rng.choice(array, size=(draws, len(array)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def aggregate_runs(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(GROUP_KEYS, as_index=False)[METRICS]
        .mean()
        .sort_values(GROUP_KEYS)
        .reset_index(drop=True)
    )


def paired_ep_effects(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "efficiency_case",
        "scenario",
        "gc_enabled",
        "layerwise",
        "qps",
        "seed",
    ]
    metrics = [
        "ttft_p99_ms",
        "throughput_requests_per_second",
        "mean_ep_queue_ms",
    ]
    independent = frame[frame["ep_capacity_mode"] == "independent"][
        keys + metrics
    ]
    shared = frame[frame["ep_capacity_mode"] == "shared_fcfs"][keys + metrics]
    joined = independent.merge(
        shared,
        on=keys,
        suffixes=("_independent", "_shared"),
        validate="one_to_one",
    )
    rows: list[dict[str, object]] = []
    for grouped_keys, group in joined.groupby(keys[:-1], dropna=False):
        base = dict(zip(keys[:-1], grouped_keys))
        effects = {
            "ttft_p99_shared_over_independent": (
                group["ttft_p99_ms_shared"]
                / group["ttft_p99_ms_independent"]
            ),
            "throughput_shared_over_independent": (
                group["throughput_requests_per_second_shared"]
                / group["throughput_requests_per_second_independent"]
            ),
            "mean_ep_queue_shared_ms": group["mean_ep_queue_ms_shared"],
        }
        for metric, values in effects.items():
            low, high = bootstrap_ci(values)
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "matched_seeds": len(values),
                    "effect_mean": float(values.mean()),
                    "bootstrap_ci95_low": low,
                    "bootstrap_ci95_high": high,
                }
            )
    return pd.DataFrame(rows).sort_values(
        [*keys[:-1], "metric"]
    ).reset_index(drop=True)


def native_ab_effects(frame: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "efficiency_case",
        "ep_capacity_mode",
        "gc_enabled",
        "layerwise",
        "qps",
        "seed",
    ]
    metrics = ["ttft_p99_ms", "throughput_requests_per_second"]
    a = frame[frame["scenario"] == "a_native"][keys + metrics]
    b = frame[frame["scenario"] == "b_native"][keys + metrics]
    joined = a.merge(b, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    rows: list[dict[str, object]] = []
    for grouped_keys, group in joined.groupby(keys[:-1], dropna=False):
        base = dict(zip(keys[:-1], grouped_keys))
        effects = {
            "ttft_p99_b_over_a": (
                group["ttft_p99_ms_b"] / group["ttft_p99_ms_a"]
            ),
            "throughput_b_over_a": (
                group["throughput_requests_per_second_b"]
                / group["throughput_requests_per_second_a"]
            ),
        }
        for metric, values in effects.items():
            low, high = bootstrap_ci(values)
            rows.append(
                {
                    **base,
                    "metric": metric,
                    "matched_seeds": len(values),
                    "effect_mean": float(values.mean()),
                    "bootstrap_ci95_low": low,
                    "bootstrap_ci95_high": high,
                }
            )
    return pd.DataFrame(rows).sort_values(
        [*keys[:-1], "metric"]
    ).reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    source = args.input_root.resolve() / "service_summary.csv"
    frame = pd.read_csv(source)
    required = set(GROUP_KEYS + METRICS + ["seed"])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"missing required columns in {source}: {missing}")

    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    aggregate = aggregate_runs(frame)
    ep_effects = paired_ep_effects(frame)
    ab_effects = native_ab_effects(frame)
    aggregate.to_csv(output / "aggregate_summary.csv", index=False)
    ep_effects.to_csv(output / "paired_ep_effects.csv", index=False)
    ab_effects.to_csv(output / "native_ab_effects.csv", index=False)
    metadata = {
        "status": "theory-only-capacity-envelope",
        "input": str(source),
        "runs": len(frame),
        "matched_seeds": sorted(int(value) for value in frame["seed"].unique()),
        "method": (
            "matched-seed comparison of independent DP-local compute and one "
            "arrival-ordered FCFS server for aggregate EP64 expert demand"
        ),
        "boundary": (
            "shared_fcfs is a capacity envelope, not a cycle-accurate "
            "cross-DP/EP layer scheduler"
        ),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(aggregate.to_string(index=False))
    print(f"Wrote shared-EP validation analysis to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
