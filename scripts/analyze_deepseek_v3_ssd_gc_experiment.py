#!/usr/bin/env python3
"""Summarize DeepSeek-V3 SSD calibration/experiment output directories."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


RUN_RE = re.compile(
    r"(?P<scenario>.+)_gc(?P<gc>[01])_lw(?P<lw>[01])_seed(?P<seed>\d+)$"
)

SCENARIO_FACTORS = {
    "a_native": ("A", 1, "A"),
    "a_no_gds": ("A", 0, "A"),
    "a_with_b_gc": ("A", 1, "B"),
    "a_no_gds_with_b_gc": ("A", 0, "B"),
    "b_native": ("B", 0, "B"),
    "b_with_gds": ("B", 1, "B"),
    "b_with_a_gc": ("B", 0, "A"),
    "b_with_gds_with_a_gc": ("B", 1, "A"),
}


def bootstrap_ci(values: list[float], *, draws: int = 10_000) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], values[0]
    rng = np.random.default_rng(20260731)
    samples = rng.choice(np.asarray(values), size=(draws, len(values)), replace=True)
    means = samples.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def factorial_effects(result: pd.DataFrame) -> pd.DataFrame:
    """Matched-seed balanced contrasts; latency effects are high-minus-low."""
    metrics = (
        "ttft_p99_ms",
        "e2e_p99_ms",
        "load_p99_ms",
        "gc_blocked_p99_ms",
        "tokens_per_second",
    )
    factor_levels = {
        "media": ("A", "B"),
        "gds": (0, 1),
        "gc_profile": ("A", "B"),
        "layerwise": (0, 1),
    }
    rows: list[dict[str, object]] = []
    for gc_enabled in (0, 1):
        subset = result[result["gc"] == gc_enabled]
        if subset.empty:
            continue
        for factor, (low, high) in factor_levels.items():
            if factor == "gc_profile" and gc_enabled == 0:
                continue
            for metric in metrics:
                seed_deltas: list[float] = []
                for _, seed_rows in subset.groupby("seed"):
                    low_values = seed_rows[seed_rows[factor] == low][metric]
                    high_values = seed_rows[seed_rows[factor] == high][metric]
                    if len(low_values) and len(high_values):
                        seed_deltas.append(
                            float(high_values.mean() - low_values.mean())
                        )
                ci_low, ci_high = bootstrap_ci(seed_deltas)
                rows.append(
                    {
                        "gc": gc_enabled,
                        "factor": factor,
                        "contrast": f"{high}-{low}",
                        "metric": metric,
                        "matched_seeds": len(seed_deltas),
                        "effect_mean": (
                            float(np.mean(seed_deltas))
                            if seed_deltas else float("nan")
                        ),
                        "bootstrap_ci95_low": ci_low,
                        "bootstrap_ci95_high": ci_high,
                    }
                )
    return pd.DataFrame(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--effects", type=Path, default=None)
    args = parser.parse_args()

    run_root = args.output_root / "deepseek_v3" / "online_serving"
    rows = []
    for run_dir in sorted(run_root.iterdir()):
        match = RUN_RE.fullmatch(run_dir.name)
        request_path = run_dir / "request_metrics.csv"
        system_path = run_dir / "system_metrics.json"
        if match is None or not request_path.exists() or not system_path.exists():
            continue
        requests = pd.read_csv(request_path).sort_values("Request Id")
        system = json.loads(system_path.read_text(encoding="utf-8"))
        replay = requests.iloc[-1]
        scenario = match["scenario"]
        if scenario not in SCENARIO_FACTORS:
            continue
        media, gds, gc_profile = SCENARIO_FACTORS[scenario]
        row = {
                **match.groupdict(),
                "media": media,
                "gds": gds,
                "gc_profile": gc_profile,
                "gc": int(match["gc"]),
                "layerwise": int(match["lw"]),
                "seed": int(match["seed"]),
                "requests": len(requests),
                "replay_cached_tokens": int(
                    replay["request_cached_prefill_tokens"]
                ),
                "replay_ssd_load_ms": float(replay["ttft_kv_tier_load"]),
                "replay_ttft_ms": float(replay["ttft"]),
                "ttft_p50_ms": float(requests["ttft"].quantile(0.50)),
                "ttft_p95_ms": float(requests["ttft"].quantile(0.95)),
                "ttft_p99_ms": float(requests["ttft"].quantile(0.99)),
                "e2e_p50_ms": float(
                    requests["request_e2e_time"].quantile(0.50)
                ),
                "e2e_p95_ms": float(
                    requests["request_e2e_time"].quantile(0.95)
                ),
                "store_p99_ms": float(
                    requests["tpot_kv_tier_store"].quantile(0.99)
                ),
                "load_p99_ms": float(
                    requests["ttft_kv_tier_load"].quantile(0.99)
                ),
                "gc_blocked_p99_ms": float(
                    requests["ttft_kv_tier_load_gc_blocked"].quantile(0.99)
                ),
                "e2e_p99_ms": float(
                    system["request_e2e_time_statistics"]["p99"]
                ),
                "tokens_per_second": float(
                    system["throughput_metrics"]["tokens_per_second"]
                ),
            }
        optional_replay_columns = {
            "replay_ssd_load_raw_ms": "ttft_kv_tier_load_raw",
            "replay_layerwise_hidden_ms": (
                "ttft_kv_tier_load_layerwise_hidden"
            ),
            "replay_ssd_queue_wait_ms": "ttft_kv_tier_load_queue_wait",
            "replay_gc_blocked_ms": "ttft_kv_tier_load_gc_blocked",
        }
        for output_name, source_name in optional_replay_columns.items():
            row[output_name] = (
                float(replay[source_name])
                if source_name in requests.columns
                else 0.0
            )
        rows.append(row)
    if not rows:
        raise SystemExit(f"No completed runs found under {run_root}")

    result = pd.DataFrame(rows).sort_values(
        ["scenario", "gc", "layerwise", "seed"]
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.summary, index=False)
    effects_path = args.effects or args.summary.with_name(
        f"{args.summary.stem}_effects.csv"
    )
    effects = factorial_effects(result)
    effects.to_csv(effects_path, index=False)
    manifest_path = args.output_root / "command_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    metadata_path = args.summary.with_name(f"{args.summary.stem}_metadata.json")
    metadata = {
        "status": manifest.get("status", "unknown"),
        "source_manifest": {
            "path": str(manifest_path.resolve()),
            "sha256": file_sha256(manifest_path) if manifest_path.exists() else None,
        },
        "summary": {
            "path": str(args.summary.resolve()),
            "sha256": file_sha256(args.summary),
            "rows": len(result),
            "columns": list(result.columns),
        },
        "effects": {
            "path": str(effects_path.resolve()),
            "sha256": file_sha256(effects_path),
            "rows": len(effects),
            "bootstrap_draws": 10_000,
            "method": "matched-seed balanced high-minus-low contrasts",
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(result.to_string(index=False))
    print(f"Wrote {len(result)} rows to {args.summary}")
    print(f"Wrote {len(effects)} effects to {effects_path}")
    print(f"Wrote summary metadata to {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
