#!/usr/bin/env python3
"""Summarize DeepSeek-V3 SSD calibration/experiment output directories."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


RUN_RE = re.compile(
    r"(?P<scenario>.+)_gc(?P<gc>[01])_lw(?P<lw>[01])_seed(?P<seed>\d+)$"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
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
        row = {
                **match.groupdict(),
                "gc": int(match["gc"]),
                "layerwise": int(match["lw"]),
                "seed": int(match["seed"]),
                "requests": len(requests),
                "replay_cached_tokens": int(
                    replay["request_cached_prefill_tokens"]
                ),
                "replay_ssd_load_ms": float(replay["ttft_kv_tier_load"]),
                "replay_ttft_ms": float(replay["ttft"]),
                "store_p99_ms": float(
                    requests["tpot_kv_tier_store"].quantile(0.99)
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
    print(result.to_string(index=False))
    print(f"Wrote {len(result)} rows to {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
