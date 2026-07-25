#!/usr/bin/env python3
"""Phase 4 two-SSD comparison harness.

Sweeps SSD-GDS (mitigated: high op_factor, low sigma, GDS on) vs SSD-noGDS
(unmitigated: low op_factor, high sigma, GDS off) over multiple seeds, runs the
shared multi-tier workload trace, and aggregates pooled (across seeds) p99/p999
TTFT/TPOT plus per-seed mean+std. Emits a summary CSV/JSON for the dataviz step
and the pytest comparison assertion.

Reproducible: fixed seeds, stable workload fixture. CPU-only (dummy predictor).

SSD variants (the experiment matrix's two SSD models):
- SSD-GDS  : gc_lognormal_sigma=0.5 (short stalls), gc_op_factor=0.5 (rare GC),
             gds_enabled=True (single-seg direct load, lower load latency).
- SSD-noGDS: gc_lognormal_sigma=2.0 (fat tails), gc_op_factor=0.05 (frequent GC),
             gds_enabled=False (two-seg gateway load, higher load latency).

Both share: enable_gc=True, mu=ln(5) (median 5ms stall), offload_prompt_only=True,
hbm_ssd topology, small HBM (evicts prefixes), large SSD (retains all prefixes).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TRACE = REPO / "examples" / "fixtures" / "multi_tier_gc_probe_trace.csv"
PYTHON = sys.executable

# Shared base flags: identical for both SSD variants (fair comparison).
_BASE_FLAGS = [
    "--simulation_mode", "offline",
    "--sys_arch", "co-location",
    "--cc_backend_config_type", "analytical",
    "--cluster_config_num_replicas", "1",
    "--cluster_scheduler_config_type", "sticky_round_robin",
    "--replica_config_model_name", "Llama-3.2-1B-Instruct",
    "--replica_config_attn_tensor_parallel_size", "1",
    "--replica_config_num_pipeline_stages", "1",
    "--replica_scheduler_config_type", "vllm_v1",
    "--vllm_v1_scheduler_config_block_size", "16",
    "--vllm_v1_scheduler_config_num_blocks", "12",
    "--vllm_v1_scheduler_config_enable_prefix_caching",
    "--vllm_v1_scheduler_config_enable_chunked_prefill",
    "--vllm_v1_scheduler_config_max_tokens_in_batch", "128",
    "--request_generator_config_type", "trace_replay",
    "--trace_request_generator_config_trace_file", str(TRACE),
    "--trace_request_generator_config_max_tokens", "128",
    "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
    "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms", "1.0",
    "--no-metrics_config_store_plots",
    "--no-metrics_config_enable_chrome_trace",
    "--no-metrics_config_write_json_trace",
    "--metrics_config_store_request_metrics",
    # Multi-tier config shared by both SSD variants.
    "--multi_tier_storage_config_topology", "hbm_ssd",
    "--multi_tier_storage_config_blocks_per_chunk", "1",
    "--multi_tier_storage_config_dram_capacity_gb", "0.0",
    # SSD sized to retain all trace prefixes (~16-24 distinct 32KiB blocks) but
    # small enough in capacity_bytes that op_factor thresholds land in the same
    # order of magnitude as a single batch's store write (~200-260KB), so GC
    # actually fires. 0.0007 GiB ~= 750KB ~= 23 blocks.
    "--multi_tier_storage_config_ssd_capacity_gb", "0.0007",
    # Bandwidths chosen so the dominant term is GC stall (bandwidth latency is
    # sub-ms while a single GC stall spans ms-tens of ms).
    "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", "4.0",
    "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", "5.0",
    "--multi_tier_storage_config_host_link_bandwidth_gbps_override", "10.0",
    "--multi_tier_storage_config_ssd_direct_bandwidth_gbps", "20.0",
    "--multi_tier_storage_config_offload_prompt_only",
    "--multi_tier_storage_config_enable_gc",
    "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
    "--multi_tier_storage_config_gc_service_policy_type", "full_block",
]

# The two SSD models being compared. Each maps to the gc knobs + GDS.
SSD_VARIANTS = {
    "SSD-GDS": {
        "gc_op_factor": 0.5,        # moderate threshold (~350KB): fires every
                                    # ~2 batch stores -> periodic but not constant.
        "gc_lognormal_sigma": 0.5,  # short stalls (mitigation knob b: thin tail)
        "gds_enabled": True,        # direct single-seg load (lower load latency)
    },
    "SSD-noGDS": {
        "gc_op_factor": 0.05,       # low threshold (~35KB): frequent GC fires
                                    # -> high tail-inflation exposure.
        "gc_lognormal_sigma": 2.0,  # fat tails (long stalls)
        "gds_enabled": False,       # two-seg gateway load (higher load latency)
    },
}


def _variant_flags(variant: str, seed: int) -> list[str]:
    cfg = SSD_VARIANTS[variant]
    flags = [
        "--multi_tier_storage_config_gc_op_factor", str(cfg["gc_op_factor"]),
        "--multi_tier_storage_config_gc_lognormal_sigma", str(cfg["gc_lognormal_sigma"]),
        "--multi_tier_storage_config_gc_random_seed", str(seed),
    ]
    if cfg["gds_enabled"]:
        flags += ["--multi_tier_storage_config_gds_enabled"]
    else:
        flags += ["--no-multi_tier_storage_config_gds_enabled"]
    return flags


def run_one(variant: str, seed: int, out_dir: Path, run_id: str) -> Path:
    """Run one (variant, seed) config; return its request_metrics.csv path."""
    flags = list(_BASE_FLAGS) + _variant_flags(variant, seed) + [
        "--metrics_config_output_dir", str(out_dir),
        "--metrics_config_run_id", run_id,
    ]
    cmd = [PYTHON, "-m", "frontier.main", *flags]
    env = {**os.environ, "PYTHONPATH": str(REPO), "WANDB_DISABLED": "true",
           "VIDUR_DISABLE_WANDB": "1"}
    r = subprocess.run(cmd, cwd=str(REPO), env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"run {run_id} (variant={variant} seed={seed}) failed (rc={r.returncode}):\n"
            f"{r.stderr[-2000:]}"
        )
    csvs = list(out_dir.rglob("request_metrics.csv"))
    if not csvs:
        raise RuntimeError(f"no request_metrics.csv under {out_dir} for {run_id}")
    return csvs[0]


def _pooled_pct(values: Iterable[float], q: float) -> float:
    s = pd.Series(list(values))
    if len(s) == 0:
        return float("nan")
    return float(s.quantile(q))


def aggregate(df: pd.DataFrame) -> dict:
    """Per-config pooled statistics (P4.1 statistical protocol)."""
    return {
        "n_requests": int(len(df)),
        "ttft_mean": float(df["ttft"].mean()),
        "ttft_std": float(df["ttft"].std(ddof=0)),
        "ttft_p99": _pooled_pct(df["ttft"], 0.99),
        "ttft_p999": _pooled_pct(df["ttft"], 0.999),
        "tpot_mean": float(df["tpot"].mean()),
        "tpot_std": float(df["tpot"].std(ddof=0)),
        "tpot_p99": _pooled_pct(df["tpot"], 0.99),
        "tpot_p999": _pooled_pct(df["tpot"], 0.999),
        "kv_load_sum": float(df["ttft_kv_tier_load"].sum()) if "ttft_kv_tier_load" in df else 0.0,
        "kv_store_sum": float(df["tpot_kv_tier_store"].sum()) if "tpot_kv_tier_store" in df else 0.0,
    }


def run_matrix(seeds: list[int], out_root: Path) -> tuple[list[dict], pd.DataFrame]:
    """Run the full 2-variant x N-seed matrix; return summary rows + pooled long CSV."""
    out_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    pooled_rows: list[dict] = []
    for variant in ("SSD-GDS", "SSD-noGDS"):
        per_seed_dfs: list[pd.DataFrame] = []
        for seed in seeds:
            out_dir = out_root / variant / f"seed{seed}"
            csv_path = run_one(variant, seed, out_dir, f"{variant}_s{seed}")
            df = pd.read_csv(csv_path).copy()
            df["variant"] = variant
            df["seed"] = seed
            per_seed_dfs.append(df)
            pooled_rows.append(df)
            # Per-seed mean+std (P4.1: per-seed statistics).
            agg = aggregate(df)
            agg.update({"variant": variant, "seed": seed})
            summary_rows.append(agg)
        # Pooled (across seeds) statistics for this variant (P4.1 main protocol).
        pooled = pd.concat(per_seed_dfs, ignore_index=True)
        pooled_agg = aggregate(pooled)
        pooled_agg.update({"variant": variant, "seed": "pooled"})
        summary_rows.append(pooled_agg)
    return summary_rows, pd.concat(pooled_rows, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", type=str, default=str(REPO / "outputs" / "p4_ssd_compare"))
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_rows, pooled = run_matrix(args.seeds, out_root)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_root / "ssd_compare_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    pooled_csv = out_root / "ssd_compare_pooled_request_metrics.csv"
    pooled.to_csv(pooled_csv, index=False)

    summary_json = out_root / "ssd_compare_summary.json"
    summary_json.write_text(json.dumps(summary_rows, indent=2))

    print(f"Seeds: {args.seeds}")
    print(f"Variants: {list(SSD_VARIANTS)}")
    print(f"Pooled request metrics: {pooled_csv}")
    print(f"Summary: {summary_csv}")
    print()
    cols = ["variant", "seed", "n_requests", "ttft_p99", "ttft_p999",
            "tpot_p99", "tpot_p999", "kv_load_sum", "kv_store_sum"]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
