#!/usr/bin/env python3
"""Phase 4 degradation-curve sweep.

Sweeps the SSD-noGDS GC mitigation knobs (gc_op_factor = knob a, GC frequency;
gc_lognormal_sigma = knob b, stall tail-thickness) and GC-disabled baseline, and
records pooled (seed 1-3) p99/p999 TTFT/TPOT + KV-tier accrual. Produces a
CSV + JSON used by the dataviz step to plot degradation vs each knob, plus the
SSD-GDS reference point.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
TRACE = REPO / "examples" / "fixtures" / "multi_tier_gc_probe_trace.csv"
PYTHON = sys.executable

_BASE = [
    "--simulation_mode", "offline", "--sys_arch", "co-location",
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
    "--multi_tier_storage_config_topology", "hbm_ssd",
    "--multi_tier_storage_config_blocks_per_chunk", "1",
    "--multi_tier_storage_config_dram_capacity_gb", "0.0",
    "--multi_tier_storage_config_ssd_capacity_gb", "0.0007",
    "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", "4.0",
    "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", "5.0",
    "--multi_tier_storage_config_host_link_bandwidth_gbps_override", "10.0",
    "--multi_tier_storage_config_ssd_direct_bandwidth_gbps", "20.0",
    "--multi_tier_storage_config_offload_prompt_only",
    "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
    "--multi_tier_storage_config_gc_service_policy_type", "full_block",
    "--no-multi_tier_storage_config_gds_enabled",  # noGDS degradation-curve base
]


def _run(op_factor, sigma, seed, out_dir, run_id, *, enable_gc=True):
    flags = list(_BASE)
    if enable_gc:
        flags += [
            "--multi_tier_storage_config_enable_gc",
            "--multi_tier_storage_config_gc_op_factor", str(op_factor),
            "--multi_tier_storage_config_gc_lognormal_sigma", str(sigma),
            "--multi_tier_storage_config_gc_random_seed", str(seed),
        ]
    else:
        flags += ["--no-multi_tier_storage_config_enable_gc",
                  "--multi_tier_storage_config_gc_op_factor", str(op_factor),
                  "--multi_tier_storage_config_gc_lognormal_sigma", str(sigma),
                  "--multi_tier_storage_config_gc_random_seed", str(seed)]
    flags += ["--metrics_config_output_dir", str(out_dir), "--metrics_config_run_id", run_id]
    cmd = [PYTHON, "-m", "frontier.main", *flags]
    env = {**os.environ, "PYTHONPATH": str(REPO), "WANDB_DISABLED": "true",
           "VIDUR_DISABLE_WANDB": "1"}
    r = subprocess.run(cmd, cwd=str(REPO), env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"run {run_id} failed:\n{r.stderr[-1500:]}")
    csvs = list(out_dir.rglob("request_metrics.csv"))
    if not csvs:
        raise RuntimeError(f"no request_metrics.csv under {out_dir}")
    return pd.read_csv(csvs[0])


def main() -> None:
    out_root = REPO / "outputs" / "p4_degradation"
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [1, 2, 3]
    rows = []

    # Baseline: GC disabled (no tail from GC; only bandwidth transport).
    base_dfs = []
    for s in seeds:
        d = out_root / f"baseline_s{s}"
        df = _run(0.0, 0.0, s, d, f"baseline_s{s}", enable_gc=False)
        df = df.assign(variant="noGC-baseline", op_factor=0.0, sigma=0.0, seed=s)
        base_dfs.append(df)
    pooled = pd.concat(base_dfs, ignore_index=True)
    print("baseline pooled:", len(pooled), "tpot_p99=", pooled.tpot.quantile(.99))

    # knob a sweep: vary op_factor at fixed sigma=1.0 (noGDS-typical fat tail),
    # GDS off. Higher op_factor -> rarer GC -> less tail.
    op_factors = [0.02, 0.05, 0.1, 0.2, 0.5]
    for of in op_factors:
        dfs = []
        for s in seeds:
            d = out_root / f"of{of}_sigma1.0_s{s}"
            df = _run(of, 1.0, s, d, f"of{of}_s1_s{s}")
            df = df.assign(variant="noGDS", op_factor=of, sigma=1.0, seed=s)
            dfs.append(df)
        p = pd.concat(dfs, ignore_index=True)
        print(f"op_factor={of}: tpot_p99={p.tpot.quantile(.99):.3f} kv_store_sum={p.tpot_kv_tier_store.sum():.3f}")

    # knob b sweep: vary sigma at fixed op_factor=0.05 (frequent GC), GDS off.
    # Higher sigma -> fatter tail -> more tail degradation.
    sigmas = [0.3, 0.5, 1.0, 1.5, 2.0, 2.5]
    for sg in sigmas:
        dfs = []
        for s in seeds:
            d = out_root / f"of0.05_sigma{sg}_s{s}"
            df = _run(0.05, sg, s, d, f"of0.05_sg{sg}_s{s}")
            df = df.assign(variant="noGDS", op_factor=0.05, sigma=sg, seed=s)
            dfs.append(df)
        p = pd.concat(dfs, ignore_index=True)
        print(f"sigma={sg}: tpot_p99={p.tpot.quantile(.99):.3f} kv_store_sum={p.tpot_kv_tier_store.sum():.3f}")

    # SSD-GDS reference (one curve point: op_factor=0.5, sigma=0.5, GDS on).
    gds_dfs = []
    for s in seeds:
        d = out_root / f"gds_s{s}"
        flags = list(_BASE) + [
            "--multi_tier_storage_config_enable_gc",
            "--multi_tier_storage_config_gc_op_factor", "0.5",
            "--multi_tier_storage_config_gc_lognormal_sigma", "0.5",
            "--multi_tier_storage_config_gc_random_seed", str(s),
            "--multi_tier_storage_config_gds_enabled",
            "--metrics_config_output_dir", str(d),
            "--metrics_config_run_id", f"gds_s{s}",
        ]
        # drop the --no-gds flag we baked in for the noGDS curve, append gds on
        flags = [f for f in flags if f != "--no-multi_tier_storage_config_gds_enabled"]
        env = {**os.environ, "PYTHONPATH": str(REPO), "WANDB_DISABLED": "true",
               "VIDUR_DISABLE_WANDB": "1"}
        cmd = [PYTHON, "-m", "frontier.main", *flags]
        r = subprocess.run(cmd, cwd=str(REPO), env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"gds run s{s} failed:\n{r.stderr[-1500:]}")
        csvs = list(d.rglob("request_metrics.csv"))
        df = pd.read_csv(csvs[0]).assign(variant="SSD-GDS", op_factor=0.5, sigma=0.5, seed=s)
        gds_dfs.append(df)
    pg = pd.concat(gds_dfs, ignore_index=True)
    print(f"GDS ref: tpot_p99={pg.tpot.quantile(.99):.3f} kv_store_sum={pg.tpot_kv_tier_store.sum():.3f}")

    # Persist per-run pooled CSVs for the dataviz step.
    all_dfs = base_dfs
    # Re-read the sweep outputs into a single long table grouped by (op_factor, sigma, variant).
    long_rows = []
    # baseline
    pbase = pd.concat(base_dfs, ignore_index=True)
    long_rows.append({"variant": "noGC-baseline", "op_factor": 0.0, "sigma": 0.0,
                      "tpot_p99": pbase.tpot.quantile(.99), "tpot_p999": pbase.tpot.quantile(.999),
                      "ttft_p99": pbase.ttft.quantile(.99), "kv_store_sum": pbase.tpot_kv_tier_store.sum(),
                      "kv_load_sum": pbase.ttft_kv_tier_load.sum(), "n": len(pbase)})
    for of in op_factors:
        dfs = []
        for s in seeds:
            d = out_root / f"of{of}_sigma1.0_s{s}"
            csv = list(d.rglob("request_metrics.csv"))[0]
            dfs.append(pd.read_csv(csv))
        p = pd.concat(dfs, ignore_index=True)
        long_rows.append({"variant": "noGDS", "op_factor": of, "sigma": 1.0,
                          "tpot_p99": p.tpot.quantile(.99), "tpot_p999": p.tpot.quantile(.999),
                          "ttft_p99": p.ttft.quantile(.99), "kv_store_sum": p.tpot_kv_tier_store.sum(),
                          "kv_load_sum": p.ttft_kv_tier_load.sum(), "n": len(p)})
    for sg in sigmas:
        dfs = []
        for s in seeds:
            d = out_root / f"of0.05_sigma{sg}_s{s}"
            csv = list(d.rglob("request_metrics.csv"))[0]
            dfs.append(pd.read_csv(csv))
        p = pd.concat(dfs, ignore_index=True)
        long_rows.append({"variant": "noGDS", "op_factor": 0.05, "sigma": sg,
                          "tpot_p99": p.tpot.quantile(.99), "tpot_p999": p.tpot.quantile(.999),
                          "ttft_p99": p.ttft.quantile(.99), "kv_store_sum": p.tpot_kv_tier_store.sum(),
                          "kv_load_sum": p.ttft_kv_tier_load.sum(), "n": len(p)})
    long_rows.append({"variant": "SSD-GDS", "op_factor": 0.5, "sigma": 0.5,
                      "tpot_p99": pg.tpot.quantile(.99), "tpot_p999": pg.tpot.quantile(.999),
                      "ttft_p99": pg.ttft.quantile(.99), "kv_store_sum": pg.tpot_kv_tier_store.sum(),
                      "kv_load_sum": pg.ttft_kv_tier_load.sum(), "n": len(pg)})

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(out_root / "degradation_curve.csv", index=False)
    (out_root / "degradation_curve.json").write_text(json.dumps(long_rows, indent=2))
    print("\nSaved degradation curve:", out_root / "degradation_curve.csv")
    print(long_df.to_string(index=False))


if __name__ == "__main__":
    main()
