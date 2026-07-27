"""Comprehensive GC impact comparison across mitigation scenarios."""
import os, subprocess, sys, math
from pathlib import Path
import pandas as pd

REPO = Path("E:/code/llm_simulator/Frontier")
TRACE = REPO / "examples" / "fixtures" / "multi_tier_gc_probe_trace.csv"
OUT = REPO / "outputs" / "gc_impact_comparison"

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
    "--vllm_v1_scheduler_config_num_blocks", "8",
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
]


def run(name: str, flags: list[str]):
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "frontier.main", *_BASE,
        "--metrics_config_output_dir", str(out_dir),
        "--metrics_config_run_id", name, *flags,
    ]
    env = {
        **os.environ, "PYTHONPATH": str(REPO),
        "WANDB_DISABLED": "true", "VIDUR_DISABLE_WANDB": "1",
    }
    r = subprocess.run(
        cmd, cwd=str(REPO), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=180,
    )
    if r.returncode != 0:
        last_line = r.stderr.strip().split("\n")[-1] if r.stderr else "unknown"
        print(f"  FAILED: {last_line}")
        return None
    csvs = list(out_dir.rglob("request_metrics.csv"))
    if not csvs:
        print("  FAILED: no CSV")
        return None
    return pd.read_csv(csvs[0])


# Scenario definitions
SCENARIOS = {
    "noGC_baseline": [
        "--no-multi_tier_storage_config_enable_gc",
    ],
    "GC_raw_noGDS": [
        "--multi_tier_storage_config_enable_gc",
        "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
        "--multi_tier_storage_config_gc_lognormal_sigma", "2.0",
        "--multi_tier_storage_config_gc_op_factor", "0.05",
        "--multi_tier_storage_config_gc_service_policy_type", "full_block",
        "--no-multi_tier_storage_config_gds_enabled",
        "--multi_tier_storage_config_gc_random_seed", "42",
    ],
    "GC_GDS_mitigated": [
        "--multi_tier_storage_config_enable_gc",
        "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
        "--multi_tier_storage_config_gc_lognormal_sigma", "0.5",
        "--multi_tier_storage_config_gc_op_factor", "0.5",
        "--multi_tier_storage_config_gc_service_policy_type", "full_block",
        "--multi_tier_storage_config_gds_enabled",
        "--multi_tier_storage_config_gc_random_seed", "42",
    ],
    "GC_all_phase5": [
        "--multi_tier_storage_config_enable_gc",
        "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
        "--multi_tier_storage_config_gc_lognormal_sigma", "2.0",
        "--multi_tier_storage_config_gc_op_factor", "0.05",
        "--multi_tier_storage_config_gc_service_policy_type", "degraded_bandwidth",
        "--multi_tier_storage_config_gc_degraded_bandwidth_ratio", "0.5",
        "--multi_tier_storage_config_gds_enabled",
        "--multi_tier_storage_config_gc_random_seed", "42",
        "--multi_tier_storage_config_enable_store_deferred",
        "--multi_tier_storage_config_enable_prefetch",
        "--multi_tier_storage_config_enable_async_load",
        "--multi_tier_storage_config_disk_io_parallelism", "4",
    ],
    "GC_all_phase5_LW": [
        "--multi_tier_storage_config_enable_gc",
        "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
        "--multi_tier_storage_config_gc_lognormal_sigma", "2.0",
        "--multi_tier_storage_config_gc_op_factor", "0.05",
        "--multi_tier_storage_config_gc_service_policy_type", "degraded_bandwidth",
        "--multi_tier_storage_config_gc_degraded_bandwidth_ratio", "0.5",
        "--multi_tier_storage_config_gds_enabled",
        "--multi_tier_storage_config_gc_random_seed", "42",
        "--multi_tier_storage_config_enable_store_deferred",
        "--multi_tier_storage_config_enable_prefetch",
        "--multi_tier_storage_config_enable_async_load",
        "--multi_tier_storage_config_disk_io_parallelism", "4",
        "--multi_tier_storage_config_enable_layerwise_load",
        "--multi_tier_storage_config_layerwise_per_layer_compute_ms", "5.0",
    ],
}

SCENARIO_LABEL = {
    "noGC_baseline":    "1.noGC baseline",
    "GC_raw_noGDS":     "2.GC raw (fat tail, no GDS)",
    "GC_GDS_mitigated": "3.GC+GDS mitigated (thin tail)",
    "GC_all_phase5":    "4.GC+Phase5 all mitigations",
    "GC_all_phase5_LW": "5.GC+Phase5+Layerwise",
}

# Run
print("=" * 80)
print("GC IMPACT COMPARISON - Running 5 scenarios...")
print("=" * 80)
results = {}
for name, flags in SCENARIOS.items():
    label = SCENARIO_LABEL[name]
    print(f"[{label}]", end=" ", flush=True)
    df = run(name, flags)
    if df is not None:
        results[name] = df
        print(f"OK ({len(df)} reqs)")
    else:
        print("SKIPPED")

# Comparison tables
COLS = ["ttft", "tpot", "ttft_kv_tier_load", "tpot_kv_tier_store"]
METRIC_LABEL = {
    "ttft": "TTFT (ms)",
    "tpot": "TPOT (ms)",
    "ttft_kv_tier_load": "KV Load time (ms) - SSD->GPU",
    "tpot_kv_tier_store": "KV Store time (ms) - GPU->SSD",
}
AGG = ["p50", "p99", "mean", "sum"]

def _agg(series, name):
    if name == "p50":
        return series.quantile(0.5)
    if name == "p99":
        return series.quantile(0.99)
    return getattr(series, name)()

print("\n" + "=" * 80)
print("GC IMPACT ON END-TO-END INFERENCE PERFORMANCE")
print("(Llama-3.2-1B, dummy predictor, 8-block HBM, 12-request trace)")
print("=" * 80)

for col in COLS:
    print(f"\n-- {METRIC_LABEL[col]} --")
    header = f"{'Scenario':<35}"
    for a in AGG:
        header += f" {a:>12}"
    print(header)
    print("-" * (35 + 13 * len(AGG)))

    baseline_val = {}
    for name in SCENARIOS:
        if name not in results:
            continue
        df = results[name]
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        label = SCENARIO_LABEL.get(name, name)
        row = f"{label:<35}"
        for a in AGG:
            v = _agg(vals, a)
            row += f" {v:>12.4f}"
            if name == "noGC_baseline":
                baseline_val[a] = v
        print(row)

    # Delta vs baseline
    for name in SCENARIOS:
        if name == "noGC_baseline" or name not in results:
            continue
        df = results[name]
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        label = SCENARIO_LABEL.get(name, name)
        delta_row = f"  vs baseline"
        for a in AGG:
            v = _agg(vals, a)
            b = baseline_val.get(a, 1.0)
            if b > 0.001:
                delta = (v - b) / b * 100
                delta_row += f" {delta:>+11.1f}%"
            else:
                delta_row += f" {'--':>12}"
        print(f"{label:<35}{delta_row[35:]}")


# E2E summary
print(f"\n{'=' * 80}")
print("E2E LATENCY = TTFT + TPOT (ms)")
print(f"{'=' * 80}")
print(f"{'Scenario':<35} {'p50':>10} {'p99':>10} {'p999':>10}")
print("-" * 65)
for name in SCENARIOS:
    if name not in results:
        continue
    df = results[name]
    e2e = df["ttft"].dropna() + df["tpot"].dropna()
    label = SCENARIO_LABEL.get(name, name)
    print(f"{label:<35} {e2e.quantile(0.5):>10.1f} {e2e.quantile(0.99):>10.1f} {e2e.quantile(0.999):>10.1f}")

# KV-tier breakdown
print(f"\n{'=' * 80}")
print("KV-TIER TIME BREAKDOWN (cumulative across all requests)")
print(f"{'=' * 80}")
print(f"{'Scenario':<35} {'load_sum':>12} {'store_sum':>12} {'total':>12} {'below-hit#':>10} {'GC_stall#':>10}")
print("-" * 91)
for name in SCENARIOS:
    if name not in results:
        continue
    df = results[name]
    load_s = df["ttft_kv_tier_load"].sum()
    store_s = df["tpot_kv_tier_store"].sum()
    total = load_s + store_s
    load_n = int((df["ttft_kv_tier_load"] > 0).sum())
    store_n = int((df["tpot_kv_tier_store"] > 0).sum())
    label = SCENARIO_LABEL.get(name, name)
    print(f"{label:<35} {load_s:>12.4f} {store_s:>12.4f} {total:>12.4f} {load_n:>10} {store_n:>10}")

# Store tail detail
print(f"\n{'=' * 80}")
print("STORE-SIDE GC TAIL: tpot_kv_tier_store distribution")
print(f"{'=' * 80}")
print(f"{'Scenario':<35} {'p50':>10} {'p90':>10} {'p99':>10} {'max':>10}")
print("-" * 75)
for name in SCENARIOS:
    if name not in results:
        continue
    df = results[name]
    vals = df["tpot_kv_tier_store"].dropna()
    label = SCENARIO_LABEL.get(name, name)
    print(f"{label:<35} {vals.quantile(0.5):>10.4f} {vals.quantile(0.9):>10.4f} {vals.quantile(0.99):>10.4f} {vals.max():>10.4f}")

print(f"\nDone. CSVs: {OUT}")
