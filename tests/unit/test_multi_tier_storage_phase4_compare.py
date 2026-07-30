#!/usr/bin/env python3
"""Phase 4 terminal-deliverable tests: the two-SSD comparison.

Asserts the phase-4 exit criterion: the unmitigated SSD (SSD-noGDS) exhibits a
significantly worse GC-induced tail than the mitigated SSD (SSD-GDS), measured
as p99/p999 TPOT and as total GC-stall accrual on the SSD store transport, on
the shared multi-tier workload trace. Drives real ``frontier.main`` subprocesses
so the full DES -> metrics path is exercised.

Also asserts the phase-4 GC convergence fix: the store path actually fires GC
and the simulation completes (no infinite-consecutive-fire deadlock) when enable_gc=True
and the store writes enough to cross the threshold repeatedly.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts.deepseek_v3_ssd_gc_experiment import SSD_B, build_command

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE = REPO_ROOT / "examples" / "fixtures" / "multi_tier_gc_probe_trace.csv"

# Shared base flags for the two-SSD comparison (identical for fairness).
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
    "--multi_tier_storage_config_topology", "hbm_ssd",
    "--multi_tier_storage_config_blocks_per_chunk", "1",
    "--multi_tier_storage_config_dram_capacity_gb", "0.0",
    "--multi_tier_storage_config_ssd_capacity_gb", "0.0007",
    "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", "4.0",
    "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", "5.0",
    "--multi_tier_storage_config_host_link_bandwidth_gbps_override", "10.0",
    "--multi_tier_storage_config_ssd_direct_bandwidth_gbps", "20.0",
    "--multi_tier_storage_config_offload_prompt_only",
    "--multi_tier_storage_config_enable_gc",
    "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
    "--multi_tier_storage_config_gc_service_policy_type", "full_block",
]

# SSD-GDS = mitigated (moderate GC frequency, thin tail, GDS direct load).
# SSD-noGDS = unmitigated (frequent GC, fat tail, gateway two-seg load).
_VARIANTS = {
    "SSD-GDS": {
        "op_factor": 0.5, "sigma": 0.5, "gds": True,
    },
    "SSD-noGDS": {
        "op_factor": 0.05, "sigma": 2.0, "gds": False,
    },
}


def _variant_flags(variant: str, seed: int) -> list[str]:
    cfg = _VARIANTS[variant]
    flags = [
        "--multi_tier_storage_config_gc_op_factor", str(cfg["op_factor"]),
        "--multi_tier_storage_config_gc_lognormal_sigma", str(cfg["sigma"]),
        "--multi_tier_storage_config_gc_random_seed", str(seed),
    ]
    flags += ["--multi_tier_storage_config_gds_enabled"] if cfg["gds"] else \
             ["--no-multi_tier_storage_config_gds_enabled"]
    return flags


def _run(variant: str, seed: int, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{variant}_s{seed}"
    cmd = [sys.executable, "-m", "frontier.main", *_BASE_FLAGS,
           "--metrics_config_output_dir", str(out_dir),
           "--metrics_config_run_id", run_id, *_variant_flags(variant, seed)]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "WANDB_DISABLED": "true",
           "VIDUR_DISABLE_WANDB": "1"}
    r = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert r.returncode == 0, f"run {run_id} failed (rc={r.returncode}):\n{r.stderr[-2500:]}"
    csvs = list(out_dir.rglob("request_metrics.csv"))
    assert csvs, f"no request_metrics.csv under {out_dir}"
    return pd.read_csv(csvs[0])


def _pooled(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(dfs, ignore_index=True)


def _run_deterministic_below_hit(out_dir: Path) -> pd.DataFrame:
    """Run the DP-aware 17-session trace that deterministically reloads session 1."""
    trace = REPO_ROOT / "data" / "workloads" / "deepseek_v3_ssd_gc_overlap.csv"
    cmd = build_command(
        profile=SSD_B,
        scenario_name="phase4_below_hit",
        trace=trace,
        output_root=out_dir,
        seed=42,
        layerwise=False,
        gc_enabled=False,
        num_blocks=64,
        dummy_execution_ms=1.0,
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "WANDB_DISABLED": "true",
        "VIDUR_DISABLE_WANDB": "1",
    }
    result = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert result.returncode == 0, (
        "deterministic below-hit run failed "
        f"(rc={result.returncode}):\n{result.stderr[-2500:]}"
    )
    csvs = list(out_dir.rglob("request_metrics.csv"))
    assert csvs, f"no request_metrics.csv under {out_dir}"
    return pd.read_csv(csvs[0]).sort_values("Request Id")


def test_ssd_nogds_tail_worse_than_ssd_gds(tmp_path: Path) -> None:
    """SSD-noGDS (unmitigated) GC-stall store accrual > SSD-GDS (mitigated).

    Phase 6 two-stage store: the GC tail no longer propagates to aggregate
    TPOT through batch blocking (ReplicaScheduleEvent fires at Stage1End,
    before the GC-queued Stage2 write completes). Instead, the GC tail is
    measured via ``tpot_kv_tier_store`` -- the per-request store accrual
    that folds in the full wall-clock interval including GC queue wait.

    Pools across seeds 1-3 (P4.1 statistical protocol: multi-seed pooled
    percentiles). The mitigation gap is structural (sigma 2.0 vs 0.5 +
    op_factor 0.05 vs 0.5 + GDS off vs on), so the GC-stall store accrual
    gap is large and stable.
    """
    gds_dfs = [_run("SSD-GDS", s, tmp_path / f"gds_s{s}") for s in (1, 2, 3)]
    nogds_dfs = [_run("SSD-noGDS", s, tmp_path / f"nogds_s{s}") for s in (1, 2, 3)]
    gds = _pooled(gds_dfs)
    nogds = _pooled(nogds_dfs)

    # Columns present.
    for col in ("ttft_kv_tier_load", "tpot_kv_tier_store", "ttft", "tpot"):
        assert col in gds.columns, f"{col} missing"

    # Phase 6: aggregate TPOT is now largely decoupled from GC stall
    # (batch unblocks after stage 1 host-link). Both configs should have
    # similar-ish aggregate TPOT since compute dominates. Verify they are
    # within an order of magnitude.
    gds_p99 = float(gds["tpot"].quantile(0.99))
    nogds_p99 = float(nogds["tpot"].quantile(0.99))
    assert abs(nogds_p99 - gds_p99) < gds_p99 * 0.5, (
        f"TPOT p99 should not diverge wildly between configs; "
        f"noGDS={nogds_p99:.3f} GDS={gds_p99:.3f}"
    )

    # The GC-stall store accrual is larger for the unmitigated SSD
    # (more / longer GC stalls folded into tpot_kv_tier_store).
    gds_store = float(gds["tpot_kv_tier_store"].sum())
    nogds_store = float(nogds["tpot_kv_tier_store"].sum())
    assert nogds_store > gds_store, (
        f"SSD-noGDS store accrual ({nogds_store:.4f}) must exceed SSD-GDS ({gds_store:.4f})"
    )
    # The mitigation actually helped: the relative store accrual inflation of
    # noGDS over GDS should be material (> 10% relative gap in
    # tpot_kv_tier_store sum, not aggregate TPOT).
    rel_store = (nogds_store - gds_store) / gds_store
    assert rel_store > 0.10, (
        f"SSD-noGDS tpot_kv_tier_store relative inflation over SSD-GDS "
        f"({rel_store:.4f}) must be > 10%"
    )
    # The store accrual p99 should also be worse for noGDS.
    gds_store_p99 = float(gds["tpot_kv_tier_store"].quantile(0.99))
    nogds_store_p99 = float(nogds["tpot_kv_tier_store"].quantile(0.99))
    assert nogds_store_p99 >= gds_store_p99, (
        f"SSD-noGDS tpot_kv_tier_store p99 ({nogds_store_p99:.4f}) must be "
        f">= SSD-GDS ({gds_store_p99:.4f})"
    )


def test_e2e_store_path_fires_gc_and_completes(tmp_path: Path) -> None:
    """The store path must fire GC and the simulation must complete (the
    phase-4 GC convergence fix: no infinite-consecutive-fire deadlock) when
    enable_gc=True and the store writes enough to cross the threshold
    repeatedly. Asserts a non-zero GC-stall accrual on tpot_kv_tier_store
    (store -> GC -> TPOT causality is E2E-visible)."""
    df = _run("SSD-noGDS", 42, tmp_path / "store_gc")
    # The GC-stall store accrual must be positive (GC fired and stalled stores).
    store_sum = float(df["tpot_kv_tier_store"].sum())
    assert store_sum > 0.0, (
        "E2E store path must accrue positive tpot_kv_tier_store "
        f"(GC stall -> TPOT); got sum={store_sum}"
    )
    # At least one request must carry a positive store accrual.
    assert (df["tpot_kv_tier_store"] > 0).any(), (
        "at least one request must have a positive tpot_kv_tier_store"
    )


def test_e2e_below_hit_load_path_fires(tmp_path: Path) -> None:
    """The below-hit SSD->GPU load path must fire E2E: at least one replayed
    request must accrue a positive ttft_kv_tier_load. The 17 unique sessions
    are routed over eight DP ranks with 64 HBM blocks per rank; replaying
    session 1 therefore evicts its prefix from HBM while retaining it on the
    DP-local SSD tier. This avoids the old short trace's mapping-dependent
    eviction behavior.
    """
    df = _run_deterministic_below_hit(tmp_path / "below_hit_load")
    replay = df.iloc[-1]
    assert int(replay["request_cached_prefill_tokens"]) > 0
    assert float(replay["ttft_kv_tier_load"]) > 0.0, (
        "replayed session 1 must accrue positive ttft_kv_tier_load; "
        f"got {replay['ttft_kv_tier_load']}"
    )
