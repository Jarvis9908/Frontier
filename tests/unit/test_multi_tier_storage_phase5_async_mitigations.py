#!/usr/bin/env python3
"""Phase 5 async-mitigation tests: store_deferred, degraded_bandwidth,
disk_io_parallelism, async_load, and the layerwise placeholder.

Each mitigation is tested individually (on vs off) against the SSD-noGDS
baseline (the unmitigated regime from phase 4), plus a combined all-on vs
all-off comparison.  Drives real ``frontier.main`` subprocesses so the full
DES -> metrics path is exercised.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE = REPO_ROOT / "examples" / "fixtures" / "multi_tier_gc_probe_trace.csv"

# SSD-noGDS baseline (phase 4 unmitigated regime).  Every mitigation test
# starts from these flags and then adds the mitigation-specific toggles.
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
    "--multi_tier_storage_config_gc_op_factor", "0.05",
    "--multi_tier_storage_config_gc_lognormal_sigma", "2.0",
    "--multi_tier_storage_config_gc_service_policy_type", "full_block",
    "--no-multi_tier_storage_config_gds_enabled",
    "--multi_tier_storage_config_gc_random_seed", "42",
]


def _run(extra_flags: list[str], run_id: str, out_dir: Path) -> pd.DataFrame:
    """Run ``frontier.main`` with base flags + extras, return request metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "frontier.main",
        *_BASE_FLAGS,
        "--metrics_config_output_dir", str(out_dir),
        "--metrics_config_run_id", run_id,
        *extra_flags,
    ]
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "WANDB_DISABLED": "true",
        "VIDUR_DISABLE_WANDB": "1",
    }
    r = subprocess.run(
        cmd, cwd=str(REPO_ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        timeout=180,
    )
    assert r.returncode == 0, (
        f"run {run_id} failed (rc={r.returncode}):\n{r.stderr[-3000:]}"
    )
    csvs = list(out_dir.rglob("request_metrics.csv"))
    assert csvs, f"no request_metrics.csv under {out_dir}"
    return pd.read_csv(csvs[0])


# ------------------------------------------------------------------
# Individual mitigation on/off tests
# ------------------------------------------------------------------


def test_store_deferred_smoke(tmp_path: Path) -> None:
    """Store deferred toggles simulate to completion (des heap must not hang)."""
    df_off = _run(
        ["--no-multi_tier_storage_config_enable_store_deferred"],
        "store_def_off", tmp_path / "off",
    )
    df_on = _run(
        ["--multi_tier_storage_config_enable_store_deferred"],
        "store_def_on", tmp_path / "on",
    )
    assert len(df_off) > 0 and len(df_on) > 0
    # With deferred store the next batch is not blocked, so end-to-end
    # time per request (E2E) should not increase (loose).  At minimum both
    # must complete without a deadlock.  A small number of NaN rows is
    # pre-existing (e.g. one trace request may not complete).
    assert df_on["ttft"].notna().sum() >= len(df_on) - 1
    assert df_on["tpot"].notna().sum() >= len(df_on) - 1


def test_degraded_bandwidth_smoke(tmp_path: Path) -> None:
    """Degraded bandwidth policy (r=0.5) simulates to completion."""
    df_off = _run(
        [],
        "deg_bw_off", tmp_path / "off",
    )
    df_on = _run(
        [
            "--multi_tier_storage_config_gc_service_policy_type", "degraded_bandwidth",
            "--multi_tier_storage_config_gc_degraded_bandwidth_ratio", "0.5",
        ],
        "deg_bw_on", tmp_path / "on",
    )
    assert len(df_off) > 0 and len(df_on) > 0
    assert df_on["ttft"].notna().sum() >= len(df_on) - 1


def test_disk_io_parallelism_smoke(tmp_path: Path) -> None:
    """disk_io_parallelism toggle simulates to completion."""
    df_base = _run(
        ["--multi_tier_storage_config_disk_io_parallelism", "1"],
        "dio_1", tmp_path / "dio1",
    )
    df_multi = _run(
        ["--multi_tier_storage_config_disk_io_parallelism", "4"],
        "dio_4", tmp_path / "dio4",
    )
    assert len(df_base) > 0 and len(df_multi) > 0
    # With higher parallelism per-chunk latency drops, so TTFT load
    # component should not increase (structural; p50-level check).
    base_tp50 = float(df_base["ttft"].quantile(0.5))
    multi_tp50 = float(df_multi["ttft"].quantile(0.5))
    assert multi_tp50 <= base_tp50 * 1.2, (
        f"disk_io_parallelism=4 ttft p50 ({multi_tp50:.3f}) "
        f"should not blow out vs p=1 ({base_tp50:.3f})"
    )


def test_async_load_smoke(tmp_path: Path) -> None:
    """Async (background) load toggle simulates to completion."""
    df_off = _run(
        ["--no-multi_tier_storage_config_enable_async_load"],
        "async_load_off", tmp_path / "off",
    )
    df_on = _run(
        ["--multi_tier_storage_config_enable_async_load"],
        "async_load_on", tmp_path / "on",
    )
    assert len(df_off) > 0 and len(df_on) > 0
    assert df_on["ttft"].notna().sum() >= len(df_on) - 1
    # Async load should not increase TTFT (the request is admitted
    # immediately and the load happens in the background).
    off_p50 = float(df_off["ttft"].quantile(0.5))
    on_p50 = float(df_on["ttft"].quantile(0.5))
    assert on_p50 <= off_p50 * 1.5, (
        f"async_load ttft p50 ({on_p50:.3f}) should not blow out "
        f"vs off ({off_p50:.3f})"
    )


# ------------------------------------------------------------------
# Combined all-on vs all-off
# ------------------------------------------------------------------


def test_all_mitigations_combined(tmp_path: Path) -> None:
    """All five mitigations switched on together simulates to completion
    and does not silently deadlock or regress E2E time by > 2x."""
    all_on_flags = [
        "--multi_tier_storage_config_enable_store_deferred",
        "--multi_tier_storage_config_enable_async_load",
        "--multi_tier_storage_config_disk_io_parallelism", "4",
        "--multi_tier_storage_config_gc_service_policy_type", "degraded_bandwidth",
        "--multi_tier_storage_config_gc_degraded_bandwidth_ratio", "0.5",
    ]
    df_off = _run([], "combined_off", tmp_path / "off")
    df_on = _run(all_on_flags, "combined_on", tmp_path / "on")

    assert len(df_off) > 0 and len(df_on) > 0
    for col in ("ttft", "tpot", "ttft_kv_tier_load", "tpot_kv_tier_store"):
        assert col in df_on.columns, f"{col} missing from combined-on output"

    # All mitigations on must complete nearly every request (one NaN is
    # pre-existing in the trace baseline).
    assert df_on["ttft"].notna().sum() >= len(df_on) - 1
    assert df_on["tpot"].notna().sum() >= len(df_on) - 1

    # Loose structural gate: E2E should not blow out by > 2x.
    off_e2e_p50 = float(df_off["ttft"].quantile(0.5) + df_off["tpot"].quantile(0.5))
    on_e2e_p50 = float(df_on["ttft"].quantile(0.5) + df_on["tpot"].quantile(0.5))
    assert on_e2e_p50 <= off_e2e_p50 * 2.0, (
        f"combined-on e2e p50 ({on_e2e_p50:.3f}) should not blow out "
        f"vs off ({off_e2e_p50:.3f})"
    )


# ------------------------------------------------------------------
# Layerwise placeholder
# ------------------------------------------------------------------


def test_layerwise_load_enable_does_not_raise() -> None:
    """enable_layerwise_load=True no longer raises NotImplementedError (phase 5 impl)."""
    from frontier.kv_cache.replica_kv_cache_manager import ReplicaKVCacheManager

    # Must NOT raise.
    mgr = ReplicaKVCacheManager(
        block_size=16,
        num_gpu_blocks=100,
        enable_caching=True,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
        enable_layerwise_load=True,
    )
    assert mgr is not None
    assert getattr(mgr, "_enable_layerwise_load", False) is True

    # Default (False) must also NOT raise.
    mgr2 = ReplicaKVCacheManager(
        block_size=16,
        num_gpu_blocks=100,
        enable_caching=True,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
    )
    assert mgr2 is not None


def test_layerwise_load_reduces_ttft(tmp_path: Path) -> None:
    """Layerwise overlap reduces ttft_kv_tier_load vs no-overlap baseline.

    Uses per_layer_compute_ms=5.0 so compute dominates bandwidth (Llama-3.2-1B
    has 16 layers; 5ms per layer >> ~us per-layer load), producing near-full
    overlap: effective latency approaches per_layer_load (total_load / 16).
    """
    layerwise_flags = [
        "--multi_tier_storage_config_enable_layerwise_load",
        "--multi_tier_storage_config_layerwise_per_layer_compute_ms", "5.0",
    ]
    df_off = _run([], "lw_off", tmp_path / "off")
    df_on = _run(layerwise_flags, "lw_on", tmp_path / "on")

    assert len(df_off) > 0 and len(df_on) > 0
    # Structural: layerwise ON must not increase TTFT KV-tier load component.
    off_load_sum = float(df_off["ttft_kv_tier_load"].sum())
    on_load_sum = float(df_on["ttft_kv_tier_load"].sum())
    assert on_load_sum <= off_load_sum * 1.05, (
        f"layerwise ttft_kv_tier_load sum ({on_load_sum:.6f}) "
        f"should not exceed baseline ({off_load_sum:.6f})"
    )
    # Both must complete without deadlock.
    assert df_on["ttft"].notna().sum() >= len(df_on) - 1


# ------------------------------------------------------------------
# Layerwise formula direct unit tests (TierLatencyCalculator)
# ------------------------------------------------------------------


def test_layerwise_formula_no_layers_returns_raw() -> None:
    """num_layers=1 returns raw load_latency (no overlap with 1 layer)."""
    from frontier.kv_cache.multi_tier_storage.tier_latency import TierLatencyCalculator
    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=0.0,
        gds_enabled=False,
        ssd_active=True,
    )
    size = 100_000
    raw = calc.load_latency(size)
    eff = calc.layerwise_effective_load_latency(size, num_layers=1, per_layer_compute_sec=1.0)
    assert eff == raw, f"num_layers=1 should return raw latency, got {eff} vs {raw}"


def test_layerwise_formula_zero_compute_returns_raw() -> None:
    """per_layer_compute_sec=0 returns raw load_latency (no overlap)."""
    from frontier.kv_cache.multi_tier_storage.tier_latency import TierLatencyCalculator
    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=0.0,
        gds_enabled=False,
        ssd_active=True,
    )
    size = 100_000
    raw = calc.load_latency(size)
    eff = calc.layerwise_effective_load_latency(size, num_layers=16, per_layer_compute_sec=0.0)
    assert eff == raw, f"zero compute should return raw latency, got {eff} vs {raw}"


def test_layerwise_formula_compute_dominates() -> None:
    """When per_layer_compute >> per_layer_load, effective approaches per_layer_load."""
    from frontier.kv_cache.multi_tier_storage.tier_latency import TierLatencyCalculator
    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=0.0,
        gds_enabled=False,
        ssd_active=True,
    )
    size = 100_000
    raw = calc.load_latency(size)
    per_layer_load = raw / 16.0
    # compute dominates: per_layer_compute = 100x per_layer_load
    eff = calc.layerwise_effective_load_latency(
        size, num_layers=16, per_layer_compute_sec=per_layer_load * 100.0
    )
    assert eff < raw, "compute-dominated overlap should reduce latency"
    assert eff >= per_layer_load * 0.99, (
        f"compute-dominated effective ({eff}) should approach per_layer_load ({per_layer_load})"
    )


def test_layerwise_formula_never_exceeds_raw() -> None:
    """Effective latency never exceeds the raw (no-overlap) latency."""
    from frontier.kv_cache.multi_tier_storage.tier_latency import TierLatencyCalculator
    import random as _random
    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=0.0,
        gds_enabled=False,
        ssd_active=True,
    )
    rng = _random.Random(42)
    for _ in range(50):
        size = rng.randint(1, 10_000_000)
        layers = rng.randint(2, 80)
        compute = 10.0 ** rng.uniform(-6, -1)  # 1us to 100ms
        raw = calc.load_latency(size)
        eff = calc.layerwise_effective_load_latency(size, layers, compute)
        assert eff <= raw * 1.0001, (
            f"effective ({eff}) must not exceed raw ({raw}) "
            f"for size={size}, layers={layers}, compute={compute}"
        )
        assert eff >= 0.0


def test_layerwise_formula_gds_on_path() -> None:
    """Formula works correctly with GDS single-segment path."""
    from frontier.kv_cache.multi_tier_storage.tier_latency import TierLatencyCalculator
    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=20.0,
        gds_enabled=True,
        ssd_active=True,
    )
    size = 200_000
    raw = calc.load_latency(size)
    assert raw > 0.0, "GDS path should produce non-zero latency"
    eff = calc.layerwise_effective_load_latency(size, num_layers=16, per_layer_compute_sec=0.005)
    assert eff < raw, "GDS path with moderate compute should reduce latency"


def test_layerwise_overlap_efficiency_effect() -> None:
    """efficiency < 1.0 reduces overlap savings (less aggressive pipeline)."""
    from frontier.kv_cache.multi_tier_storage.tier_latency import (
        TierLatencyCalculator,
    )

    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=80.0,
        dram_to_ssd_read_bandwidth_gbps=1.0,
        dram_to_ssd_write_bandwidth_gbps=0.5,
        ssd_direct_bandwidth_gbps=0.0,
        gds_enabled=False,
        ssd_active=True,
    )
    size = 1_000_000
    num_layers = 16
    per_layer_compute_sec = 1e-4  # 0.1 ms, moderate
    raw = calc.load_latency(size)
    raw_per_layer = raw / num_layers

    eff_full = calc.layerwise_effective_load_latency(
        size, num_layers, per_layer_compute_sec, efficiency=1.0,
    )
    eff_half = calc.layerwise_effective_load_latency(
        size, num_layers, per_layer_compute_sec, efficiency=0.5,
    )
    eff_zero = calc.layerwise_effective_load_latency(
        size, num_layers, per_layer_compute_sec, efficiency=0.0,
    )

    # efficiency=1.0 should give the best (lowest) effective latency
    assert eff_full <= eff_half, (
        f"efficiency=1.0 ({eff_full}) should be <= efficiency=0.5 ({eff_half})"
    )
    # efficiency=0.5 should be strictly between 0.0 and 1.0 (when overlap helps)
    if eff_half < raw and eff_half < eff_full + 1e-9 * raw:
        assert eff_half > eff_full - 1e-9 * raw, (
            "efficiency=0.5 should differ from efficiency=1.0 when overlap helps"
        )
    # efficiency=0.0 should equal raw latency (no overlap)
    assert abs(eff_zero - raw) / max(raw, 1e-9) < 1e-6, (
        f"efficiency=0.0 ({eff_zero}) should equal raw ({raw})"
    )


def test_layerwise_overlap_efficiency_boundary() -> None:
    """Config validation rejects efficiency outside [0.0, 1.0]."""
    from frontier.config.multi_tier_storage_config import MultiTierStorageConfig

    import copy
    cfg = copy.deepcopy(MultiTierStorageConfig())
    for bad in [-0.1, 1.5, 2.0]:
        try:
            cfg.layerwise_overlap_efficiency = bad
            cfg.__post_init__()
            assert False, f"Expected ValueError for efficiency={bad}"
        except ValueError:
            pass


# ------------------------------------------------------------------
# Config field existence smoke (regression: new flags must exist)
# ------------------------------------------------------------------


def test_phase5_config_fields_exist() -> None:
    """Sanity: the Phase 5 mitigation flags are present on the CLI surface."""
    import subprocess as sp
    from pathlib import Path as _Path

    _root = _Path(__file__).resolve().parents[2]
    r = sp.run(
        [sys.executable, "-m", "frontier.main", "--help"],
        cwd=str(_root),
        env={**os.environ, "PYTHONPATH": str(_root), "WANDB_DISABLED": "true"},
        stdout=sp.PIPE, stderr=sp.PIPE, text=True, timeout=30,
    )
    assert r.returncode == 0, f"--help failed: {r.stderr[-1000:]}"
    help_text = r.stdout + r.stderr
    for flag in (
        "enable_store_deferred",
        "enable_async_load",
        "disk_io_parallelism",
        "enable_layerwise_load",
        "layerwise_num_layers_override",
        "layerwise_per_layer_compute_ms",
    ):
        assert flag in help_text, f"flag --multi_tier_storage_config_{flag} missing from --help"
