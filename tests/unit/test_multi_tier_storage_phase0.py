#!/usr/bin/env python3
"""Phase 0 integration tests: CLI flag existence + deterministic regression.

Phase 0 exit criterion (I1 deterministic layer): when enable_gc=False, a simulation run
that passes the multi-tier storage flags must produce byte-level identical request
metrics to a baseline run that passes none of them (i.e. the config schema is inert
until phase 2/3 consume it).

These run actual `frontier.main` subprocesses in dummy_mode (no profiling data needed).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE = REPO_ROOT / "examples" / "fixtures" / "prefix_cache_shared_session_trace.csv"

_COMMON_FLAGS = [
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
    "--vllm_v1_scheduler_config_num_blocks", "128",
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
    "--metrics_config_write_metrics",
    "--metrics_config_store_request_metrics",
]

_MTS_FLAGS_OFF = [
    "--multi_tier_storage_config_topology", "hbm_dram_ssd",
    "--multi_tier_storage_config_blocks_per_chunk", "1",
    "--multi_tier_storage_config_dram_capacity_gb", "0.0",
    "--multi_tier_storage_config_ssd_capacity_gb", "0.0",
    "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", "0.0",
    "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", "0.0",
    "--multi_tier_storage_config_offload_prompt_only",
    "--no-multi_tier_storage_config_enable_gc",
]


def _run(tmp_path: Path, run_id: str, with_mts: bool) -> Path:
    out_dir = tmp_path / run_id
    cmd = [sys.executable, "-m", "frontier.main", *_COMMON_FLAGS,
           "--metrics_config_output_dir", str(out_dir),
           "--metrics_config_run_id", run_id]
    if with_mts:
        cmd += _MTS_FLAGS_OFF
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "WANDB_DISABLED": "true"}
    result = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert result.returncode == 0, f"run {run_id} failed:\n{result.stderr[-2000:]}"
    # locate request_metrics.csv under the model/run dir
    csvs = list(out_dir.rglob("request_metrics.csv"))
    assert csvs, f"no request_metrics.csv under {out_dir}"
    return csvs[0]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def test_multi_tier_storage_cli_flags_exist_in_help() -> None:
    """The 21 multi_tier_storage_config_* flags are exposed by `frontier.main --help`."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    result = subprocess.run([sys.executable, "-m", "frontier.main", "--help"],
                            cwd=str(REPO_ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert result.returncode == 0, result.stderr[:1000]
    for flag in (
        "--multi_tier_storage_config_topology",
        "--multi_tier_storage_config_enable_gc",
        "--multi_tier_storage_config_gds_enabled",
        "--multi_tier_storage_config_gc_lognormal_mu",
        "--multi_tier_storage_config_gc_lognormal_sigma",
        "--multi_tier_storage_config_gc_random_seed",
        "--multi_tier_storage_config_offload_prompt_only",
        "--multi_tier_storage_config_gc_service_policy_type",
    ):
        assert flag in result.stdout, f"missing CLI flag {flag} in --help"


def test_phase0_deterministic_baseline_byte_level_regression(tmp_path: Path) -> None:
    """Phase 0 exit: enable_gc=False + multi-tier flags == baseline (no flags) byte-for-byte."""
    baseline_csv = _read_csv(_run(tmp_path, "baseline", with_mts=False))
    mts_csv = _read_csv(_run(tmp_path, "with_mts", with_mts=True))

    assert list(baseline_csv.columns) == list(mts_csv.columns), "column shape differs"
    assert len(baseline_csv) == len(mts_csv), "row count differs"

    # Drop run_id (it differs by construction) before byte comparison.
    drop = [c for c in baseline_csv.columns if c == "run_id"]
    b = baseline_csv.drop(columns=drop, errors="ignore")
    w = mts_csv.drop(columns=drop, errors="ignore")

    # String-cast with a sentinel for NaN equality.
    b_s = b.fillna("__NA__").astype(str)
    w_s = w.fillna("__NA__").astype(str)
    assert b_s.equals(w_s), (
        "phase 0 regression FAILED: request metrics differ with enable_gc=False\n"
        + _first_diff(b_s, w_s)
    )


def _first_diff(b: pd.DataFrame, w: pd.DataFrame) -> str:
    diffs = []
    for col in b.columns:
        if not b[col].equals(w[col]):
            diffs.append(f"  column '{col}': baseline={list(b[col].values)[:3]} vs mts={list(w[col].values)[:3]}")
    return "\n".join(diffs[:10])
