#!/usr/bin/env python3
"""M4 e2e tests: SSD GC theory parameter source (write_volume + occupancy).

Both runs use the tiny prefix-eviction fixture so the whole suite stays fast:

- write_volume: the derived threshold is ~512 B (pass budget 2 KiB, WA=5),
  so the ~1 KiB of SSD stores crosses it and GC passes fire;
- occupancy: the SSD capacity is shrunk to 3 blocks so the cache-domain
  usage crosses the high watermark mid-run and GC fires.

Assertions: GC event/span parity, theory audit fields, system-metrics audit,
and structured trace check invariants r20-r24.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from frontier.config import SimulationConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_FIXTURE = REPO_ROOT / "examples" / "fixtures" / "prefix_cache_eviction_trace.csv"


def _build_args(tmp_path, run_id: str, *, mode: str):
    args = [
        "frontier",
        "--simulation_mode", "online",
        "--sys_arch", "co-location",
        "--cc_backend_config_type", "analytical",
        "--cluster_config_num_replicas", "1",
        "--cluster_scheduler_config_type", "round_robin",
        "--replica_config_device", "a100",
        "--replica_config_model_name", "meta-llama/Llama-2-tiny",
        "--replica_config_attn_tensor_parallel_size", "1",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_config_attn_data_parallel_size", "1",
        "--replica_scheduler_config_type", "vllm_v1",
        "--vllm_v1_scheduler_config_block_size", "16",
        "--vllm_v1_scheduler_config_num_blocks", "3",
        "--vllm_v1_scheduler_config_max_tokens_in_batch", "64",
        "--vllm_v1_scheduler_config_long_prefill_token_threshold", "0",
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--decode_cuda_graph_mode", "none",
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", str(TRACE_FIXTURE),
        "--trace_request_generator_config_max_tokens", "64",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms", "5.0",
        "--multi_level_cache_config_type", "analytical",
        "--analytical_multi_level_cache_config_cpu_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_enable_layerwise_load",
        "--analytical_multi_level_cache_config_enable_ssd_gc",
        "--analytical_multi_level_cache_config_gc_parameter_source", "theory",
        "--analytical_multi_level_cache_config_gc_random_seed", "1",
        "--metrics_config_output_dir", str(tmp_path),
        "--metrics_config_run_id", run_id,
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--metrics_config_enable_structured_trace",
        "--metrics_config_enable_structured_trace_check",
        "--metrics_config_structured_trace_check_fail_on_error",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--no-metrics_config_store_frontier_stage_batch_ledger",
    ]
    if mode == "write_volume":
        # B_gc = 2 KiB, WA = 1/(1-0.8) = 5 -> T = 512 B.
        args += [
            "--analytical_multi_level_cache_config_ssd_capacity_gb", "8.0",
            "--analytical_multi_level_cache_config_gc_trigger_mode",
            "write_volume",
            "--analytical_multi_level_cache_config_gc_theory_fill_ratio",
            "0.8",
            "--analytical_multi_level_cache_config_gc_theory_pass_budget_mib",
            "0.001953125",
            "--analytical_multi_level_cache_config_gc_lognormal_sigma",
            "1e-6",
        ]
    else:
        # 3 blocks x 512 B/block -> usage 2/3 >= 0.6 after the second store.
        args += [
            "--analytical_multi_level_cache_config_ssd_capacity_gb",
            "0.000001430511474609375",
            "--analytical_multi_level_cache_config_gc_trigger_mode",
            "occupancy",
            "--analytical_multi_level_cache_config_gc_occupancy_high_watermark",
            "0.6",
            "--analytical_multi_level_cache_config_gc_occupancy_low_watermark",
            "0.2",
            "--analytical_multi_level_cache_config_gc_lognormal_sigma",
            "1e-6",
        ]
    return args


def _run(monkeypatch, tmp_path, run_id: str, mode: str):
    from frontier.simulator import Simulator

    args = _build_args(tmp_path, run_id, mode=mode)
    monkeypatch.setattr(sys, "argv", args)
    config = SimulationConfig.create_from_cli_args()
    simulator = Simulator(config)
    simulator.run()
    return config


def _load_trace(path: str):
    from frontier.trace.io import iter_trace_records

    return list(iter_trace_records(path))


def _assert_common(config, run_id: str, *, min_passes: int, trigger_mode: str):
    run_dir = config.metrics_config.output_dir
    trace = _load_trace(os.path.join(run_dir, "frontier_trace.jsonl"))

    gc_events = [
        r["event"]
        for r in trace
        if r.get("type") == "event"
        and r["event"]["event_type"]
        in ("SSDGcStartEvent", "SSDGcEndEvent")
    ]
    starts = [e for e in gc_events if e["event_type"] == "SSDGcStartEvent"]
    ends = [e for e in gc_events if e["event_type"] == "SSDGcEndEvent"]
    assert len(starts) == len(ends)
    assert len(starts) >= min_passes
    assert all(
        e["attrs"]["gc_parameter_source"] == "theory" for e in gc_events
    )

    gc_spans = [
        r["span"]
        for r in trace
        if r.get("type") == "span" and r["span"]["kind"] == "GC"
    ]
    assert len(gc_spans) == len(starts)
    assert all(
        s["attrs"]["gc_parameter_source"] == "theory" for s in gc_spans
    )
    assert all(
        "theory_copy_bandwidth_gbps" in s["attrs"] for s in gc_spans
    )

    with open(
        os.path.join(run_dir, "system_metrics.json"), encoding="utf-8"
    ) as handle:
        metrics = json.load(handle)
    stats_block = metrics["multi_level_kv_cache_statistics"]
    audit = stats_block["ssd_gc_audit"][0]
    assert audit["gc_parameter_source"] == "theory"
    assert audit["gc_trigger_mode"] == trigger_mode
    assert audit["theory_write_amplification"] > 1.0
    assert audit["theory_stall_base_ms"] > 0.0
    assert audit["observed_ssd_store_bytes"] > 0
    assert audit["expected_gc_count"] >= min_passes
    assert audit["no_trigger_reason"] is None

    with open(
        os.path.join(run_dir, "trace_checks.json"), encoding="utf-8"
    ) as handle:
        check_payload = json.load(handle)
    assert check_payload["failed"] == []
    for rule_id in ("r20", "r21", "r22", "r23", "r24"):
        assert check_payload["summary"].get(rule_id) == "PASS", rule_id


def test_ssd_gc_theory_write_volume_e2e(monkeypatch, tmp_path) -> None:
    config = _run(monkeypatch, tmp_path, "theory_wv", mode="write_volume")
    _assert_common(
        config,
        "theory_wv",
        min_passes=2,
        trigger_mode="write_volume",
    )


def test_ssd_gc_theory_occupancy_e2e(monkeypatch, tmp_path) -> None:
    config = _run(monkeypatch, tmp_path, "theory_occ", mode="occupancy")
    _assert_common(
        config,
        "theory_occ",
        min_passes=1,
        trigger_mode="occupancy",
    )
