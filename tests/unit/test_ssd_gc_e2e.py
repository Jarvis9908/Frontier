#!/usr/bin/env python3
"""M1 e2e tests: SSD GC on/off dummy simulations over the prefix-cache trace.

The GC-on run uses periodic triggering aligned to t = 0/100/200s so the
t=200 GC window overlaps request 3's SSD below-hit load. Assertions:
  - GC events/spans appear with correct parity and metadata;
  - request 3's TTFT grows by ~the injected stall;
  - system metrics report ssd_gc stats only in the GC-on run;
  - structured trace check (incl. GC invariants r20-r24) passes.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

from frontier.config import SimulationConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_FIXTURE = REPO_ROOT / "examples" / "fixtures" / "prefix_cache_eviction_trace.csv"

_STALL_MS = 100.0


def _build_args(tmp_path, run_id: str, enable_gc: bool):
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
        # ~2 CPU blocks so request 1's copies are evicted from CPU and
        # request 3's prefix resolves to an SSD below-hit (SSD-only tier is
        # a pre-existing deadlock in this branch, unrelated to GC).
        "--analytical_multi_level_cache_config_cpu_capacity_gb", "0.0000005",
        "--analytical_multi_level_cache_config_ssd_capacity_gb", "8.0",
        "--analytical_multi_level_cache_config_enable_layerwise_load",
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
    if enable_gc:
        args += [
            "--analytical_multi_level_cache_config_enable_ssd_gc",
            "--analytical_multi_level_cache_config_gc_trigger_mode", "periodic",
            "--analytical_multi_level_cache_config_gc_interval_sec", "100.0",
            "--analytical_multi_level_cache_config_gc_phase_offset", "0.0",
            "--analytical_multi_level_cache_config_gc_service_policy", "full_block",
            "--analytical_multi_level_cache_config_gc_stall_mode", "lognormal",
            "--analytical_multi_level_cache_config_gc_lognormal_mu",
            str(math.log(_STALL_MS)),
            "--analytical_multi_level_cache_config_gc_lognormal_sigma", "1e-6",
            "--analytical_multi_level_cache_config_gc_random_seed", "1",
        ]
    return args


def _run(monkeypatch, tmp_path, run_id: str, enable_gc: bool):
    from frontier.simulator import Simulator

    args = _build_args(tmp_path, run_id, enable_gc)
    monkeypatch.setattr(sys, "argv", args)
    config = SimulationConfig.create_from_cli_args()
    simulator = Simulator(config)
    simulator.run()
    return config


def _load_trace(path: str):
    from frontier.trace.io import iter_trace_records

    return list(iter_trace_records(path))


def _request_ttft_ms(records) -> list[float]:
    """TTFT ms per REQUEST span, ordered by arrival time (0-based)."""
    result = []
    for record in records:
        if record.get("type") != "span":
            continue
        span = record["span"]
        if span.get("kind") != "REQUEST":
            continue
        result.append((float(span["ts"]), float(span["attrs"]["ttft_ms"])))
    result.sort(key=lambda item: item[0])
    return [ttft for _, ttft in result]


def test_ssd_gc_e2e_ttft_and_trace(monkeypatch, tmp_path) -> None:
    off_config = _run(monkeypatch, tmp_path, "gc_off", enable_gc=False)
    on_config = _run(monkeypatch, tmp_path, "gc_on", enable_gc=True)

    off_dir = off_config.metrics_config.output_dir
    on_dir = on_config.metrics_config.output_dir
    off_trace = _load_trace(os.path.join(off_dir, "frontier_trace.jsonl"))
    on_trace = _load_trace(os.path.join(on_dir, "frontier_trace.jsonl"))

    off_ttft = _request_ttft_ms(off_trace)
    on_ttft = _request_ttft_ms(on_trace)
    assert len(off_ttft) == 3
    assert len(on_ttft) == 3

    # GC-on request 3 (SSD below-hit at t=200) must be delayed ~stall.
    delta = on_ttft[2] - off_ttft[2]
    assert delta > _STALL_MS * 0.8, f"req3 TTFT delta too small: {delta} ms"
    assert delta < _STALL_MS * 1.5, f"req3 TTFT delta too large: {delta} ms"
    # Requests 1 and 2 are not SSD-load blocked in this window.
    assert on_ttft[0] == pytest.approx(off_ttft[0], abs=5.0)
    assert on_ttft[1] == pytest.approx(off_ttft[1], abs=5.0)

    # GC events/spans only in the GC-on run.
    def _gc_events(records):
        return [
            r["event"]
            for r in records
            if r.get("type") == "event"
            and r["event"]["event_type"] in ("SSDGcStartEvent", "SSDGcEndEvent")
        ]

    off_gc_events = _gc_events(off_trace)
    on_gc_events = _gc_events(on_trace)
    assert off_gc_events == []
    assert len(on_gc_events) >= 6  # >= 3 passes x (start + end)
    starts = [e for e in on_gc_events if e["event_type"] == "SSDGcStartEvent"]
    ends = [e for e in on_gc_events if e["event_type"] == "SSDGcEndEvent"]
    assert len(starts) == len(ends)

    gc_spans = [
        r["span"] for r in on_trace if r.get("type") == "span" and r["span"]["kind"] == "GC"
    ]
    assert len(gc_spans) == len(starts)
    assert all(abs(s["dur_ms"] - _STALL_MS) < 1.0 for s in gc_spans)
    assert all(s["attrs"]["domain_id"] == 0 for s in gc_spans)

    # Request-level GC wait attribution.
    req_spans = [
        r["span"]
        for r in on_trace
        if r.get("type") == "span"
        and r["span"]["kind"] == "REQUEST"
    ]
    req3_span = sorted(req_spans, key=lambda s: s["ts"])[-1]
    assert req3_span["attrs"]["gc_wait_ms"] > _STALL_MS * 0.8

    # System metrics.
    with open(os.path.join(on_dir, "system_metrics.json"), encoding="utf-8") as handle:
        on_metrics = json.load(handle)
    with open(os.path.join(off_dir, "system_metrics.json"), encoding="utf-8") as handle:
        off_metrics = json.load(handle)
    gc_stats = on_metrics["multi_level_kv_cache_statistics"]["ssd_gc"]
    assert gc_stats["ssd_gc_count"] == len(starts)
    assert gc_stats["ssd_gc_blocked_load_count"] >= 1
    assert "ssd_gc" not in off_metrics.get("multi_level_kv_cache_statistics", {})

    # Structured trace check report (r20-r24 GC invariants) must pass.
    with open(os.path.join(on_dir, "trace_checks.json"), encoding="utf-8") as handle:
        check_payload = json.load(handle)
    assert check_payload["failed"] == []
    for rule_id in ("r20", "r21", "r22", "r23", "r24"):
        assert check_payload["summary"].get(rule_id) == "PASS", rule_id
