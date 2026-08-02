#!/usr/bin/env python3
"""SSD GC parameter sweep: GC on/off x service policy x stall assumptions.

Runs short online dummy simulations over the prefix-eviction trace and prints
a comparison table of TTFT (per request) and system-level GC metrics. The
third request resolves to an SSD below-hit at t=200s; the periodic trigger
aligned to t=0/100/200s makes the t=200 GC pass overlap that load.

Theory-only: stall parameters are assumptions, not hardware measurements.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACE_FIXTURE = REPO_ROOT / "examples" / "fixtures" / "prefix_cache_eviction_trace.csv"


def _base_args(output_root: str, run_id: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "frontier.main",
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
        "--analytical_multi_level_cache_config_cpu_capacity_gb", "0.0000005",
        "--analytical_multi_level_cache_config_ssd_capacity_gb", "8.0",
        "--analytical_multi_level_cache_config_enable_layerwise_load",
        "--metrics_config_output_dir", output_root,
        "--metrics_config_run_id", run_id,
        "--metrics_config_write_metrics",
        "--metrics_config_enable_structured_trace",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
    ]


def _run(output_root: str, run_id: str, gc_config: dict | None) -> dict:
    args = _base_args(output_root, run_id)
    if gc_config:
        args += [
            "--analytical_multi_level_cache_config_enable_ssd_gc",
            "--analytical_multi_level_cache_config_gc_trigger_mode", "periodic",
            "--analytical_multi_level_cache_config_gc_interval_sec", "100.0",
            "--analytical_multi_level_cache_config_gc_phase_offset", "0.0",
            "--analytical_multi_level_cache_config_gc_service_policy",
            gc_config["policy"],
            "--analytical_multi_level_cache_config_gc_stall_mode", "lognormal",
            "--analytical_multi_level_cache_config_gc_lognormal_mu",
            str(math.log(gc_config["stall_ms"])),
            "--analytical_multi_level_cache_config_gc_lognormal_sigma", "1e-6",
            "--analytical_multi_level_cache_config_gc_random_seed", "1",
        ]
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    subprocess.run(args, cwd=str(REPO_ROOT), env=env, check=True)
    run_dir = _resolve_run_dir(output_root, run_id)
    with open(os.path.join(run_dir, "system_metrics.json"), encoding="utf-8") as handle:
        system = json.load(handle)
    return {
        "run_id": run_id,
        "policy": (gc_config or {}).get("policy", "-"),
        "stall_ms": (gc_config or {}).get("stall_ms", 0.0),
        "system": system,
        "run_dir": run_dir,
    }


def _resolve_run_dir(output_root: str, run_id: str) -> str:
    for model_dir in Path(output_root).iterdir():
        for workload_dir in model_dir.iterdir():
            candidate = workload_dir / run_id
            if candidate.is_dir():
                return str(candidate)
    raise FileNotFoundError(f"run dir not found for {run_id} under {output_root}")


def _request_ttfts(run_dir: str) -> list[float]:
    trace_path = os.path.join(run_dir, "frontier_trace.jsonl")
    from frontier.trace.io import iter_trace_records

    spans = [
        record["span"]
        for record in iter_trace_records(trace_path)
        if record.get("type") == "span" and record["span"]["kind"] == "REQUEST"
    ]
    spans.sort(key=lambda s: s["ts"])
    return [float(s["attrs"]["ttft_ms"]) for s in spans]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "outputs" / "ssd_gc_sweep"),
    )
    args = parser.parse_args()

    runs: list[dict] = [_run(args.output_root, "gc_off", None)]
    for policy in ("full_block", "degraded_bandwidth"):
        for stall_ms in (20.0, 100.0, 500.0):
            runs.append(
                _run(
                    args.output_root,
                    f"gc_on_{policy}_{int(stall_ms)}ms",
                    {"policy": policy, "stall_ms": stall_ms},
                )
            )

    off_ttft = _request_ttfts(runs[0]["run_dir"])
    print(f"{'run':<32}{'policy':<22}{'stall_ms':>9}{'gc#':>6}"
          f"{'req1':>9}{'req2':>9}{'req3':>9}{'dTTFT3':>10}")
    for run in runs:
        ttfts = _request_ttfts(run["run_dir"])
        gc = run["system"].get("multi_level_kv_cache_statistics", {}).get(
            "ssd_gc", {}
        )
        delta = ttfts[2] - off_ttft[2]
        print(
            f"{run['run_id']:<32}{run['policy']:<22}{run['stall_ms']:>9.0f}"
            f"{int(gc.get('ssd_gc_count', 0)):>6}"
            f"{ttfts[0]:>9.1f}{ttfts[1]:>9.1f}{ttfts[2]:>9.1f}{delta:>10.1f}"
        )


if __name__ == "__main__":
    main()
