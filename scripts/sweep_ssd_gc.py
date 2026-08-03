#!/usr/bin/env python3
"""SSD GC parameter sweep: GC on/off x service policy x stall assumptions.

Runs short online dummy simulations over the prefix-eviction trace and prints
a comparison table of TTFT (per request) and system-level GC metrics.

- ``--mode explicit`` (default): periodic trigger aligned to t=0/100/200s so
  the t=200 GC pass overlaps request 3's SSD below-hit load; sweeps service
  policy x stall.
- ``--mode theory``: ``gc_parameter_source=theory`` with the occupancy
  trigger and a 3-block SSD cache; sweeps the low/base/high assumption
  tiers (fill ratio u, GC bandwidth fraction c, jitter sigma).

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


def _base_args(
    output_root: str, run_id: str, ssd_capacity_gb: str = "8.0"
) -> list[str]:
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
        "--analytical_multi_level_cache_config_ssd_capacity_gb",
        ssd_capacity_gb,
        "--analytical_multi_level_cache_config_enable_layerwise_load",
        "--metrics_config_output_dir", output_root,
        "--metrics_config_run_id", run_id,
        "--metrics_config_write_metrics",
        "--metrics_config_enable_structured_trace",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
    ]


def _run(
    output_root: str,
    run_id: str,
    gc_config: dict | None,
    theory_tier: str | None = None,
    theory_control: bool = False,
) -> dict:
    ssd_capacity_gb = "8.0"
    if theory_tier is not None or theory_control:
        # 3 blocks x 512 B/block (Llama-2-tiny) so the cache fills and the
        # occupancy high watermark is crossed mid-run.
        ssd_capacity_gb = "0.000001430511474609375"
    args = _base_args(output_root, run_id, ssd_capacity_gb)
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
    if theory_tier is not None:
        tiers = {
            "low": ("0.7", "0.2", "0.5"),
            "base": ("0.8", "0.35", "1.0"),
            "high": ("0.9", "0.5", "1.5"),
        }
        fill, frac, sigma = tiers[theory_tier]
        args += [
            "--analytical_multi_level_cache_config_enable_ssd_gc",
            "--analytical_multi_level_cache_config_gc_parameter_source",
            "theory",
            "--analytical_multi_level_cache_config_gc_trigger_mode",
            "occupancy",
            "--analytical_multi_level_cache_config_gc_occupancy_high_watermark",
            "0.6",
            "--analytical_multi_level_cache_config_gc_occupancy_low_watermark",
            "0.2",
            "--analytical_multi_level_cache_config_gc_theory_fill_ratio",
            fill,
            "--analytical_multi_level_cache_config_gc_theory_gc_bandwidth_fraction",
            frac,
            "--analytical_multi_level_cache_config_gc_stall_mode",
            "structured_jitter",
            "--analytical_multi_level_cache_config_gc_lognormal_sigma",
            sigma,
            "--analytical_multi_level_cache_config_gc_service_policy",
            "degraded_bandwidth",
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
    parser.add_argument(
        "--mode",
        choices=("explicit", "theory"),
        default="explicit",
        help="Sweep mode: explicit periodic mechanism sweep or theory tiers.",
    )
    parser.add_argument(
        "--theory-tier",
        choices=("low", "base", "high"),
        default="base",
        help="Assumption tier for --mode theory.",
    )
    args = parser.parse_args()

    if args.mode == "theory":
        runs: list[dict] = [
            _run(
                args.output_root,
                "gc_off",
                None,
                theory_control=True,
            )
        ]
        for tier in ("low", "base", "high"):
            runs.append(
                _run(
                    args.output_root,
                    f"gc_on_theory_{tier}",
                    None,
                    theory_tier=tier,
                )
            )
    else:
        runs = [_run(args.output_root, "gc_off", None)]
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
    if args.mode == "theory":
        print(f"{'run':<28}{'tier':<8}{'gc#':>6}{'stall_base_ms':>14}"
              f"{'req1':>9}{'req2':>9}{'req3':>9}{'dTTFT3':>10}")
    else:
        print(f"{'run':<32}{'policy':<22}{'stall_ms':>9}{'gc#':>6}"
              f"{'req1':>9}{'req2':>9}{'req3':>9}{'dTTFT3':>10}")
    for run in runs:
        ttfts = _request_ttfts(run["run_dir"])
        stats_block = run["system"].get(
            "multi_level_kv_cache_statistics", {}
        )
        gc = stats_block.get("ssd_gc", {})
        audit = (stats_block.get("ssd_gc_audit") or [{}])[0]
        delta = ttfts[2] - off_ttft[2]
        if args.mode == "theory":
            tier = run["run_id"].replace("gc_on_theory_", "")
            stall_base = audit.get("theory_stall_base_ms", 0.0)
            print(
                f"{run['run_id']:<28}{tier:<8}"
                f"{int(gc.get('ssd_gc_count', 0)):>6}"
                f"{float(stall_base):>14.4f}"
                f"{ttfts[0]:>9.1f}{ttfts[1]:>9.1f}"
                f"{ttfts[2]:>9.1f}{delta:>10.1f}"
            )
        else:
            print(
                f"{run['run_id']:<32}{run['policy']:<22}"
                f"{run['stall_ms']:>9.0f}"
                f"{int(gc.get('ssd_gc_count', 0)):>6}"
                f"{ttfts[0]:>9.1f}{ttfts[1]:>9.1f}"
                f"{ttfts[2]:>9.1f}{delta:>10.1f}"
            )


if __name__ == "__main__":
    main()
