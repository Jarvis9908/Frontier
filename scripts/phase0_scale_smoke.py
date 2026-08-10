#!/usr/bin/env python3
"""Phase 0 scale smoke: measure wall time / disk / memory for 1M-token runs.

Runs the real balanced V4/K3 RPS configurations (theoretical roofline,
rdma, layerwise, prefix caching) over a synthetic cold 1M-token workload
and reports wall-clock time, trace size and run-dir size. Used to freeze
the experiment budget (see docs/experiments/ssd_gc_longtail_online.md).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _model_config(model: str) -> dict:
    if model == "v4":
        return {
            "model_name": "deepseek-ai/DeepSeek-V4-Pro",
            "attn_tp": "8",
            "attn_dp": "8",
            "moe_ep": "64",
            "total_experts": "384",
            "router_topk": "6",
            "rps_ssds": "96",
            "l1_switch": "32768.0",
            "domains": "8",
        }
    if model == "k3":
        return {
            "model_name": "moonshotai/Kimi-K3",
            "attn_tp": "8",
            "attn_dp": "16",
            "moe_ep": "128",
            "total_experts": "896",
            "router_topk": "16",
            "rps_ssds": "192",
            "l1_switch": "65536.0",
            "domains": "16",
        }
    raise ValueError(f"unknown model {model!r}")


def _base_args(
    model: str,
    run_id: str,
    output_root: Path,
    trace_file: Path,
    prefill: int,
    decode: int,
    num_requests: int,
    qps: float,
    block_size: int = 128,
    num_blocks: int = 32768,
    io_mode: str = "rdma",
    max_tokens: int | None = None,
    structured_trace: bool = True,
) -> list[str]:
    cfg = _model_config(model)
    args_list = [
        sys.executable,
        "-m",
        "frontier.main",
        "--simulation_mode", "online",
        "--sys_arch", "co-location",
        "--cc_backend_config_type", "astra_sim_analytical",
        "--astra_sim_analytical_cc_backend_config_intra_server_bandwidth_gbps",
        "16000",
        "--astra_sim_analytical_cc_backend_config_inter_server_bandwidth_gbps",
        "16000",
        "--cluster_config_num_replicas", "1",
        "--replica_config_model_name", cfg["model_name"],
        "--replica_config_device", "ascend_950pr",
        "--replica_config_network_device", "ascend_950pr_lingqu",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_config_attn_tensor_parallel_size", cfg["attn_tp"],
        "--replica_config_attn_data_parallel_size", cfg["attn_dp"],
        "--replica_config_moe_tensor_parallel_size", "1",
        "--replica_config_moe_expert_parallel_size", cfg["moe_ep"],
        "--replica_config_total_expert_num", cfg["total_experts"],
        "--replica_config_router_topk", cfg["router_topk"],
        "--replica_scheduler_config_type", "vllm_v1",
        "--decode_cuda_graph_mode", "none",
        "--vllm_v1_scheduler_config_block_size", str(block_size),
        "--vllm_v1_scheduler_config_num_blocks", str(num_blocks),
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", str(trace_file),
        "--trace_request_generator_config_max_tokens",
        str(max_tokens if max_tokens is not None else prefill),
        "--execution_time_predictor_config_type", "theoretical",
        "--theoretical_execution_time_predictor_config_compute_efficiency",
        "0.35",
        "--theoretical_execution_time_predictor_config_bandwidth_efficiency",
        "0.7",
        "--theoretical_execution_time_predictor_config_precision", "fp8",
        "--multi_level_cache_config_type", "analytical",
        "--analytical_multi_level_cache_config_cpu_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_ssd_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_rps_ssds_per_server",
        cfg["rps_ssds"],
        "--analytical_multi_level_cache_config_rps_num_servers", "1",
        "--analytical_multi_level_cache_config_rps_per_ssd_capacity_gb",
        "65536.0",
        "--analytical_multi_level_cache_config_rps_per_ssd_read_bandwidth_gbps",
        "320.0",
        "--analytical_multi_level_cache_config_rps_per_ssd_write_bandwidth_gbps",
        "160.0",
        "--analytical_multi_level_cache_config_rps_io_mode", io_mode,
        "--analytical_multi_level_cache_config_l1_switch_bandwidth_gbps",
        cfg["l1_switch"],
        "--analytical_multi_level_cache_config_l1_switch_efficiency", "1.0",
        "--analytical_multi_level_cache_config_gpu_to_cpu_bandwidth_gbps",
        "256.0",
        "--analytical_multi_level_cache_config_rps_buffer_pool_mb", "256.0",
        "--analytical_multi_level_cache_config_enable_async_load",
        "--analytical_multi_level_cache_config_enable_layerwise_load",
        "--analytical_multi_level_cache_config_load_pipeline_depth", "2",
        "--analytical_multi_level_cache_config_bandwidth_efficiency", "0.7",
        "--analytical_multi_level_cache_config_cache_domains_per_replica",
        cfg["domains"],
        "--analytical_multi_level_cache_config_cache_domain_assignment",
        "session_hash",
        "--metrics_config_output_dir", str(output_root),
        "--metrics_config_run_id", run_id,
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
    ]
    if structured_trace:
        args_list = args_list + [
            "--metrics_config_enable_structured_trace",
            "--metrics_config_enable_structured_trace_check",
            "--metrics_config_structured_trace_check_fail_on_error",
        ]
    return args_list


def _resolve_run_dir(output_root: Path, run_id: str) -> Path:
    for model_dir in output_root.iterdir():
        if not model_dir.is_dir():
            continue
        for workload_dir in model_dir.iterdir():
            if not workload_dir.is_dir():
                continue
            candidate = workload_dir / run_id
            if candidate.is_dir():
                return candidate
    raise FileNotFoundError(f"run dir not found for {run_id}")


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("v4", "k3"), default="v4")
    parser.add_argument("--prefill", type=int, default=1_048_576)
    parser.add_argument("--decode", type=int, default=128)
    parser.add_argument("--num-requests", type=int, default=50)
    parser.add_argument("--qps", type=float, default=1000.0)
    parser.add_argument("--gc", action="store_true")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--num-blocks", type=int, default=32768)
    parser.add_argument("--io-mode", choices=("rdma", "staged"), default="rdma")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--trace-file", type=Path, default=None)
    parser.add_argument("--no-structured-trace", action="store_true")
    parser.add_argument("--hit-ratio", type=float, default=0.0)
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "outputs" / "phase0" / "scale_smoke"),
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    trace_dir = output_root / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_file = args.trace_file
    if trace_file is None:
        trace_file = trace_dir / (
            f"smoke_{args.model}_{args.prefill // 1024}k"
            f"_n{args.num_requests}_h{int(args.hit_ratio*100)}.csv"
        )
    if not trace_file.exists():
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "generate_long_context_trace.py"),
                "--length", str(args.prefill),
                "--num-requests", str(args.num_requests),
                "--hit-ratio", str(args.hit_ratio),
                "--decode-tokens", str(args.decode),
                "--block-size", "128",
                "--interval-sec", "0.05",
                "--output", str(trace_file),
            ],
            cwd=str(REPO_ROOT),
            check=True,
        )
    run_id = (
        f"{args.model}_smoke_{args.prefill // 1024}k"
        f"_n{args.num_requests}"
        f"{'_gc' if args.gc else ''}"
    )
    gc_common = [
        "--analytical_multi_level_cache_config_enable_rps_gc",
        "--analytical_multi_level_cache_config_gc_trigger_mode", "periodic",
        "--analytical_multi_level_cache_config_gc_interval_sec", "100.0",
        "--analytical_multi_level_cache_config_gc_phase_offset", "0.0",
        "--analytical_multi_level_cache_config_gc_service_policy",
        "full_block",
        "--analytical_multi_level_cache_config_gc_stall_mode", "mixture",
        "--analytical_multi_level_cache_config_gc_extreme_stall_ms", "100.0",
        "--analytical_multi_level_cache_config_gc_extreme_probability",
        "5e-4",
        "--analytical_multi_level_cache_config_gc_random_seed", "1",
    ]
    cmd = _base_args(
        args.model,
        run_id,
        output_root,
        trace_file,
        args.prefill,
        args.decode,
        args.num_requests,
        args.qps,
        args.block_size,
        args.num_blocks,
        args.io_mode,
        args.max_tokens,
        not args.no_structured_trace,
    ) + (gc_common if args.gc else [])
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    log_path = output_root / f"{run_id}.log"
    print(f"--- running {run_id} ---")
    started = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log_handle:
        try:
            subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError:
            print(f"  !! run failed; log tail:")
            tail = log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()[-40:]
            for line in tail:
                print(f"    {line}")
            raise
    wall_s = time.perf_counter() - started

    run_dir = _resolve_run_dir(output_root, run_id)
    trace_path = run_dir / "frontier_trace.jsonl"
    trace_size = trace_path.stat().st_size if trace_path.exists() else 0
    total_size = _dir_size(run_dir)
    report = {
        "run_id": run_id,
        "model": args.model,
        "prefill_tokens": args.prefill,
        "num_requests": args.num_requests,
        "gc": args.gc,
        "wall_seconds": round(wall_s, 3),
        "trace_bytes": trace_size,
        "run_dir_bytes": total_size,
    }
    with open(output_root / f"{run_id}.report.json", "w", encoding="utf-8") as h:
        json.dump(report, h, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"run dir: {run_dir}")


if __name__ == "__main__":
    main()
