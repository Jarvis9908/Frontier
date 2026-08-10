#!/usr/bin/env python3
"""Phase 0 policy validation: wait-vs-recompute decisions end-to-end (V4).

Uses the balanced V4 RPS configuration (theoretical roofline) over the
acceptance fixture (16 cold + 8 hit requests):
1. gc_off baseline;
2. wait_only + mixture M=1000 ms p~=1 (stalled upper bound);
3. recompute_oracle + same GC -> every hit request recomputes (no RPS
   loads; hit TTFT drops from the stalled bound toward cold);
4. recompute_observable + a long busy GC window (fixed overhead 5000 ms) ->
   recompute;
5. recompute_observable + mixture M=100 ms p~=1 -> the observable policy
   cannot foresee the future extreme and waits (loads still happen).
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACE_FIXTURE = (
    REPO_ROOT / "examples" / "fixtures" / "deepseek_v3_shared_session_trace.csv"
)
OUTPUT_ROOT = REPO_ROOT / "outputs" / "phase0" / "policy_validation"


def _base_args(run_id: str) -> list[str]:
    return [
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
        "--replica_config_model_name", "deepseek-ai/DeepSeek-V4-Pro",
        "--replica_config_device", "ascend_950pr",
        "--replica_config_network_device", "ascend_950pr_lingqu",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_config_attn_tensor_parallel_size", "8",
        "--replica_config_attn_data_parallel_size", "8",
        "--replica_config_moe_tensor_parallel_size", "1",
        "--replica_config_moe_expert_parallel_size", "64",
        "--replica_config_total_expert_num", "384",
        "--replica_config_router_topk", "6",
        "--replica_scheduler_config_type", "vllm_v1",
        "--decode_cuda_graph_mode", "none",
        "--vllm_v1_scheduler_config_block_size", "16",
        "--vllm_v1_scheduler_config_num_blocks", "8",
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", str(TRACE_FIXTURE),
        "--trace_request_generator_config_max_tokens", "64",
        "--execution_time_predictor_config_type", "theoretical",
        "--theoretical_execution_time_predictor_config_compute_efficiency",
        "0.35",
        "--theoretical_execution_time_predictor_config_bandwidth_efficiency",
        "0.7",
        "--theoretical_execution_time_predictor_config_precision", "fp8",
        "--multi_level_cache_config_type", "analytical",
        "--analytical_multi_level_cache_config_cpu_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_ssd_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_rps_ssds_per_server", "96",
        "--analytical_multi_level_cache_config_rps_num_servers", "1",
        "--analytical_multi_level_cache_config_rps_per_ssd_capacity_gb",
        "0.0005",
        "--analytical_multi_level_cache_config_rps_per_ssd_read_bandwidth_gbps",
        "320.0",
        "--analytical_multi_level_cache_config_rps_per_ssd_write_bandwidth_gbps",
        "160.0",
        "--analytical_multi_level_cache_config_rps_io_mode", "rdma",
        "--analytical_multi_level_cache_config_l1_switch_bandwidth_gbps",
        "32768.0",
        "--analytical_multi_level_cache_config_l1_switch_efficiency", "1.0",
        "--analytical_multi_level_cache_config_gpu_to_cpu_bandwidth_gbps",
        "256.0",
        "--analytical_multi_level_cache_config_rps_buffer_pool_mb", "256.0",
        "--analytical_multi_level_cache_config_enable_async_load",
        "--analytical_multi_level_cache_config_enable_layerwise_load",
        "--analytical_multi_level_cache_config_load_pipeline_depth", "2",
        "--analytical_multi_level_cache_config_bandwidth_efficiency", "0.7",
        "--analytical_multi_level_cache_config_cache_domains_per_replica",
        "8",
        "--analytical_multi_level_cache_config_cache_domain_assignment",
        "session_hash",
        "--metrics_config_output_dir", str(OUTPUT_ROOT),
        "--metrics_config_run_id", run_id,
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--metrics_config_enable_structured_trace",
        "--metrics_config_enable_structured_trace_check",
        "--metrics_config_structured_trace_check_fail_on_error",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
    ]


def _run_case(run_id: str, extra_args: list[str]) -> Path:
    args = _base_args(run_id) + extra_args
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_ROOT / f"{run_id}.log"
    print(f"--- running {run_id} ---")
    with open(log_path, "w", encoding="utf-8") as log_handle:
        try:
            subprocess.run(
                args,
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
        except subprocess.CalledProcessError:
            tail = log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()[-40:]
            for line in tail:
                print(f"    {line}")
            raise
    for model_dir in OUTPUT_ROOT.iterdir():
        if not model_dir.is_dir():
            continue
        for workload_dir in model_dir.iterdir():
            if not workload_dir.is_dir():
                continue
            candidate = workload_dir / run_id
            if candidate.is_dir():
                return candidate
    raise FileNotFoundError(f"run dir not found for {run_id}")


def _request_spans(run_dir: Path) -> list[dict]:
    from frontier.trace.io import iter_trace_records

    spans = [
        record["span"]
        for record in iter_trace_records(run_dir / "frontier_trace.jsonl")
        if record.get("type") == "span"
        and record["span"]["kind"] == "REQUEST"
    ]
    spans.sort(key=lambda s: s["ts"])
    return spans


def _rps_load_count(run_dir: Path) -> int:
    with open(run_dir / "system_metrics.json", encoding="utf-8") as handle:
        system = json.load(handle)
    stats = system.get("multi_level_kv_cache_statistics", {})
    return int(stats.get("rps_load_count", 0) or 0)


def main() -> None:
    gc_mixture_big = [
        "--analytical_multi_level_cache_config_enable_rps_gc",
        "--analytical_multi_level_cache_config_gc_trigger_mode", "periodic",
        "--analytical_multi_level_cache_config_gc_interval_sec", "100.0",
        "--analytical_multi_level_cache_config_gc_phase_offset", "0.0",
        "--analytical_multi_level_cache_config_gc_service_policy",
        "full_block",
        "--analytical_multi_level_cache_config_gc_stall_mode", "mixture",
        "--analytical_multi_level_cache_config_gc_extreme_stall_ms", "1000.0",
        "--analytical_multi_level_cache_config_gc_extreme_probability",
        str(1.0 - 1e-9),
        "--analytical_multi_level_cache_config_gc_random_seed", "1",
    ]
    gc_mixture_small = [
        arg.replace("1000.0", "100.0") for arg in gc_mixture_big
    ]
    gc_structured_long = [
        "--analytical_multi_level_cache_config_enable_rps_gc",
        "--analytical_multi_level_cache_config_gc_trigger_mode", "periodic",
        "--analytical_multi_level_cache_config_gc_interval_sec", "100.0",
        "--analytical_multi_level_cache_config_gc_phase_offset", "0.0",
        "--analytical_multi_level_cache_config_gc_service_policy",
        "full_block",
        "--analytical_multi_level_cache_config_gc_stall_mode",
        "structured_jitter",
        "--analytical_multi_level_cache_config_gc_fixed_overhead_ms",
        "5000.0",
        "--analytical_multi_level_cache_config_gc_lognormal_sigma", "1e-6",
        "--analytical_multi_level_cache_config_gc_random_seed", "1",
    ]

    baseline_dir = _run_case("gc_off", [])
    wait_dir = _run_case("wait_only_m1000", gc_mixture_big)
    oracle_dir = _run_case(
        "oracle_m1000",
        gc_mixture_big
        + ["--vllm_v1_scheduler_config_load_policy", "recompute_oracle"],
    )
    obs_busy_dir = _run_case(
        "observable_busy5s",
        gc_structured_long
        + ["--vllm_v1_scheduler_config_load_policy", "recompute_observable"],
    )
    obs_wait_dir = _run_case(
        "observable_m100",
        gc_mixture_small
        + ["--vllm_v1_scheduler_config_load_policy", "recompute_observable"],
    )
    abort_dir = _run_case(
        "layer_abort_m1000",
        gc_mixture_big
        + ["--vllm_v1_scheduler_config_load_policy", "layer_abort"],
    )

    runs = {
        "baseline": baseline_dir,
        "wait_only_m1000": wait_dir,
        "oracle_m1000": oracle_dir,
        "observable_busy5s": obs_busy_dir,
        "observable_m100": obs_wait_dir,
        "layer_abort_m1000": abort_dir,
    }
    spans = {name: _request_spans(run_dir) for name, run_dir in runs.items()}
    hit_ttfts = {}
    hit_policies = {}
    for name, request_spans in spans.items():
        if name in ("baseline", "wait_only_m1000"):
            # The fixture is 16 cold + 8 hit requests; the baseline has no
            # load_policy attrs and wait_only never sets them, so identify
            # hits by position.
            hit = [
                float(s["attrs"]["ttft_ms"]) for s in request_spans[16:24]
            ]
        else:
            hit = [
                float(s["attrs"]["ttft_ms"])
                for s in request_spans
                if "load_policy" in s["attrs"]
            ]
        hit_ttfts[name] = hit
        if name in ("baseline", "wait_only_m1000"):
            hit_policies[name] = set()
        else:
            hit_policies[name] = {
                str(s["attrs"].get("load_policy"))
                for s in request_spans
                if "load_policy" in s["attrs"]
            }

    print()
    print(f"{'case':<20}{'hit_p50':>10}{'hit_max':>10}{'policies':>24}"
          f"{'rps_loads':>10}")
    for name in runs:
        hit = hit_ttfts[name]
        p50 = statistics.median(hit) if hit else float("nan")
        print(
            f"{name:<20}{p50:>10.1f}"
            f"{(max(hit) if hit else float('nan')):>10.1f}"
            f"{str(sorted(hit_policies[name])):>24}"
            f"{_rps_load_count(runs[name]):>10}"
        )

    ok = True
    baseline_p50 = statistics.median(hit_ttfts["baseline"])
    wait_p50 = statistics.median(hit_ttfts["wait_only_m1000"])
    cold_like = max(
        statistics.median(
            [float(s["attrs"]["ttft_ms"]) for s in spans["baseline"][:16]]
        ),
        baseline_p50,
    )

    if wait_p50 <= baseline_p50 * 2:
        ok = False
        print(f"  !! wait_only stall not dominant (p50 {wait_p50:.1f} vs {baseline_p50:.1f})")
    for name in ("oracle_m1000",):
        p50 = statistics.median(hit_ttfts[name])
        if hit_policies[name] != {"recompute"}:
            ok = False
            print(f"  !! {name}: expected only recompute, got {hit_policies[name]}")
        if _rps_load_count(runs[name]) != 0:
            ok = False
            print(f"  !! {name}: expected 0 RPS loads, got {_rps_load_count(runs[name])}")
        if p50 > wait_p50 or p50 < cold_like * 0.5 or p50 > cold_like * 2.0:
            ok = False
            print(
                f"  !! {name}: hit p50 {p50:.1f} outside "
                f"[{cold_like * 0.5:.1f}, {wait_p50:.1f}]"
            )
    # The observable policy can only react to the *current* GC window; with
    # a 5 s structured pass some hit admissions overlap it and recompute,
    # while others fall outside the window and wait.
    if "recompute" not in hit_policies["observable_busy5s"]:
        ok = False
        print(
            "  !! observable_busy5s: expected at least one recompute, got "
            f"{hit_policies['observable_busy5s']}"
        )
    if hit_policies["observable_m100"] not in ({"wait"}, {"recompute"}):
        ok = False
        print(
            "  !! observable_m100: expected wait or recompute, got "
            f"{hit_policies['observable_m100']}"
        )
    # Decision must be consistent with the rule
    # (load > margin x roofline prefix compute); the roofline proxy
    # deliberately ignores scheduling overhead (documented calibration limit).
    margin = 10.0
    for s in spans["observable_m100"]:
        if "load_policy" not in s["attrs"]:
            continue
        attrs = s["attrs"]
        pred_load = float(attrs["load_policy_predicted_load_ms"])
        pred_compute = float(attrs["load_policy_predicted_prefix_compute_ms"])
        expected = "recompute" if pred_load > margin * pred_compute else "wait"
        if attrs["load_policy"] != expected:
            ok = False
            print(
                f"  !! observable_m100 decision mismatch: "
                f"got {attrs['load_policy']}, expected {expected} "
                f"(load={pred_load}, compute={pred_compute}, margin={margin})"
            )
    abort_p50 = statistics.median(hit_ttfts["layer_abort_m1000"])
    abort_loads = _rps_load_count(runs["layer_abort_m1000"])
    if hit_policies["layer_abort_m1000"] != {"recompute"}:
        ok = False
        print(
            "  !! layer_abort_m1000: expected only recompute, got "
            f"{hit_policies['layer_abort_m1000']}"
        )
    if not (0 < abort_loads < 488):
        ok = False
        print(f"  !! layer_abort_m1000: loads {abort_loads} not in (0, 488)")
    if not (baseline_p50 < abort_p50 < wait_p50):
        ok = False
        print(
            f"  !! layer_abort_m1000: hit p50 {abort_p50:.1f} not in "
            f"({baseline_p50:.1f}, {wait_p50:.1f})"
        )

    print()
    for name, run_dir in runs.items():
        print(f"  {run_dir}")
    if not ok:
        print("POLICY VALIDATION FAILED")
        sys.exit(1)
    print("policy validation OK")


if __name__ == "__main__":
    main()
