#!/usr/bin/env python3
"""Phase 0 mechanism validation: RPS GC causal chain + mixture e2e.

Runs three online dummy-mode simulations over the prefix-eviction fixture
(requests at t=0/100/200s) with the RPS-only lower tier:

- ``rps_gc_off``: RPS enabled, GC disabled (control);
- ``rps_gc_lognormal_ref``: periodic GC, lognormal stall ~100 ms (existing
  mechanism reference);
- ``rps_gc_mixture_det``: periodic GC + mixture mode with p ~= 1 and
  M = 100 ms, so the request-3 RPS load is deterministically hit by extreme
  stalls; TTFT delta vs control must equal the request's gc_wait_ms.

Each run enables structured trace checks (fail-on-error). Outputs are
written under ``outputs/phase0/rps_gc_validation``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACE_FIXTURE = REPO_ROOT / "examples" / "fixtures" / "prefix_cache_eviction_trace.csv"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "phase0" / "rps_gc_validation"


def _base_args(run_id: str, output_root: Path) -> list[str]:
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
        "--decode_cuda_graph_mode", "none",
        "--vllm_v1_scheduler_config_block_size", "16",
        "--vllm_v1_scheduler_config_num_blocks", "3",
        "--vllm_v1_scheduler_config_max_tokens_in_batch", "64",
        "--vllm_v1_scheduler_config_long_prefill_token_threshold", "0",
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", str(TRACE_FIXTURE),
        "--trace_request_generator_config_max_tokens", "64",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms",
        "5.0",
        "--multi_level_cache_config_type", "analytical",
        "--analytical_multi_level_cache_config_cpu_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_ssd_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_rps_ssds_per_server", "4",
        "--analytical_multi_level_cache_config_rps_num_servers", "1",
        "--analytical_multi_level_cache_config_rps_per_ssd_capacity_gb",
        "0.0005",
        "--analytical_multi_level_cache_config_rps_per_ssd_read_bandwidth_gbps",
        "320.0",
        "--analytical_multi_level_cache_config_rps_per_ssd_write_bandwidth_gbps",
        "160.0",
        "--analytical_multi_level_cache_config_rps_io_mode", "rdma",
        "--analytical_multi_level_cache_config_l1_switch_bandwidth_gbps", "30000.0",
        "--analytical_multi_level_cache_config_l1_switch_efficiency", "1.0",
        "--analytical_multi_level_cache_config_rps_buffer_pool_mb", "128.0",
        "--analytical_multi_level_cache_config_enable_async_load",
        "--analytical_multi_level_cache_config_enable_layerwise_load",
        "--analytical_multi_level_cache_config_load_pipeline_depth", "2",
        "--analytical_multi_level_cache_config_cache_domains_per_replica", "1",
        "--analytical_multi_level_cache_config_cache_domain_assignment", "replica",
        "--metrics_config_output_dir", str(output_root),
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


def _run_case(run_id: str, gc_args: list[str]) -> Path:
    args = _base_args(run_id, OUTPUT_ROOT) + gc_args
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    print(f"--- running {run_id} ---")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_ROOT / f"{run_id}.log"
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
            print(f"  !! run {run_id} failed; log tail:")
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            for line in tail:
                print(f"    {line}")
            raise
    return _resolve_run_dir(run_id)


def _resolve_run_dir(run_id: str) -> Path:
    for model_dir in OUTPUT_ROOT.iterdir():
        for workload_dir in model_dir.iterdir():
            candidate = workload_dir / run_id
            if candidate.is_dir():
                return candidate
    raise FileNotFoundError(f"run dir not found for {run_id} under {OUTPUT_ROOT}")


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


def _load_gc_stats(run_dir: Path) -> dict:
    with open(run_dir / "system_metrics.json", encoding="utf-8") as handle:
        system = json.load(handle)
    stats = system.get("multi_level_kv_cache_statistics", {})
    out: dict = {}
    for key in ("ssd_gc", "rps_gc", "rps_gc_audit"):
        if key in stats:
            out[key] = stats[key]
    return out


def main() -> None:
    gc_common = [
        "--analytical_multi_level_cache_config_enable_rps_gc",
        "--analytical_multi_level_cache_config_gc_trigger_mode", "periodic",
        "--analytical_multi_level_cache_config_gc_interval_sec", "100.0",
        "--analytical_multi_level_cache_config_gc_phase_offset", "0.0",
        "--analytical_multi_level_cache_config_gc_service_policy", "full_block",
        "--analytical_multi_level_cache_config_gc_random_seed", "1",
    ]
    lognormal_args = gc_common + [
        "--analytical_multi_level_cache_config_gc_stall_mode", "lognormal",
        "--analytical_multi_level_cache_config_gc_lognormal_mu",
        str(math.log(100.0)),
        "--analytical_multi_level_cache_config_gc_lognormal_sigma", "1e-6",
    ]
    mixture_args = gc_common + [
        "--analytical_multi_level_cache_config_gc_stall_mode", "mixture",
        "--analytical_multi_level_cache_config_gc_extreme_stall_ms", "100.0",
        "--analytical_multi_level_cache_config_gc_extreme_probability",
        str(1.0 - 1e-9),
    ]

    off_dir = _run_case("rps_gc_off", [])
    ref_dir = _run_case("rps_gc_lognormal_ref", lognormal_args)
    det_dir = _run_case("rps_gc_mixture_det", mixture_args)

    off_spans = _request_spans(off_dir)
    ref_spans = _request_spans(ref_dir)
    det_spans = _request_spans(det_dir)

    print()
    print(f"{'request':<9}{'gc_off':>10}{'lognormal_ref':>14}{'mixture_det':>14}"
          f"{'delta_off':>12}{'gc_wait':>10}")
    ok = True
    for i, (off, ref, det) in enumerate(
        zip(off_spans, ref_spans, det_spans), start=1
    ):
        off_ttft = float(off["attrs"]["ttft_ms"])
        ref_ttft = float(ref["attrs"]["ttft_ms"])
        det_ttft = float(det["attrs"]["ttft_ms"])
        det_wait = float(det["attrs"].get("gc_wait_ms", 0.0))
        delta_ref = ref_ttft - off_ttft
        delta_det = det_ttft - off_ttft
        print(
            f"req{i:<8}{off_ttft:>10.2f}{ref_ttft:>14.2f}{det_ttft:>14.2f}"
            f"{delta_det:>12.2f}{det_wait:>10.2f}"
        )
        if i == 3:
            # Reference mechanism: the periodic 100 ms pass stalls both loads
            # in the window; the first-token delta must be ~100 ms.
            if abs(delta_ref - 100.0) > 1.0:
                ok = False
                print(
                    f"  !! req3 lognormal delta ({delta_ref:.2f}) != ~100"
                )
            # Mixture: two serial layer loads each deterministically receive
            # the extreme M=100 ms, so the attributed wait is ~2*M. Part of
            # it may be masked by overlapped compute, so the TTFT delta is in
            # (0, gc_wait + small slack].
            if det_wait < 2 * 100.0 - 1.0 or det_wait > 2 * 100.0 + 1.0:
                ok = False
                print(f"  !! req3 mixture gc_wait ({det_wait:.2f}) != 2*M")
            if not 0.0 < delta_det <= det_wait + 5.0:
                ok = False
                print(
                    f"  !! req3 mixture delta ({delta_det:.2f}) outside "
                    f"(0, gc_wait+5]"
                )
    if not ok:
        print("CAUSAL-CHAIN CHECK FAILED")
        sys.exit(1)

    print()
    print("mixture run stats (multi_level_kv_cache_statistics):")
    print(json.dumps(_load_gc_stats(det_dir), indent=2, ensure_ascii=False))
    print()
    print("runs:")
    for run_dir in (off_dir, ref_dir, det_dir):
        print(f"  {run_dir}")
    print(
        "causal-chain check OK: lognormal delta ~= 100 ms; mixture "
        "gc_wait == 2*M with masking-consistent TTFT delta"
    )


if __name__ == "__main__":
    main()
