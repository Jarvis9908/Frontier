#!/usr/bin/env python3
"""Build or execute the DeepSeek-V3 SSD/GDS/GC factorial experiment.

This harness intentionally labels runs as mechanism-only until compute/network
profiling and SSD GC distributions have been calibrated.  It never silently
turns theoretical peaks into measured latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance() -> dict[str, object]:
    """Capture enough source/runtime identity to audit generated results."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=REPO_ROOT, text=True
        ).splitlines()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
        status = ["git metadata unavailable"]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": bool(status),
        "git_status_short": status,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "invocation": [sys.executable, *sys.argv],
    }


@dataclass(frozen=True)
class StorageProfile:
    name: str
    read_gbps_per_gpu: float
    write_gbps_per_gpu: float
    gds: bool
    gc_trigger_write_gb: float
    gc_mu_ms: float
    gc_sigma: float


# Per-GPU-equivalent values for an 8-GPU node with four striped SSDs.
# A: (4 * 40/20 GB/s) / 8 GPUs = 20/10 GB/s per GPU.
# B: representative Micron 9550-class 14/10 GB/s drive gives 7/5 GB/s.
# GC values are hypotheses, not vendor specifications; sweep/calibrate them.
SSD_A = StorageProfile("ssd_a", 20.0, 10.0, True, 4.0, 1.0, 0.5)
SSD_B = StorageProfile("ssd_b", 7.0, 5.0, False, 1.0, 5.0, 1.5)


def scenarios() -> dict[str, StorageProfile]:
    """Factorial controls that separate media, GDS, and GC mitigation."""

    return {
        "a_native": SSD_A,
        "b_native": SSD_B,
        "a_no_gds": replace(SSD_A, name="ssd_a_no_gds", gds=False),
        "b_with_gds": replace(SSD_B, name="ssd_b_with_gds", gds=True),
        "a_with_b_gc": replace(
            SSD_A,
            name="ssd_a_with_b_gc",
            gc_trigger_write_gb=SSD_B.gc_trigger_write_gb,
            gc_mu_ms=SSD_B.gc_mu_ms,
            gc_sigma=SSD_B.gc_sigma,
        ),
        "b_with_a_gc": replace(
            SSD_B,
            name="ssd_b_with_a_gc",
            gc_trigger_write_gb=SSD_A.gc_trigger_write_gb,
            gc_mu_ms=SSD_A.gc_mu_ms,
            gc_sigma=SSD_A.gc_sigma,
        ),
        "a_no_gds_with_b_gc": replace(
            SSD_A,
            name="ssd_a_no_gds_with_b_gc",
            gds=False,
            gc_trigger_write_gb=SSD_B.gc_trigger_write_gb,
            gc_mu_ms=SSD_B.gc_mu_ms,
            gc_sigma=SSD_B.gc_sigma,
        ),
        "b_with_gds_with_a_gc": replace(
            SSD_B,
            name="ssd_b_with_gds_with_a_gc",
            gds=True,
            gc_trigger_write_gb=SSD_A.gc_trigger_write_gb,
            gc_mu_ms=SSD_A.gc_mu_ms,
            gc_sigma=SSD_A.gc_sigma,
        ),
    }


def bool_flag(prefix: str, enabled: bool) -> list[str]:
    return [prefix if enabled else f"--no-{prefix.removeprefix('--')}"]


def build_command(
    *,
    profile: StorageProfile,
    scenario_name: str,
    trace: Path,
    output_root: Path,
    seed: int,
    layerwise: bool,
    gc_enabled: bool,
    num_blocks: int,
    dummy_execution_ms: float,
    gc_trigger_scale: float = 1.0,
) -> list[str]:
    run_id = (
        f"{scenario_name}__gc{int(gc_enabled)}__lw{int(layerwise)}__seed{seed}"
    )
    cmd = [
        sys.executable,
        "-m",
        "frontier.main",
        "--simulation_mode",
        "online",
        "--sys_arch",
        "co-location",
        "--cc_backend_config_type",
        "analytical",
        "--cluster_config_num_replicas",
        "1",
        "--cluster_scheduler_config_type",
        "sticky_round_robin",
        "--replica_config_model_name",
        "deepseek-v3",
        "--replica_config_device",
        "theoretical_288g",
        "--replica_config_network_device",
        "theoretical_8gpu",
        "--replica_config_num_pipeline_stages",
        "1",
        "--replica_config_attn_tensor_parallel_size",
        "8",
        "--replica_config_attn_data_parallel_size",
        "8",
        "--replica_config_moe_tensor_parallel_size",
        "1",
        "--replica_config_moe_expert_parallel_size",
        "64",
        "--replica_config_total_expert_num",
        "256",
        "--replica_config_router_topk",
        "8",
        "--replica_scheduler_config_type",
        "vllm_v1",
        "--vllm_v1_scheduler_config_block_size",
        "16",
        "--vllm_v1_scheduler_config_num_blocks_mode",
        "explicit",
        "--vllm_v1_scheduler_config_num_blocks",
        str(num_blocks),
        "--vllm_v1_scheduler_config_max_tokens_in_batch",
        "32768",
        "--vllm_v1_scheduler_config_long_prefill_token_threshold",
        "4096",
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--request_generator_config_type",
        "trace_replay",
        "--trace_request_generator_config_trace_file",
        str(trace),
        "--trace_request_generator_config_max_tokens",
        "163840",
        "--multi_tier_storage_config_topology",
        "hbm_ssd",
        "--multi_tier_storage_config_blocks_per_chunk",
        "1",
        "--multi_tier_storage_config_kv_cache_dtype_size_bytes",
        "2",
        # 32 TiB per-GPU equivalent: (8 nodes * 4 drives * 64 TiB) / 64 GPUs.
        "--multi_tier_storage_config_ssd_capacity_gb",
        "32768",
        # One KV manager is instantiated per DP scheduler/node: four local
        # physical SSDs here, 8 DP groups * 4 = 32 drives cluster-wide.
        "--multi_tier_storage_config_ssd_num_devices",
        "4",
        "--multi_tier_storage_config_npu_shards_per_ssd",
        "2",
        "--multi_tier_storage_config_ssd_devices_per_dp_group",
        "4",
        "--multi_tier_storage_config_serialize_ssd_io",
        "--multi_tier_storage_config_dram_capacity_gb",
        "0",
        "--multi_tier_storage_config_host_link_bandwidth_gbps_override",
        "56",
        "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps",
        str(profile.read_gbps_per_gpu),
        "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps",
        str(profile.write_gbps_per_gpu),
        "--multi_tier_storage_config_ssd_direct_bandwidth_gbps",
        str(profile.read_gbps_per_gpu),
        "--multi_tier_storage_config_gc_trigger_write_gb",
        str(profile.gc_trigger_write_gb * gc_trigger_scale),
        "--multi_tier_storage_config_gc_lognormal_mu",
        str(math.log(profile.gc_mu_ms)),
        "--multi_tier_storage_config_gc_lognormal_sigma",
        str(profile.gc_sigma),
        "--multi_tier_storage_config_gc_random_seed",
        str(seed),
        "--multi_tier_storage_config_gc_service_policy_type",
        "full_block",
        "--multi_tier_storage_config_offload_prompt_only",
        "--multi_tier_storage_config_enable_layerwise_load"
        if layerwise
        else "--no-multi_tier_storage_config_enable_layerwise_load",
        "--multi_tier_storage_config_layerwise_num_layers_override",
        "61",
        # Placeholder sensitivity point. Replace with profiled per-layer prefill.
        "--multi_tier_storage_config_layerwise_per_layer_compute_ms",
        "1.0",
        "--multi_tier_storage_config_layerwise_overlap_efficiency",
        "0.8",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms",
        str(dummy_execution_ms),
        "--metrics_config_output_dir",
        str(output_root),
        "--metrics_config_run_id",
        run_id,
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
    ]
    cmd.extend(
        bool_flag("--multi_tier_storage_config_gds_enabled", profile.gds)
    )
    cmd.extend(
        bool_flag("--multi_tier_storage_config_enable_gc", gc_enabled)
    )
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trace",
        type=Path,
        default=REPO_ROOT / "examples/fixtures/quick_agent_trace.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "outputs/deepseek_v3_ssd_gc",
    )
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--num-blocks", type=int, default=56_000)
    parser.add_argument("--dummy-execution-ms", type=float, default=1.0)
    parser.add_argument(
        "--gc-modes",
        default="0,1",
        help="Comma-separated GC modes (0,1).",
    )
    parser.add_argument(
        "--layerwise-modes",
        default="0,1",
        help="Comma-separated layerwise modes (0,1).",
    )
    parser.add_argument(
        "--scenarios",
        default="",
        help="Comma-separated scenario subset. Empty runs all scenarios.",
    )
    parser.add_argument(
        "--gc-trigger-scale",
        type=float,
        default=1.0,
        help="Scale GC write thresholds for short calibration runs.",
    )
    parser.add_argument(
        "--gc-mu-ms-override",
        type=float,
        default=None,
        help=(
            "Override every selected profile's median GC stall. Useful for "
            "deterministic causal fault injection; not a calibrated input."
        ),
    )
    parser.add_argument(
        "--gc-sigma-override",
        type=float,
        default=None,
        help="Override every selected profile's lognormal GC sigma.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute commands. Default only writes/prints the manifest.",
    )
    parser.add_argument(
        "--allow-mechanism-only",
        action="store_true",
        help="Acknowledge that compute/network and GC inputs are uncalibrated.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    trace = args.trace.resolve()
    if not trace.exists():
        raise SystemExit(f"Trace does not exist: {trace}")
    if args.execute and not args.allow_mechanism_only:
        raise SystemExit(
            "--execute requires --allow-mechanism-only until compute/network "
            "profiles and SSD GC traces are calibrated"
        )

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    gc_modes = sorted(
        {bool(int(value)) for value in args.gc_modes.split(",") if value.strip()}
    )
    layerwise_modes = sorted(
        {
            bool(int(value))
            for value in args.layerwise_modes.split(",")
            if value.strip()
        }
    )
    if not gc_modes or not layerwise_modes:
        raise SystemExit("GC and layerwise mode lists must not be empty")
    if args.gc_trigger_scale <= 0:
        raise SystemExit("--gc-trigger-scale must be > 0")
    if args.gc_mu_ms_override is not None and args.gc_mu_ms_override <= 0:
        raise SystemExit("--gc-mu-ms-override must be > 0")
    if args.gc_sigma_override is not None and args.gc_sigma_override < 0:
        raise SystemExit("--gc-sigma-override must be >= 0")
    selected_names = {
        value.strip() for value in args.scenarios.split(",") if value.strip()
    }
    unknown = selected_names - set(scenarios())
    if unknown:
        raise SystemExit(f"Unknown scenarios: {sorted(unknown)}")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    topology_path = REPO_ROOT / "data/config/hardware/npu_8node_ssd_topology.json"
    model_config_path = REPO_ROOT / "data/config/models/deepseek-v3.json"
    entries: list[dict[str, object]] = []
    for scenario_name, profile in scenarios().items():
        if selected_names and scenario_name not in selected_names:
            continue
        if args.gc_mu_ms_override is not None:
            profile = replace(profile, gc_mu_ms=args.gc_mu_ms_override)
        if args.gc_sigma_override is not None:
            profile = replace(profile, gc_sigma=args.gc_sigma_override)
        for gc_enabled in gc_modes:
            for layerwise in layerwise_modes:
                for seed in seeds:
                    cmd = build_command(
                        profile=profile,
                        scenario_name=scenario_name,
                        trace=trace,
                        output_root=output_root,
                        seed=seed,
                        layerwise=layerwise,
                        gc_enabled=gc_enabled,
                        num_blocks=args.num_blocks,
                        dummy_execution_ms=args.dummy_execution_ms,
                        gc_trigger_scale=args.gc_trigger_scale,
                    )
                    entries.append(
                        {
                            "scenario": scenario_name,
                            "storage_profile": profile.__dict__,
                            "gc_enabled": gc_enabled,
                            "layerwise": layerwise,
                            "seed": seed,
                            "command": cmd,
                        }
                    )

    manifest = {
        "status": "mechanism-only-uncalibrated",
        "provenance": provenance(),
        "inputs": {
            "trace": {
                "path": str(trace),
                "sha256": file_sha256(trace),
            },
            "topology": {
                "path": str(topology_path),
                "sha256": file_sha256(topology_path),
            },
            "model_config": {
                "path": str(model_config_path),
                "sha256": file_sha256(model_config_path),
            },
        },
        "parameters": {
            "seeds": seeds,
            "num_blocks": args.num_blocks,
            "dummy_execution_ms": args.dummy_execution_ms,
            "gc_modes": [int(value) for value in gc_modes],
            "layerwise_modes": [int(value) for value in layerwise_modes],
            "selected_scenarios": sorted(selected_names),
            "gc_mu_ms_override": args.gc_mu_ms_override,
            "gc_sigma_override": args.gc_sigma_override,
        },
        "gc_trigger_scale": args.gc_trigger_scale,
        "parallelism": {
            "pp": 1,
            "attn_tp": 8,
            "attn_dp": 8,
            "moe_tp": 1,
            "moe_ep": 64,
        },
        "topology": {
            "source": str(
                REPO_ROOT / "data/config/hardware/npu_8node_ssd_topology.json"
            ),
            "nodes": 8,
            "gpus_per_node": 8,
            "cpus_per_node": 2,
            "ssds_per_node": 4,
            "lane_rate_gbit_s": 112,
            "lanes_per_gpu": 60,
            "gpu_peer_link_lanes": 4,
            "gpu_peer_link_gbyte_s": 56,
            "inter_node_injection_gbyte_s": 56,
            "switch_assumption": "nonblocking until measured otherwise",
            "numa_domains_per_node": 2,
            "numa_mapping": {
                "cpu0": ["npu0", "npu1", "npu2", "npu3"],
                "cpu1": ["npu4", "npu5", "npu6", "npu7"],
            },
            "ssd_to_npu_mapping": {
                "ssd0": ["npu0", "npu1"],
                "ssd1": ["npu2", "npu3"],
                "ssd2": ["npu4", "npu5"],
                "ssd3": ["npu6", "npu7"],
            },
            "ssd_a_path": "two exclusive x4 GDS links per SSD, one per served NPU",
            "ssd_b_path": "SSD to local CPU/DRAM to NPU",
        },
        "warnings": [
            "Dummy execution time is not a prediction from theoretical FLOPS.",
            "Analytical communication backend is not calibrated to the target fabric.",
            "GC trigger and lognormal parameters are hypotheses pending SSD traces.",
            "Each DP scheduler models four local independent SSDs; eight DP groups give 32 cluster-wide.",
        ],
        "runs": entries,
    }
    manifest_path = output_root / "command_manifest.json"
    def write_manifest() -> None:
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    write_manifest()
    print(f"Wrote {len(entries)} runs to {manifest_path}")

    if not args.execute:
        print("Dry run only. Pass --execute --allow-mechanism-only to launch.")
        return 0

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "WANDB_DISABLED": "true",
        "VIDUR_DISABLE_WANDB": "1",
    }
    for index, entry in enumerate(entries, start=1):
        print(
            f"[{index}/{len(entries)}] {entry['scenario']} "
            f"gc={entry['gc_enabled']} lw={entry['layerwise']} seed={entry['seed']}",
            flush=True,
        )
        completed = subprocess.run(
            entry["command"],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"run failed (rc={completed.returncode}):\n"
                f"{completed.stderr[-4000:]}"
            )
    artifact_paths = sorted(
        path
        for pattern in ("request_metrics.csv", "system_metrics.json")
        for path in output_root.rglob(pattern)
    )
    manifest["execution"] = {
        "executed": True,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_runs": len(entries),
        "artifacts": [
            {
                "path": str(path.relative_to(output_root)),
                "sha256": file_sha256(path),
            }
            for path in artifact_paths
        ],
    }
    write_manifest()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
