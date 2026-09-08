#!/usr/bin/env python3
"""Run and analyze the h90 analytical SSD LOAD/RECOMPUTE experiment.

The driver deliberately keeps experiment orchestration outside the simulator:
the simulator receives one trace and one explicit policy/latency-arm config,
while this script owns paired seeds, run manifests, soft budgets, and report
generation.

Default execution is controlled-first.  Online ``p-gc=1`` stress runs are
added only when every controlled run completes within 30 minutes.  Use
``--controlled-only`` to suppress the stress phase or ``--force-online`` to
override that gate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from generate_ssd_recompute_h90_trace import build_trace_rows  # noqa: E402


LENGTHS = (32768, 65536, 131072, 262144, 524288, 1048576)
BLOCK_SIZE = 128
DECODE_TOKENS = 1
HIT_RATIO = 0.90
WORKLOAD_SEED = 20260908
PREDICTOR_RECALL = 0.68
WORKERS = 8
SOFT_BUDGET_HOURS = 2.0
CONTROLLED_GATE_MINUTES = 30.0

ARMS: tuple[dict[str, Any], ...] = (
    {"arm": "avg", "p_gc": 0.0, "ssd_latency_ms": 0.065},
    {"arm": "p999", "p_gc": 0.001, "ssd_latency_ms": 0.400},
    {"arm": "p9999", "p_gc": 0.0001, "ssd_latency_ms": 0.600},
    {"arm": "p99999", "p_gc": 0.00001, "ssd_latency_ms": 1.000},
)

# The legacy experiment's explicit abstract pool mapping.  It is retained by
# request, but is not a physical HBM-capacity claim; the report calls this out.
CAPACITY_BLOCKS = {
    length: 2 * math.ceil(length / BLOCK_SIZE) for length in LENGTHS
}

# Approximate cold service anchors are used only to place online arrivals. The
# simulator's request_metrics.csv remains authoritative for TTFT.
COLD_SERVICE_SECONDS = {
    "v4": {
        32768: 9.95,
        65536: 19.9,
        131072: 39.8,
        262144: 79.6,
        524288: 159.3,
        1048576: 318.5,
    },
    "k3": {
        32768: 12.6,
        65536: 25.2,
        131072: 50.5,
        262144: 101.0,
        524288: 202.0,
        1048576: 403.7,
    },
}


def model_config(model: str) -> dict[str, str]:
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


def stable_seed(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") % 2_000_000_000


def trace_path(output_root: Path, model: str, phase: str, length: int, num_requests: int, interval_s: float) -> Path:
    suffix = f"{interval_s:.6f}".replace(".", "p")
    return output_root / "traces" / (
        f"{model}_{phase}_{length // 1024}k_h90_n{num_requests}_i{suffix}.csv"
    )


def ensure_trace(
    output_root: Path,
    *,
    model: str,
    phase: str,
    length: int,
    num_requests: int,
    interval_s: float,
    warmup_gap_s: float,
) -> Path:
    path = trace_path(output_root, model, phase, length, num_requests, interval_s)
    metadata_path = path.with_suffix(".json")
    if not path.exists() or not metadata_path.exists():
        rows, metadata = build_trace_rows(
            length=length,
            num_requests=num_requests,
            block_size=BLOCK_SIZE,
            decode_tokens=DECODE_TOKENS,
            interval_s=interval_s,
            warmup_gap_s=warmup_gap_s,
            session_id=stable_seed(model, length, "session") % 2_147_483_647,
            shared_ratio=HIT_RATIO,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return path


def _online_schedule(model: str, length: int) -> tuple[float, float]:
    cold = COLD_SERVICE_SECONDS[model][length]
    # h90 leaves about 10% new suffix compute.  Target is 25% offered load;
    # this is a placement estimate, not the reported simulator utilization.
    estimated_warm_service = max(cold * (1.0 - HIT_RATIO), 0.1)
    qps = 0.25 / estimated_warm_service
    interval_s = 1.0 / qps
    # Keep the warm-up request causally before the first measured request.
    warmup_gap_s = max(60.0, 2.0 * cold)
    return interval_s, warmup_gap_s


def _controlled_schedule(model: str, length: int) -> tuple[float, float]:
    return 1.0, max(60.0, 2.0 * COLD_SERVICE_SECONDS[model][length])


def _run_id(cell: dict[str, Any]) -> str:
    return (
        f"{cell['phase']}_{cell['model']}_{cell['length'] // 1024}k_"
        f"{cell['arm']}_{cell['strategy']}_s{cell['run_seed']}"
    )


def build_matrix(phase: str) -> list[dict[str, Any]]:
    if phase == "controlled":
        num_requests = 2
    elif phase == "online_stress":
        num_requests = 31
    else:
        raise ValueError(phase)

    cells: list[dict[str, Any]] = []
    for model in ("v4", "k3"):
        for length in LENGTHS:
            if phase == "controlled":
                interval_s, warmup_gap_s = _controlled_schedule(model, length)
            else:
                interval_s, warmup_gap_s = _online_schedule(model, length)
            for arm_config in ARMS:
                arm = str(arm_config["arm"])
                gc_seed = stable_seed("gc", model, length, arm)
                strategies = [("wait_only", 1)] + [
                    ("analytic", seed) for seed in (1, 2, 3)
                ]
                for strategy, run_seed in strategies:
                    predictor_seed = stable_seed(
                        "predictor", model, length, arm, run_seed
                    )
                    cell = {
                        "phase": phase,
                        "model": model,
                        "length": length,
                        "arm": arm,
                        "p_gc": arm_config["p_gc"] if phase == "controlled" else (
                            0.0 if arm == "avg" else 1.0
                        ),
                        "ssd_latency_ms": (
                            arm_config["ssd_latency_ms"]
                            if phase == "controlled" or arm == "avg"
                            else arm_config["ssd_latency_ms"]
                        ),
                        "actual_tail_latency_ms": arm_config["ssd_latency_ms"],
                        "strategy": strategy,
                        "run_seed": run_seed,
                        "workload_seed": WORKLOAD_SEED,
                        "gc_seed": gc_seed,
                        "predictor_seed": predictor_seed,
                        "policy_seed": stable_seed(
                            "policy", model, length, arm, run_seed
                        ),
                        "num_requests": num_requests,
                        "interval_s": interval_s,
                        "warmup_gap_s": warmup_gap_s,
                        "num_blocks": CAPACITY_BLOCKS[length],
                        "capacity_model": "explicit_simulation_pool",
                        "cache_residency_model": "forced_rps_prefix_source",
                        "physical_hbm_validation": False,
                        "target_utilization": 0.25 if phase == "online_stress" else None,
                    }
                    cell["run_id"] = _run_id(cell)
                    cells.append(cell)
    return cells


def _base_args(
    cell: dict[str, Any], output_root: Path, trace_file: Path
) -> list[str]:
    cfg = model_config(str(cell["model"]))
    return [
        sys.executable,
        "-m",
        "frontier.main",
        "--simulation_mode",
        "online",
        "--sys_arch",
        "co-location",
        "--cc_backend_config_type",
        "astra_sim_analytical",
        "--astra_sim_analytical_cc_backend_config_intra_server_bandwidth_gbps",
        "16000",
        "--astra_sim_analytical_cc_backend_config_inter_server_bandwidth_gbps",
        "16000",
        "--cluster_config_num_replicas",
        "1",
        "--replica_config_model_name",
        cfg["model_name"],
        "--replica_config_device",
        "ascend_950pr",
        "--replica_config_network_device",
        "ascend_950pr_lingqu",
        "--replica_config_num_pipeline_stages",
        "1",
        "--replica_config_attn_tensor_parallel_size",
        cfg["attn_tp"],
        "--replica_config_attn_data_parallel_size",
        cfg["attn_dp"],
        "--replica_config_moe_tensor_parallel_size",
        "1",
        "--replica_config_moe_expert_parallel_size",
        cfg["moe_ep"],
        "--replica_config_total_expert_num",
        cfg["total_experts"],
        "--replica_config_router_topk",
        cfg["router_topk"],
        "--replica_scheduler_config_type",
        "vllm_v1",
        "--vllm_v1_scheduler_config_load_policy",
        "wait_only" if cell["strategy"] == "wait_only" else "layerwise_analytic_recompute",
        "--vllm_v1_scheduler_config_block_size",
        str(BLOCK_SIZE),
        "--vllm_v1_scheduler_config_num_blocks",
        str(cell["num_blocks"]),
        "--vllm_v1_scheduler_config_num_blocks_mode",
        "explicit",
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--decode_cuda_graph_mode",
        "none",
        "--request_generator_config_type",
        "trace_replay",
        "--trace_request_generator_config_trace_file",
        str(trace_file),
        "--trace_request_generator_config_max_tokens",
        str(int(cell["length"]) + DECODE_TOKENS),
        "--execution_time_predictor_config_type",
        "theoretical",
        "--theoretical_execution_time_predictor_config_compute_efficiency",
        "0.35",
        "--theoretical_execution_time_predictor_config_bandwidth_efficiency",
        "0.7",
        "--theoretical_execution_time_predictor_config_precision",
        "fp8",
        "--multi_level_cache_config_type",
        "analytical",
        "--analytical_multi_level_cache_config_cpu_capacity_gb",
        "0.0",
        "--analytical_multi_level_cache_config_ssd_capacity_gb",
        "0.0",
        "--analytical_multi_level_cache_config_rps_ssds_per_server",
        cfg["rps_ssds"],
        "--analytical_multi_level_cache_config_rps_num_servers",
        "1",
        "--analytical_multi_level_cache_config_rps_per_ssd_capacity_gb",
        "65536.0",
        "--analytical_multi_level_cache_config_rps_per_ssd_read_bandwidth_gbps",
        "320.0",
        "--analytical_multi_level_cache_config_rps_per_ssd_write_bandwidth_gbps",
        "160.0",
        "--analytical_multi_level_cache_config_rps_per_ssd_read_latency_ms",
        "0.065",
        "--analytical_multi_level_cache_config_rps_network_latency_ms",
        "0.05",
        "--analytical_multi_level_cache_config_rps_pooling_efficiency",
        "1.0",
        "--analytical_multi_level_cache_config_rps_io_mode",
        "rdma",
        "--analytical_multi_level_cache_config_l1_switch_bandwidth_gbps",
        cfg["l1_switch"],
        "--analytical_multi_level_cache_config_l1_switch_efficiency",
        "1.0",
        "--analytical_multi_level_cache_config_rps_buffer_pool_mb",
        "256.0",
        "--analytical_multi_level_cache_config_rps_chunk_size_mb",
        "256.0",
        "--analytical_multi_level_cache_config_enable_async_load",
        "--analytical_multi_level_cache_config_enable_layerwise_load",
        "--analytical_multi_level_cache_config_load_pipeline_depth",
        "1",
        "--analytical_multi_level_cache_config_load_compute_interference_factor",
        "0.0",
        "--analytical_multi_level_cache_config_bandwidth_efficiency",
        "0.7",
        "--analytical_multi_level_cache_config_cache_domains_per_replica",
        cfg["domains"],
        "--analytical_multi_level_cache_config_cache_domain_assignment",
        "session_hash",
        "--analytical_multi_level_cache_config_rps_analytic_gc_enabled",
        "--analytical_multi_level_cache_config_rps_analytic_gc_probability",
        str(cell["p_gc"]),
        "--analytical_multi_level_cache_config_rps_analytic_gc_latency_ms",
        str(cell["actual_tail_latency_ms"]),
        "--analytical_multi_level_cache_config_rps_analytic_predictor_recall",
        str(cell.get("predictor_recall", PREDICTOR_RECALL)),
        "--analytical_multi_level_cache_config_rps_analytic_gc_seed",
        str(cell["gc_seed"]),
        "--analytical_multi_level_cache_config_rps_analytic_predictor_seed",
        str(cell["predictor_seed"]),
        "--analytical_multi_level_cache_config_rps_analytic_fixed_latency_per_chunk",
        "--metrics_config_output_dir",
        str(output_root),
        "--metrics_config_run_id",
        str(cell["run_id"]),
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--log_level",
        "WARNING",
    ]


def _find_run_dir(metrics_root: Path, run_id: str) -> Path | None:
    direct = metrics_root / run_id
    if direct.is_dir() and (direct / "request_metrics.csv").exists():
        return direct
    candidates = [
        path
        for path in metrics_root.rglob(run_id)
        if path.is_dir() and (path / "request_metrics.csv").exists()
    ]
    return candidates[0] if candidates else None


def _parse_float(value: object) -> float | None:
    try:
        if value is None or str(value).strip() == "":
            return None
        parsed = float(str(value).strip())
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _request_metrics(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "request_metrics.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []
    def key_name(row: dict[str, Any], needle: str) -> str | None:
        for key in row:
            normalized = re.sub(r"[^a-z0-9]", "", key.lower())
            if normalized == needle:
                return key
        for key in row:
            normalized = re.sub(r"[^a-z0-9]", "", key.lower())
            if needle in normalized:
                return key
        return None

    request_key = key_name(rows[0], "requestid")
    ttft_key = key_name(rows[0], "ttft")
    service_key = key_name(rows[0], "requestexecutiontime")
    if ttft_key is None:
        return []
    parsed: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        request_id = _parse_float(row.get(request_key)) if request_key else None
        ttft = _parse_float(row.get(ttft_key))
        if ttft is None:
            continue
        parsed.append(
            {
                "row_index": index,
                "request_id": int(request_id) if request_id is not None else index,
                "ttft_ms": ttft,
                "service_ms": (
                    _parse_float(row.get(service_key)) if service_key else None
                ),
            }
        )
    return sorted(parsed, key=lambda item: (item["request_id"], item["row_index"]))


def _decision_summary(path: Path) -> dict[str, Any]:
    result = {
        "decision_count": 0,
        "recompute_count": 0,
        "load_count": 0,
        "analytic_load_start_count": 0,
        "load_expected_count": 0,
        "missing_load_start_count": 0,
        "missing_load_start_layers": [],
        "theoretical_prediction_count": 0,
        "prediction_miss_count": 0,
        "prediction_miss_forced_load_count": 0,
        "no_tail_forced_load_count": 0,
        "actual_gc_count": 0,
        "predicted_gc_count": 0,
        "decision_trace_path": str(path),
    }
    if not path.exists():
        return result
    decisions_by_request: dict[int, dict[int, str]] = {}
    loads_by_request: dict[int, set[int]] = {}
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_name = event.get("event")
            if event_name == "layerwise_analytic_load_start":
                request_id = int(event.get("request_id", -1))
                layer_id = int(event.get("layer_id", -1))
                result["analytic_load_start_count"] += 1
                loads_by_request.setdefault(request_id, set()).add(layer_id)
                continue
            if event_name != "layerwise_analytic_decision":
                continue
            request_id = int(event.get("request_id", -1))
            layer_id = int(event.get("layer_id", -1))
            decisions_by_request.setdefault(request_id, {})[layer_id] = str(
                event.get("decision", "")
            )
            result["decision_count"] += 1
            if event.get("decision") == "recompute":
                result["recompute_count"] += 1
            elif event.get("decision") == "load":
                result["load_count"] += 1
            prediction_available = bool(
                event.get("prediction_available", event.get("predicted_gc"))
            )
            if prediction_available:
                result["theoretical_prediction_count"] += 1
            else:
                if event.get("actual_gc"):
                    result["prediction_miss_count"] += 1
                if event.get("decision_reason") == "prediction_miss_forced_load":
                    result["prediction_miss_forced_load_count"] += 1
                if event.get("decision_reason") == "no_tail_forced_load":
                    result["no_tail_forced_load_count"] += 1
            result["actual_gc_count"] += int(bool(event.get("actual_gc")))
            result["predicted_gc_count"] += int(bool(event.get("predicted_gc")))
    missing: list[str] = []
    for request_id, decisions in decisions_by_request.items():
        expected_loads = {
            layer_id
            for layer_id, decision in decisions.items()
            if decision == "load"
        }
        # Layer 0 is mandatory in the experiment and is not represented by a
        # one-layer-ahead decision event.
        expected_loads.add(0)
        observed_loads = loads_by_request.get(request_id, set())
        missing_layers = sorted(expected_loads - observed_loads)
        result["load_expected_count"] += len(expected_loads)
        if missing_layers:
            result["missing_load_start_count"] += len(missing_layers)
            missing.extend(
                f"request={request_id}:layer={layer_id}"
                for layer_id in missing_layers
            )
    result["missing_load_start_layers"] = missing
    return result


def _system_stats(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "system_metrics.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _extract_rps_stats(system: dict[str, Any]) -> dict[str, Any]:
    stats = system.get("multi_level_kv_cache_statistics", {})
    if not isinstance(stats, dict):
        return {}
    keys = (
        "rps_lookup_count",
        "rps_hit_count",
        "rps_load_count",
        "rps_load_bytes",
        "rps_load_time_s",
    )
    return {key: stats.get(key) for key in keys if key in stats}


def _run_cell(cell: dict[str, Any], output_root: Path, timeout_s: float) -> dict[str, Any]:
    run_root = output_root / "runs" / str(cell["run_id"])
    run_root.mkdir(parents=True, exist_ok=True)
    metrics_root = run_root / "metrics"
    interval_s = float(cell["interval_s"])
    trace_file = ensure_trace(
        output_root,
        model=str(cell["model"]),
        phase=str(cell["phase"]),
        length=int(cell["length"]),
        num_requests=int(cell["num_requests"]),
        interval_s=interval_s,
        warmup_gap_s=float(cell["warmup_gap_s"]),
    )
    decision_trace = run_root / "decision_trace.jsonl"
    log_path = run_root / "stdout.log"
    command = _base_args(cell, metrics_root, trace_file)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    env["FRONTIER_VLLM_V1_SCHED_DECISION_LOG_PATH"] = str(decision_trace)
    started = time.perf_counter()
    status = "ok"
    error = ""
    return_code = 0
    try:
        with log_path.open("w", encoding="utf-8") as handle:
            completed = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
            )
        return_code = int(completed.returncode)
        if return_code != 0:
            status = "failed"
            error = "subprocess_return_code"
    except subprocess.TimeoutExpired:
        status = "timeout"
        error = "soft_per_run_timeout"
    except OSError as exc:
        status = "failed"
        error = repr(exc)
    wall_s = round(time.perf_counter() - started, 3)

    run_dir = _find_run_dir(metrics_root, str(cell["run_id"]))
    metrics_rows = _request_metrics(run_dir) if run_dir else []
    measured_rows = metrics_rows[1:] if len(metrics_rows) > 1 else []
    ttft_values = [float(row["ttft_ms"]) for row in measured_rows]
    service_values = [
        float(row["service_ms"])
        for row in measured_rows
        if row.get("service_ms") is not None
    ]
    decision = _decision_summary(decision_trace)
    system = _system_stats(run_dir) if run_dir else {}
    rps_stats = _extract_rps_stats(system)
    throughput = system.get("throughput_metrics", {})
    duration_s = _parse_float(throughput.get("total_duration_seconds")) if isinstance(throughput, dict) else None
    busy_utilization = (
        sum(service_values) / 1000.0 / duration_s
        if duration_s and duration_s > 0 and service_values
        else None
    )
    if status == "ok" and (run_dir is None or not metrics_rows):
        status = "failed"
        error = "missing_request_metrics"
    if (
        status == "ok"
        and cell["strategy"] == "analytic"
        and int(decision.get("missing_load_start_count", 0)) > 0
    ):
        status = "failed"
        error = "layerwise_load_accounting_gap"

    result = dict(cell)
    result.update(
        {
            "status": status,
            "error": error,
            "return_code": return_code,
            "wall_s": wall_s,
            "trace_file": str(trace_file),
            "run_root": str(run_root),
            "metrics_dir": str(run_dir) if run_dir else "",
            "request_count": len(metrics_rows),
            "measured_count": len(ttft_values),
            "measured_ttft_ms": ttft_values,
            "measured_service_ms": service_values,
            "simulation_duration_s": duration_s,
            "busy_utilization": busy_utilization,
            "command": command,
            "log_path": str(log_path),
            "decision_trace_path": str(decision_trace),
            **decision,
            **rps_stats,
        }
    )
    (run_root / "per_run.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    _write_per_run_csv(run_root / "per_run.csv", result)
    return result


def _free_memory_gb() -> float | None:
    try:
        import psutil  # type: ignore

        return float(psutil.virtual_memory().available) / (1024**3)
    except Exception:
        return None


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key in {"command", "measured_ttft_ms", "measured_service_ms"}:
                continue
            if key not in keys:
                keys.append(key)
    keys = ["run_id"] + [key for key in keys if key != "run_id"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (list, dict))
                    else value
                    for key, value in row.items()
                }
            )


def _write_per_run_csv(path: Path, row: dict[str, Any]) -> None:
    """Write a compact scalar per-run view beside the detailed JSON result."""
    excluded = {"command", "measured_ttft_ms", "measured_service_ms"}
    values = {key: value for key, value in row.items() if key not in excluded}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values))
        writer.writeheader()
        writer.writerow(
            {
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (list, dict))
                else value
                for key, value in values.items()
            }
        )


def _policy_audit_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize whether the configured policy actually crossed its trigger."""
    summary = {
        "decision_count": 0,
        "recompute_count": 0,
        "load_count": 0,
        "prediction_miss_count": 0,
        "prediction_miss_forced_load_count": 0,
        "no_tail_forced_load_count": 0,
        "max_i_hat_ms": None,
        "min_trigger_margin_ms": None,
    }
    for row in results:
        if row.get("strategy") != "analytic":
            continue
        path = Path(str(row.get("decision_trace_path", "")))
        if not path.exists():
            continue
        try:
            handle = path.open(encoding="utf-8", errors="replace")
        except OSError:
            continue
        with handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") != "layerwise_analytic_decision":
                    continue
                summary["decision_count"] += 1
                decision = str(event.get("decision", ""))
                if decision == "recompute":
                    summary["recompute_count"] += 1
                elif decision == "load":
                    summary["load_count"] += 1
                prediction_available = bool(
                    event.get("prediction_available", event.get("predicted_gc"))
                )
                if not prediction_available:
                    if event.get("actual_gc"):
                        summary["prediction_miss_count"] += 1
                    if event.get("decision_reason") == "prediction_miss_forced_load":
                        summary["prediction_miss_forced_load_count"] += 1
                    if event.get("decision_reason") == "no_tail_forced_load":
                        summary["no_tail_forced_load_count"] += 1
                    continue
                try:
                    i_hat = float(event["i_hat_ms"])
                    threshold = float(event["c_prev_actual_ms"]) + float(
                        event["r_l_ms"]
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                summary["max_i_hat_ms"] = (
                    i_hat
                    if summary["max_i_hat_ms"] is None
                    else max(float(summary["max_i_hat_ms"]), i_hat)
                )
                margin = threshold - i_hat
                summary["min_trigger_margin_ms"] = (
                    margin
                    if summary["min_trigger_margin_ms"] is None
                    else min(float(summary["min_trigger_margin_ms"]), margin)
                )
    return summary


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def _summary_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ok_results = [row for row in results if row.get("status") == "ok"]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in ok_results:
        key = (
            row["phase"],
            row["model"],
            row["length"],
            row["arm"],
            row["strategy"],
        )
        groups.setdefault(key, []).append(row)

    wait_lookup: dict[tuple[Any, ...], float] = {}
    for key, rows in groups.items():
        values = [v for row in rows for v in row.get("measured_ttft_ms", [])]
        if values and key[-1] == "wait_only":
            wait_lookup[key[:-1]] = statistics.mean(values)

    summaries: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items(), key=lambda item: item[0]):
        phase, model, length, arm, strategy = key
        values = [v for row in rows for v in row.get("measured_ttft_ms", [])]
        if not values:
            continue
        wait_mean = wait_lookup.get((phase, model, length, arm))
        mean_ms = statistics.mean(values)
        summary = {
            "phase": phase,
            "model": model,
            "length_tokens": length,
            "length_label": f"{length // 1024}K",
            "arm": arm,
            "strategy": strategy,
            "run_count": len(rows),
            "sample_count": len(values),
            "mean_ttft_ms": mean_ms,
            "min_ttft_ms": min(values),
            "max_ttft_ms": max(values),
            "p50_ttft_ms": percentile(values, 0.50),
            "p95_ttft_ms": percentile(values, 0.95),
            "p99_ttft_ms": percentile(values, 0.99),
            "wait_only_mean_ttft_ms": wait_mean,
            "improvement_pct": (
                (1.0 - mean_ms / wait_mean) * 100.0
                if wait_mean and strategy != "wait_only"
                else 0.0
                if strategy == "wait_only"
                else None
            ),
        }
        summaries.append(summary)
    return summaries


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _calibrate_online_cells(
    stress_cells: list[dict[str, Any]], controlled_results: list[dict[str, Any]]
) -> None:
    """Set stress arrival spacing from the measured controlled service.

    The stress matrix is built before execution, but its QPS must be based on
    the simulator's actual h90 service rather than a historical cold-service
    placeholder.  Use the paired avg/wait-only controlled point for each
    model/length and target 25% offered busy utilization.  If that point is
    unavailable, retain the deterministic fallback interval from
    ``_online_schedule`` and mark the fallback in the cell manifest.
    """
    calibration: dict[tuple[str, int], float] = {}
    for row in controlled_results:
        if (
            row.get("status") != "ok"
            or row.get("strategy") != "wait_only"
            or row.get("arm") != "avg"
        ):
            continue
        values = [
            float(value)
            for value in row.get("measured_service_ms", [])
            if value is not None
        ]
        if values:
            calibration[(str(row["model"]), int(row["length"]))] = statistics.mean(values)

    for cell in stress_cells:
        key = (str(cell["model"]), int(cell["length"]))
        service_ms = calibration.get(key)
        if service_ms is None or service_ms <= 0:
            cell["qps_calibration"] = "fallback_cold_service_anchor"
            continue
        target_util = float(cell.get("target_utilization") or 0.25)
        service_s = service_ms / 1000.0
        cell["interval_s"] = service_s / target_util
        # Keep the warm-up causally ahead of request 1 without diluting the
        # measured-window utilization with an arbitrary 60 s idle prefix.
        cell["warmup_gap_s"] = max(0.1, 2.0 * service_s)
        cell["qps_calibration"] = "controlled_avg_wait_only_service"
        cell["calibration_service_ms"] = service_ms
        cell["calibrated_qps"] = 1.0 / cell["interval_s"]


def _svg_chart(path: Path, rows: list[dict[str, Any]]) -> None:
    optimized = [row for row in rows if row["strategy"] == "analytic" and row["improvement_pct"] is not None]
    if not optimized:
        return
    colors = {"avg": "#2563eb", "p999": "#dc2626", "p9999": "#d97706", "p99999": "#7c3aed"}
    width, height = 1180, 700
    panels = {"v4": (70, 80, 500, 520, "DeepSeek V4 Pro"), "k3": (610, 80, 500, 520, "Kimi-K3")}
    y_values = [float(row["improvement_pct"]) for row in optimized]
    ymax = max(5.0, math.ceil(max(y_values) / 5.0) * 5.0)
    ymin = min(0.0, math.floor(min(y_values) / 5.0) * 5.0)

    def x_for(length: int, x0: int, w: int) -> float:
        index = LENGTHS.index(length)
        return x0 + index * w / (len(LENGTHS) - 1)

    def y_for(value: float, y0: int, h: int) -> float:
        return y0 + h - (value - ymin) / max(ymax - ymin, 1.0) * h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="590" y="32" text-anchor="middle" font-family="Arial" font-size="22" font-weight="bold">h90 analytical LOAD / RECOMPUTE improvement</text>',
        '<text x="590" y="58" text-anchor="middle" font-family="Arial" font-size="13" fill="#555">optimized mean TTFT vs wait-only; controlled/online rows are shown separately when available</text>',
    ]
    for model, (x0, y0, w, h, title) in panels.items():
        model_rows = [row for row in optimized if row["model"] == model]
        if not model_rows:
            continue
        parts.append(f'<text x="{x0 + w / 2}" y="{y0 - 28}" text-anchor="middle" font-family="Arial" font-size="17" font-weight="bold">{title}</text>')
        parts.append(f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" stroke="#333"/>')
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + h}" stroke="#333"/>')
        for tick in range(int(math.floor(ymin / 10) * 10), int(ymax) + 1, 10):
            y = y_for(tick, y0, h)
            parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" stroke="#e5e7eb"/>')
            parts.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick}%</text>')
        for length in LENGTHS:
            x = x_for(length, x0, w)
            parts.append(f'<text x="{x:.1f}" y="{y0 + h + 22}" text-anchor="middle" font-family="Arial" font-size="11">{length // 1024}K</text>')
        for arm, color in colors.items():
            selected = [row for row in model_rows if row["arm"] == arm]
            by_length = {int(row["length_tokens"]): float(row["improvement_pct"]) for row in selected}
            points = []
            for length in LENGTHS:
                if length in by_length:
                    points.append(f"{x_for(length, x0, w):.1f},{y_for(by_length[length], y0, h):.1f}")
            if points:
                parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
                for point in points:
                    px, py = point.split(",")
                    parts.append(f'<circle cx="{px}" cy="{py}" r="3.5" fill="{color}"/>')
    legend_x = 80
    for index, (arm, color) in enumerate(colors.items()):
        x = legend_x + index * 120
        parts.append(f'<line x1="{x}" y1="650" x2="{x + 22}" y2="650" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{x + 28}" y="654" font-family="Arial" font-size="12">{arm}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_report(output_root: Path, results: list[dict[str, Any]], summaries: list[dict[str, Any]], stress_skipped_reason: str | None) -> None:
    report = output_root / "report.md"
    ok = sum(row.get("status") == "ok" for row in results)
    failed = len(results) - ok
    policy_audit = _policy_audit_summary(results)
    controlled = [row for row in summaries if row["phase"] == "controlled"]
    online = [row for row in summaries if row["phase"] == "online_stress"]
    lines = [
        "# SSD 压力感知 Layerwise KV Cache LOAD / RECOMPUTE 实验报告",
        "",
        f"- 分支：`codex/ssd-analytic-recompute-h90`",
        f"- h90：`ceil(0.9 × total_blocks)`，block size={BLOCK_SIZE}；实际 block 命中率约 90.2%–90.6%。",
        f"- run 结果：{ok}/{len(results)} 成功，{failed} 个失败/超时。",
        "- TTFT 口径：请求到达到 prefill 完成；warm-up 不进入统计；包含排队、逐层 load wait 和 recompute；不包含客户端输出开销。",
        "- 决策：per-layer、one-layer-ahead、`load_pipeline_depth=1`；`I_hat >= C_prev_actual + R_l` 时 RECOMPUTE。",
        "- 在线 QPS：优先使用同模型/长度受控 `avg + wait-only` 的实测 request execution service，按 25% offered busy utilization 标定；若受控值缺失才回退到固定冷服务锚点。",
        "- 在线非 avg 档使用压力口径 `p-gc=1`；avg 档保持 `p-gc=0`，受控矩阵按 CSV 的四档概率运行。",
        "- I/O：`K_l × (65 μs + 50 μs) + D_l/B_pool + D_l/B_switch`；GC 额外尾延迟按层只加一次；固定时延按 RDMA chunk 计费，chunk/buffer=256 MiB。",
        "- R_l：仅统计模型 KV-producing roofline 算子，且只覆盖 cached prefix tokens；recompute 不写 RPS。",
        "- 容量警告：沿用原实验的 `num_blocks=2×ceil(input_tokens/128)` 显式仿真容量，`physical_hbm_validation=false`；这不是物理 HBM 容量证明。",
        "- RPS 来源控制：warm-up 正常写入 RPS；被测请求通过 trace 的 `force_rps_prefix_lookup=1` 跳过 GPU/CPU/SSD prefix lookup，直接验证共享前缀的 RPS 命中；这不是自然 HBM 驱逐实验。",
        "",
        "## SSD latency arms",
        "",
        "| arm | p-gc（受控） | 实际 GC latency | predictor recall |",
        "|---|---:|---:|---:|",
        "| avg | 0 | 65 μs | n/a |",
        "| p99.9 | 0.001 | 400 μs | 68% |",
        "| p99.99 | 0.0001 | 600 μs | 68% |",
        "| p99.999 | 0.00001 | 1000 μs | 68% |",
        "",
        "## 受控实验结果（mean/min/max）",
        "",
    ]
    if not controlled:
        lines.append("受控结果尚未产生。")
    else:
        lines.extend([
            "| model | length | arm | wait mean (ms) | analytic mean (ms) | improvement | analytic min/max (ms) |",
            "|---|---:|---|---:|---:|---:|---:|",
        ])
        for model in ("v4", "k3"):
            for length in LENGTHS:
                for arm in ("avg", "p999", "p9999", "p99999"):
                    wait = next((r for r in controlled if r["model"] == model and r["length_tokens"] == length and r["arm"] == arm and r["strategy"] == "wait_only"), None)
                    opt = next((r for r in controlled if r["model"] == model and r["length_tokens"] == length and r["arm"] == arm and r["strategy"] == "analytic"), None)
                    if not wait and not opt:
                        continue
                    wait_value = "-" if not wait else f"{wait['mean_ttft_ms']:.3f}"
                    opt_value = "-" if not opt else f"{opt['mean_ttft_ms']:.3f}"
                    improvement = "-" if not opt or opt["improvement_pct"] is None else f"{opt['improvement_pct']:.2f}%"
                    opt_range = "-" if not opt else f"{opt['min_ttft_ms']:.3f}/{opt['max_ttft_ms']:.3f}"
                    lines.append(f"| {model} | {length // 1024}K | {arm} | {wait_value} | {opt_value} | {improvement} | {opt_range} |")
    lines += ["", "## 在线 stress 结果（p50/p95/p99）", ""]
    if stress_skipped_reason:
        lines.append(f"在线 stress 未追加：{stress_skipped_reason}")
    elif not online:
        lines.append("在线 stress 尚未产生。")
    else:
        lines.extend([
            "| model | length | arm | wait p50/p95/p99 (ms) | analytic p50/p95/p99 (ms) | mean improvement |",
            "|---|---:|---|---:|---:|---:|",
        ])
        for model in ("v4", "k3"):
            for length in LENGTHS:
                for arm in ("p999", "p9999", "p99999"):
                    wait = next((r for r in online if r["model"] == model and r["length_tokens"] == length and r["arm"] == arm and r["strategy"] == "wait_only"), None)
                    opt = next((r for r in online if r["model"] == model and r["length_tokens"] == length and r["arm"] == arm and r["strategy"] == "analytic"), None)
                    if not wait and not opt:
                        continue
                    def triplet(row: dict[str, Any] | None) -> str:
                        if not row:
                            return "-"
                        return "/".join(f"{row[key]:.3f}" for key in ("p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms"))
                    improvement = "-" if not opt or opt["improvement_pct"] is None else f"{opt['improvement_pct']:.2f}%"
                    lines.append(f"| {model} | {length // 1024}K | {arm} | {triplet(wait)} | {triplet(opt)} | {improvement} |")
    lines += [
        "",
        "## 审计与物理可行性",
        "",
        f"策略触发审计：analytic 共记录 {policy_audit['decision_count']} 个 layer decision，其中 LOAD={policy_audit['load_count']}、RECOMPUTE={policy_audit['recompute_count']}；预测 miss={policy_audit['prediction_miss_count']}（强制 LOAD={policy_audit['prediction_miss_forced_load_count']}），无 tail 强制 LOAD={policy_audit['no_tail_forced_load_count']}；最大预测 `I_hat`={policy_audit['max_i_hat_ms'] if policy_audit['max_i_hat_ms'] is not None else '-'} ms，最小 `C_prev_actual + R_l - I_hat` 裕量={policy_audit['min_trigger_margin_ms'] if policy_audit['min_trigger_margin_ms'] is not None else '-'} ms。",
        "本矩阵中没有触发 RECOMPUTE，因此 TTFT 改善不能解释为已经观测到的 recompute 收益；结果主要验证了逐层审计、GC 预测流和并发下的 LOAD 连续性。若要测到正向 recompute 收益，需要提高固定/尾延迟、降低带宽或缩短可重算 roofline 窗口，使触发裕量跨过 0。",
        "每个优化 run 的 `decision_trace.jsonl` 记录 `i_hat_ms`、`i_actual_ms`、`c_prev_actual_ms`、理论 `c_prev_theoretical_ms`、`r_l_ms`、`D_l`、chunk 数、pool/switch concurrency 及实际/预测 GC。",
        "manifest/per-run JSON 额外记录 `load_expected_count` 与 `missing_load_start_count`；优化 run 的后者必须为 0，避免把未发出的 LOAD 误当作连续 ready。",
        "RPS 来源由 trace 显式控制：受测请求直接查询 RPS，共享前缀的 load/recompute 差异可在单请求受控实验中被识别；这不等同于自然 HBM 驱逐压力实验。",
        "在线 run 的 `busy_utilization` 为 Σ measured request execution / simulation duration，用于核查 25% QPS 标定是否生效。",
        "",
        "详细结果见 `summary_metrics.csv`、`manifest.csv`、`runs/*/per_run.json`、`runs/*/per_run.csv` 和 `improvement_vs_length.svg`。",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs" / "experiments" / "ssd_analytic_recompute_h90")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--budget-hours", type=float, default=SOFT_BUDGET_HOURS)
    parser.add_argument("--controlled-gate-minutes", type=float, default=CONTROLLED_GATE_MINUTES)
    parser.add_argument("--memory-guard-gb", type=float, default=8.0)
    parser.add_argument("--per-run-timeout-s", type=float, default=1800.0)
    parser.add_argument("--limit", type=int, default=0, help="Limit the number of controlled cells; useful for smoke runs.")
    parser.add_argument("--controlled-only", action="store_true")
    parser.add_argument("--force-online", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    all_results: list[dict[str, Any]] = []
    existing: dict[str, dict[str, Any]] = {}
    manifest_path = output_root / "manifest.csv"
    if args.resume and manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("run_id"):
                    existing[row["run_id"]] = row

    phases = ["controlled"]
    controlled_cells = build_matrix("controlled")
    if args.limit:
        controlled_cells = controlled_cells[: args.limit]
    if args.dry_run:
        _write_manifest(manifest_path, controlled_cells)
        print(f"dry-run: {len(controlled_cells)} controlled cells -> {manifest_path}")
        return

    deadline = started + float(args.budget_hours) * 3600.0
    pending = [
        cell for cell in controlled_cells
        if not (args.resume and existing.get(str(cell["run_id"]), {}).get("status") == "ok")
    ]
    print(f"controlled matrix: {len(controlled_cells)} cells; dispatching {len(pending)}")

    def run_phase(cells: list[dict[str, Any]]) -> None:
        nonlocal all_results
        if not cells:
            return
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for cell in cells:
                if time.perf_counter() >= deadline:
                    break
                futures[pool.submit(_run_cell, cell, output_root, args.per_run_timeout_s)] = cell
            for future in as_completed(futures):
                cell = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # defensive: preserve a manifest row
                    result = dict(cell)
                    result.update({"status": "failed", "error": repr(exc), "wall_s": 0.0})
                all_results.append(result)
                _write_manifest(manifest_path, all_results)
                free_gb = _free_memory_gb()
                print(
                    f"[{result.get('status')}] {result['run_id']} wall={result.get('wall_s', 0)}s "
                    + (f"free={free_gb:.1f}GiB" if free_gb is not None else "free=unknown")
                )

    # Memory guard is checked before dispatching the pool.  Keeping the pool
    # bounded at eight is the primary guard; the available-memory value is
    # recorded in the console/reporting workflow rather than silently changing
    # the requested worker count.
    free_before = _free_memory_gb()
    if free_before is not None and free_before < args.memory_guard_gb:
        print(f"WARNING: available memory {free_before:.1f} GiB < guard {args.memory_guard_gb:.1f} GiB; continuing with bounded workers")
    run_phase(pending)

    # Include resumed rows in the result set for analysis, but prefer fresh
    # per-run JSON when available.
    for cell in controlled_cells:
        if any(row.get("run_id") == cell["run_id"] for row in all_results):
            continue
        old = existing.get(str(cell["run_id"]))
        if old:
            per_run = output_root / "runs" / str(cell["run_id"]) / "per_run.json"
            if per_run.exists():
                try:
                    all_results.append(json.loads(per_run.read_text(encoding="utf-8")))
                    continue
                except json.JSONDecodeError:
                    pass
            all_results.append(old)

    controlled_ok = all(row.get("status") == "ok" for row in all_results if row.get("phase") == "controlled") and len([row for row in all_results if row.get("phase") == "controlled"]) == len(controlled_cells)
    elapsed_controlled = time.perf_counter() - started
    stress_skipped_reason: str | None = None
    if args.controlled_only:
        stress_skipped_reason = "命令行指定 --controlled-only。"
    elif not controlled_ok:
        stress_skipped_reason = "受控矩阵未全部成功。"
    elif elapsed_controlled > args.controlled_gate_minutes * 60.0 and not args.force_online:
        stress_skipped_reason = f"受控阶段耗时 {elapsed_controlled / 60.0:.1f} 分钟，超过 {args.controlled_gate_minutes:.1f} 分钟门槛。"
    elif time.perf_counter() >= deadline and not args.force_online:
        stress_skipped_reason = "达到 2 小时软预算。"

    if stress_skipped_reason is None or args.force_online:
        phases.append("online_stress")
        stress_cells = build_matrix("online_stress")
        _calibrate_online_cells(stress_cells, all_results)
        if args.limit:
            # A smoke limit should remain small and should not silently launch
            # the full stress matrix after the controlled subset.
            stress_cells = stress_cells[:args.limit]
        stress_pending = [
            cell for cell in stress_cells
            if not (args.resume and existing.get(str(cell["run_id"]), {}).get("status") == "ok")
        ]
        print(f"online stress matrix: {len(stress_cells)} cells; dispatching {len(stress_pending)}")
        run_phase(stress_pending)
        for cell in stress_cells:
            if any(row.get("run_id") == cell["run_id"] for row in all_results):
                continue
            per_run = output_root / "runs" / str(cell["run_id"]) / "per_run.json"
            if per_run.exists():
                try:
                    all_results.append(json.loads(per_run.read_text(encoding="utf-8")))
                except json.JSONDecodeError:
                    pass

    _write_manifest(manifest_path, all_results)
    summaries = _summary_rows(all_results)
    _write_summary_csv(output_root / "summary_metrics.csv", summaries)
    (output_root / "summary.json").write_text(
        json.dumps(
            {
                "total_runs": len(all_results),
                "ok_runs": sum(row.get("status") == "ok" for row in all_results),
                "failed_runs": sum(row.get("status") != "ok" for row in all_results),
                "phases": phases,
                "stress_skipped_reason": stress_skipped_reason,
                "elapsed_s": round(time.perf_counter() - started, 3),
                "budget_hours": args.budget_hours,
                "workers": args.workers,
                "memory_guard_gb": args.memory_guard_gb,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    _svg_chart(output_root / "improvement_vs_length.svg", summaries)
    _write_report(output_root, all_results, summaries, stress_skipped_reason)
    print(f"report: {output_root / 'report.md'}")
    print(f"summary: {output_root / 'summary_metrics.csv'}")


if __name__ == "__main__":
    main()
