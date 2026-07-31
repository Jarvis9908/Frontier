#!/usr/bin/env python3
"""Run staged DeepSeek-V3 SSD sensitivity experiments.

S0 scans no-GC offered QPS to estimate the dummy-model saturation point.
S1 runs a hypothesis-only SSD/GC/layerwise/load matrix around that point.
Every executed run must pass op_chrome_trace validation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontier.utils.output_paths import validate_run_id
from scripts.deepseek_v3_ssd_gc_experiment import (
    SSD_A,
    SSD_B,
    StorageProfile,
    build_command,
)
from frontier.execution_time_predictor.analytical_npu_model import (
    AnalyticalNPUParameters,
    DeepSeekV3AnalyticalNPUModel,
)
from scripts.validate_deepseek_v3_op_chrome_trace import (
    validate_op_chrome_trace,
    write_validation_report,
)


BLOCK_SIZE = 16
MODEL_OUTPUT_COMPONENT = "deepseek_v3"
WORKLOAD_OUTPUT_COMPONENT = "online_serving"


def analytical_layer_compute_ms(input_tokens: int) -> float:
    """Representative MoE-layer window used by fixed-length S1 overlap."""
    model = DeepSeekV3AnalyticalNPUModel(AnalyticalNPUParameters())
    ops = model.attention_operator_times_ms(
        token_counts=[input_tokens],
        processed_tokens=[0],
    )
    for decode_only_op in (
        "attn_mla_decode_q_latent_proj",
        "attn_mla_decode",
        "attn_mla_v_up_proj",
    ):
        ops.pop(decode_only_op, None)
    ops.update(
        model.moe_operator_times_ms(tokens=input_tokens, is_moe_layer=True)
    )
    # TP ring all-reduce plus dispatch/combine EP all-to-all. Link bandwidth is
    # 56 GB/s raw * 70% efficiency = 39.2 GB/s.
    bytes_per_ms = 39.2e9 / 1000.0
    hidden_bytes = input_tokens * 7168 * 2
    tp_ms = 2 * 7 * 0.005 + (2 * 7 / 8 * hidden_bytes) / bytes_per_ms
    routed_bytes = hidden_bytes * 8
    ep_one_way_ms = 63 * 0.005 + (63 / 64 * routed_bytes) / bytes_per_ms
    return float(sum(ops.values()) + tp_ms + 2 * ep_one_way_ms)


def _float_list(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("expected comma-separated values > 0")
    return result


def _int_list(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not result:
        raise argparse.ArgumentTypeError("expected comma-separated integers")
    return result


def _poisson_arrivals(
    *, qps: float, count: int, seed: int, start_time: float = 0.0
) -> list[float]:
    rng = random.Random(seed)
    current = start_time
    arrivals = []
    for _ in range(count):
        current += rng.expovariate(qps)
        arrivals.append(current)
    return arrivals


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate_s0_trace(
    path: Path,
    *,
    qps: float,
    request_count: int,
    input_tokens: int,
    output_tokens: int,
    seed: int,
) -> None:
    """Generate a global-Poisson, no-prefix-reuse saturation trace."""

    blocks = math.ceil(input_tokens / BLOCK_SIZE)
    rows = []
    next_hash = seed * 10_000_000
    for index, arrived_at in enumerate(
        _poisson_arrivals(qps=qps, count=request_count, seed=seed)
    ):
        hashes = range(next_hash, next_hash + blocks)
        next_hash += blocks
        rows.append(
            {
                "arrived_at": round(arrived_at, 6),
                "num_prefill_tokens": input_tokens,
                "num_decode_tokens": output_tokens,
                "session_id": index + 1,
                "block_hash_ids": "|".join(map(str, hashes)),
            }
        )
    _write_rows(path, rows)


def generate_s1_trace(
    path: Path,
    *,
    qps: float,
    measurement_requests: int,
    input_tokens: int,
    output_tokens: int,
    prefix_reuse: float,
    seed: int,
    sessions: int = 17,
) -> None:
    """Generate warmup + global-Poisson measurement traffic with exact prefix reuse."""

    if not 0 <= prefix_reuse <= 1:
        raise ValueError("prefix_reuse must be in [0, 1]")
    blocks = math.ceil(input_tokens / BLOCK_SIZE)
    shared_blocks = min(blocks, int(blocks * prefix_reuse))
    next_hash = seed * 10_000_000
    session_hashes: dict[int, list[int]] = {}
    rows: list[dict[str, object]] = []

    # Warm one prefix per session at a deliberately low rate. Seventeen sessions
    # also force DP0 HBM eviction with the standard 8-way sticky mapping.
    for session_id in range(1, sessions + 1):
        hashes = list(range(next_hash, next_hash + blocks))
        next_hash += blocks
        session_hashes[session_id] = hashes
        rows.append(
            {
                "arrived_at": float((session_id - 1) * 2),
                "num_prefill_tokens": input_tokens,
                "num_decode_tokens": output_tokens,
                "session_id": session_id,
                "block_hash_ids": "|".join(map(str, hashes)),
            }
        )

    measurement_start = float(sessions * 2 + 5)
    arrivals = _poisson_arrivals(
        qps=qps,
        count=measurement_requests,
        seed=seed + 100_000,
        start_time=measurement_start,
    )
    for index, arrived_at in enumerate(arrivals):
        session_id = index % sessions + 1
        previous = session_hashes[session_id]
        new_hashes = list(range(next_hash, next_hash + blocks - shared_blocks))
        next_hash += len(new_hashes)
        hashes = previous[:shared_blocks] + new_hashes
        session_hashes[session_id] = hashes
        rows.append(
            {
                "arrived_at": round(arrived_at, 6),
                "num_prefill_tokens": input_tokens,
                "num_decode_tokens": output_tokens,
                "session_id": session_id,
                "block_hash_ids": "|".join(map(str, hashes)),
            }
        )
    _write_rows(path, rows)


def _run_dir(output_root: Path, run_id: str) -> Path:
    return (
        output_root
        / MODEL_OUTPUT_COMPONENT
        / WORKLOAD_OUTPUT_COMPONENT
        / validate_run_id(run_id)
    )


def _entry_fingerprint(entry: dict[str, object]) -> str:
    payload = {
        key: value
        for key, value in entry.items()
        if key not in {"status", "result"}
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _completed_and_valid(
    run_dir: Path, expected_fingerprint: str | None = None
) -> bool:
    report_path = run_dir / "op_chrome_trace_validation.json"
    system_path = run_dir / "system_metrics.json"
    if not report_path.is_file() or not system_path.is_file():
        return False
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if report.get("status") != "pass":
        return False
    if expected_fingerprint is None:
        return True
    entry_path = run_dir / "sensitivity_entry.json"
    if not entry_path.is_file():
        return False
    try:
        recorded = json.loads(entry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return recorded.get("fingerprint") == expected_fingerprint


def execute_entry(
    entry: dict[str, object],
    *,
    output_root: Path,
    resume: bool,
) -> dict[str, object]:
    run_id = str(entry["run_id"])
    run_dir = _run_dir(output_root, run_id)
    fingerprint = _entry_fingerprint(entry)
    if resume and _completed_and_valid(run_dir, fingerprint):
        return {"run_id": run_id, "status": "skipped-valid"}

    run_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "WANDB_DISABLED": "true",
        "VIDUR_DISABLE_WANDB": "1",
    }
    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            entry["command"],
            cwd=REPO_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            text=True,
        )

    required = {"COMPUTE", "KV_STORE"}
    if entry["phase"] == "s1":
        required.add("KV_LOAD")
    if entry["gc_level"] != "off":
        required.add("GC")
    report = validate_op_chrome_trace(run_dir / "op_chrome_trace.json", required)
    system = _system_metrics(run_dir)
    total_requests = int(system["simulation_metadata"]["total_requests"])
    completed_requests = int(system["simulation_metadata"]["completed_requests"])
    if completed_requests != total_requests:
        report["errors"].append(
            f"incomplete simulation: completed {completed_requests}/{total_requests}"
        )
        report["status"] = "fail"
    report.update(
        {
            "run_id": run_id,
            "phase": entry["phase"],
            "offered_qps": entry["offered_qps"],
            "profile": entry["profile"],
            "gc_level": entry["gc_level"],
            "layerwise": entry["layerwise"],
            "seed": entry["seed"],
        }
    )
    write_validation_report(report, run_dir / "op_chrome_trace_validation.json")
    if report["status"] != "pass":
        raise RuntimeError(f"trace validation failed for {run_id}: {report['errors']}")
    (run_dir / "sensitivity_entry.json").write_text(
        json.dumps(
            {"fingerprint": fingerprint, "entry": entry},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {"run_id": run_id, "status": "pass"}


def _system_metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "system_metrics.json").read_text(encoding="utf-8"))


def summarize_s0(output_root: Path, entries: list[dict[str, object]]) -> dict:
    rows = []
    for entry in entries:
        run_dir = _run_dir(output_root, str(entry["run_id"]))
        if not _completed_and_valid(run_dir):
            continue
        system = _system_metrics(run_dir)
        request_metrics = pd.read_csv(run_dir / "request_metrics.csv")
        trace = pd.read_csv(str(entry["trace"]))
        offered_qps = float(entry["offered_qps"])
        arrival_span = float(
            trace["arrived_at"].max() - trace["arrived_at"].min()
        )
        realized_qps = (
            (len(trace) - 1) / arrival_span if arrival_span > 0 else math.inf
        )
        achieved_qps = float(
            system["throughput_metrics"]["requests_per_second"]
        )
        rows.append(
            {
                "run_id": entry["run_id"],
                "offered_qps": offered_qps,
                "realized_qps": realized_qps,
                "achieved_qps": achieved_qps,
                "throughput_ratio": achieved_qps / realized_qps,
                "ttft_p95_ms": system["ttft_statistics"]["p95"],
                "e2e_p95_ms": system["request_e2e_time_statistics"]["p95"],
                "waiting_p95_ms": float(
                    request_metrics["request_waiting_time_total"].quantile(0.95)
                ),
                "completed_requests": system["simulation_metadata"][
                    "completed_requests"
                ],
            }
        )
    if not rows:
        return {"status": "incomplete", "rows": [], "saturation_qps": None}
    frame = pd.DataFrame(rows).sort_values("offered_qps")
    frame.to_csv(output_root / "s0_saturation_summary.csv", index=False)
    grouped = (
        frame.groupby("offered_qps", as_index=False)
        .agg(
            seeds=("run_id", "count"),
            realized_qps_mean=("realized_qps", "mean"),
            realized_qps_std=("realized_qps", "std"),
            achieved_qps_mean=("achieved_qps", "mean"),
            achieved_qps_std=("achieved_qps", "std"),
            throughput_ratio_mean=("throughput_ratio", "mean"),
            waiting_p95_ms_mean=("waiting_p95_ms", "mean"),
            ttft_p95_ms_mean=("ttft_p95_ms", "mean"),
            e2e_p95_ms_mean=("e2e_p95_ms", "mean"),
        )
        .sort_values("offered_qps")
    )
    grouped.to_csv(output_root / "s0_saturation_by_qps.csv", index=False)
    max_achieved = float(grouped["achieved_qps_mean"].max())
    queued = grouped[grouped["waiting_p95_ms_mean"] > 0]
    overloaded = grouped[
        (grouped["waiting_p95_ms_mean"] > 0)
        & (grouped["throughput_ratio_mean"] < 0.75)
    ]
    last_two = grouped.tail(2)
    plateau_relative_gain = None
    if len(last_two) == 2:
        previous_achieved = float(last_two.iloc[0]["achieved_qps_mean"])
        latest_achieved = float(last_two.iloc[1]["achieved_qps_mean"])
        plateau_relative_gain = (
            (latest_achieved - previous_achieved) / previous_achieved
            if previous_achieved > 0
            else math.inf
        )
    bracketed = (
        not overloaded.empty
        and plateau_relative_gain is not None
        and plateau_relative_gain <= 0.05
    )
    saturation_qps = (
        float(last_two["achieved_qps_mean"].mean()) if bracketed else None
    )
    queue_onset_realized_qps = (
        float(queued.iloc[0]["realized_qps_mean"]) if not queued.empty else None
    )
    result = {
        "status": "pass" if bracketed else "not-bracketed",
        "method": (
            "maximum achieved QPS in a sweep that brackets saturation by "
            "observing positive p95 request waiting and mean "
            "achieved/realized throughput below 0.75; the final two offered "
            "QPS points must add no more than 5% achieved throughput"
        ),
        "bracketed": bracketed,
        "saturation_qps": saturation_qps,
        "queue_onset_realized_qps": queue_onset_realized_qps,
        "plateau_relative_gain": plateau_relative_gain,
        "max_achieved_qps": max_achieved,
        "rows": rows,
        "by_qps": json.loads(grouped.to_json(orient="records")),
    }
    (output_root / "s0_saturation_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def _gc_profile(base: StorageProfile, level: str) -> tuple[StorageProfile, float]:
    if level == "off":
        return base, 1.0
    if level == "mild":
        return replace(base, gc_mu_ms=5.0, gc_sigma=0.5), 0.01
    if level == "severe":
        # Explicit extreme upper-bound sensitivity point. This is not a
        # measured SSD parameter; it is intended to cross the per-DP request
        # inter-arrival interval and expose GC/load overlap.
        return replace(base, gc_mu_ms=5_000.0, gc_sigma=1.0), 0.001
    raise ValueError(f"unknown GC level: {level}")


def build_s0_entries(args: argparse.Namespace, output_root: Path) -> list[dict]:
    entries = []
    trace_root = output_root / "traces" / "s0"
    for seed in args.seeds:
        for qps in args.s0_qps:
            qps_label = str(qps).replace(".", "p")
            run_id = f"s0_qps{qps_label}_seed{seed}"
            trace = trace_root / f"{validate_run_id(run_id)}.csv"
            generate_s0_trace(
                trace,
                qps=qps,
                request_count=args.s0_requests,
                input_tokens=args.input_tokens,
                output_tokens=args.output_tokens,
                seed=seed,
            )
            entries.append(
                {
                    "phase": "s0",
                    "run_id": run_id,
                    "offered_qps": qps,
                    "profile": "a_native",
                    "gc_level": "off",
                    "layerwise": True,
                    "seed": seed,
                    "trace": str(trace),
                    "command": build_command(
                        profile=SSD_A,
                        scenario_name="a_native",
                        trace=trace,
                        output_root=output_root,
                        seed=seed,
                        layerwise=True,
                        gc_enabled=False,
                        num_blocks=56_000,
                        dummy_execution_ms=args.dummy_execution_ms,
                        execution_model=args.execution_model,
                        layerwise_per_layer_compute_ms=(
                            analytical_layer_compute_ms(args.input_tokens)
                            if args.execution_model == "analytical"
                            else args.dummy_execution_ms
                        ),
                        run_id=run_id,
                    ),
                }
            )
    return entries


def build_s1_entries(
    args: argparse.Namespace, output_root: Path, saturation_qps: float
) -> list[dict]:
    entries = []
    trace_root = output_root / "traces" / "s1"
    profiles = {"a_native": SSD_A, "b_native": SSD_B}
    input_blocks = math.ceil(args.input_tokens / BLOCK_SIZE)
    # Four resident prefixes per DP: 33 warmup sessions map five prefixes to
    # DP0, preserving deterministic below-hit coverage while avoiding the
    # admission failures observed with smaller HBM under extreme GC stalls.
    num_blocks = input_blocks * 4
    for seed in args.seeds:
        for load_fraction in args.s1_load_fractions:
            qps = saturation_qps * load_fraction
            load_label = str(load_fraction).replace(".", "p")
            trace_id = (
                f"s1_load{load_label}_reuse{int(args.prefix_reuse * 100)}"
                f"_seed{seed}"
            )
            trace = trace_root / f"{validate_run_id(trace_id)}.csv"
            generate_s1_trace(
                trace,
                qps=qps,
                measurement_requests=args.s1_requests,
                input_tokens=args.input_tokens,
                output_tokens=args.output_tokens,
                prefix_reuse=args.prefix_reuse,
                seed=seed,
                sessions=args.s1_sessions,
            )
            for profile_name, base_profile in profiles.items():
                for gc_level in args.gc_levels:
                    profile, trigger_scale = _gc_profile(base_profile, gc_level)
                    for layerwise in (False, True):
                        run_id = (
                            f"s1_{profile_name}_{gc_level}_lw{int(layerwise)}"
                            f"_load{load_label}_seed{seed}"
                        )
                        entries.append(
                            {
                                "phase": "s1",
                                "run_id": run_id,
                                "offered_qps": qps,
                                "load_fraction": load_fraction,
                                "profile": profile_name,
                                "gc_level": gc_level,
                                "layerwise": layerwise,
                                "seed": seed,
                                "warmup_requests": args.s1_sessions,
                                "measurement_requests": args.s1_requests,
                                "trace": str(trace),
                                "command": build_command(
                                    profile=profile,
                                    scenario_name=profile_name,
                                    trace=trace,
                                    output_root=output_root,
                                    seed=seed,
                                    layerwise=layerwise,
                                    gc_enabled=gc_level != "off",
                                    num_blocks=num_blocks,
                                    dummy_execution_ms=args.dummy_execution_ms,
                                    execution_model=args.execution_model,
                                    layerwise_per_layer_compute_ms=(
                                        analytical_layer_compute_ms(
                                            args.input_tokens
                                        )
                                        if args.execution_model == "analytical"
                                        else args.dummy_execution_ms
                                    ),
                                    gc_trigger_scale=trigger_scale,
                                    run_id=run_id,
                                ),
                            }
                        )
    return entries


def summarize_s1(output_root: Path, entries: list[dict[str, object]]) -> None:
    rows = []
    for entry in entries:
        run_dir = _run_dir(output_root, str(entry["run_id"]))
        if not _completed_and_valid(run_dir):
            continue
        system = _system_metrics(run_dir)
        all_requests = pd.read_csv(run_dir / "request_metrics.csv").sort_values(
            "Request Id"
        )
        trace = pd.read_csv(str(entry["trace"]))
        warmup_requests = int(entry["warmup_requests"])
        requests = all_requests[
            (all_requests["Request Id"] >= warmup_requests)
            & all_requests["request_e2e_time"].notna()
        ].copy()
        request_ids = requests["Request Id"].astype(int).to_numpy()
        arrivals = trace.loc[request_ids, "arrived_at"].to_numpy()
        completions = arrivals + requests["request_e2e_time"].to_numpy() / 1000.0
        measurement_window = float(completions.max() - arrivals.min())
        achieved_qps = (
            len(requests) / measurement_window if measurement_window > 0 else math.inf
        )
        kv_load_requests = int(
            (requests["ttft_kv_tier_load_raw"] > 0).sum()
        )
        gc_blocked_load_requests = int(
            (requests["ttft_kv_tier_load_gc_blocked"] > 0).sum()
        )
        rows.append(
            {
                **{
                    key: entry[key]
                    for key in (
                        "run_id",
                        "profile",
                        "gc_level",
                        "layerwise",
                        "seed",
                        "offered_qps",
                        "load_fraction",
                    )
                },
                "completed_requests": len(requests),
                "expected_measurement_requests": int(
                    entry["measurement_requests"]
                ),
                "completion_rate": len(requests)
                / int(entry["measurement_requests"]),
                "achieved_qps": achieved_qps,
                "ttft_p50_ms": float(requests["ttft"].quantile(0.50)),
                "ttft_p95_ms": float(requests["ttft"].quantile(0.95)),
                "ttft_p99_ms": float(requests["ttft"].quantile(0.99)),
                "e2e_p99_ms": float(
                    requests["request_e2e_time"].quantile(0.99)
                ),
                "kv_load_requests": kv_load_requests,
                "gc_blocked_load_requests": gc_blocked_load_requests,
                "gc_blocked_load_rate": (
                    gc_blocked_load_requests / kv_load_requests
                    if kv_load_requests
                    else 0.0
                ),
                "kv_load_queue_p99_ms": float(
                    requests["ttft_kv_tier_load_queue_wait"].quantile(0.99)
                ),
                "kv_load_queue_max_ms": float(
                    requests["ttft_kv_tier_load_queue_wait"].max()
                ),
                "kv_load_gc_blocked_p99_ms": float(
                    requests["ttft_kv_tier_load_gc_blocked"].quantile(0.99)
                ),
                "kv_load_gc_blocked_max_ms": float(
                    requests["ttft_kv_tier_load_gc_blocked"].max()
                ),
                "layerwise_hidden_p99_ms": float(
                    requests["ttft_kv_tier_load_layerwise_hidden"].quantile(0.99)
                ),
            }
        )
    if rows:
        pd.DataFrame(rows).sort_values(
            ["load_fraction", "profile", "gc_level", "layerwise", "seed"]
        ).to_csv(output_root / "s1_sensitivity_summary.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("s0", "s1", "all"), default="all")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "outputs/deepseek_v3_formal_sensitivity",
    )
    parser.add_argument("--seeds", type=_int_list, default=[101, 102, 103])
    parser.add_argument(
        "--s0-qps", type=_float_list, default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    )
    parser.add_argument("--s0-requests", type=int, default=64)
    parser.add_argument(
        "--s1-load-fractions",
        type=_float_list,
        default=[0.3, 0.5, 0.7, 0.85, 0.95, 1.1],
    )
    parser.add_argument("--s1-requests", type=int, default=128)
    parser.add_argument("--s1-sessions", type=int, default=33)
    parser.add_argument("--input-tokens", type=int, default=1024)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--prefix-reuse", type=float, default=0.75)
    parser.add_argument(
        "--gc-levels",
        choices=("off", "mild", "severe"),
        nargs="+",
        default=["off", "mild", "severe"],
    )
    parser.add_argument("--dummy-execution-ms", type=float, default=1.0)
    parser.add_argument(
        "--execution-model",
        choices=("dummy", "analytical"),
        default="dummy",
    )
    parser.add_argument(
        "--saturation-qps",
        type=float,
        default=None,
        help="Required for phase=s1 unless an S0 summary already exists.",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        default=None,
        help="Pilot gate: execute at most this many pending runs.",
    )
    args = parser.parse_args()
    if args.input_tokens <= 0 or args.input_tokens % BLOCK_SIZE:
        parser.error("--input-tokens must be a positive multiple of 16")
    if args.output_tokens <= 0:
        parser.error("--output-tokens must be > 0")
    if not 0 <= args.prefix_reuse <= 1:
        parser.error("--prefix-reuse must be in [0, 1]")
    return args


def main() -> int:
    args = parse_args()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    s0_entries = build_s0_entries(args, output_root)
    saturation = None
    entries: list[dict[str, object]] = []
    if args.phase in ("s0", "all"):
        entries.extend(s0_entries)
    if args.phase in ("s1", "all"):
        if args.saturation_qps is not None:
            saturation = args.saturation_qps
        else:
            existing = output_root / "s0_saturation_summary.json"
            if existing.is_file():
                saturation = json.loads(existing.read_text(encoding="utf-8")).get(
                    "saturation_qps"
                )
        if args.phase == "s1" and saturation is None:
            raise SystemExit(
                "S1 requires --saturation-qps or a completed S0 summary"
            )

    manifest_path = output_root / "sensitivity_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "status": "hypothesis-sensitivity-not-device-calibrated",
                "phase": args.phase,
                "s0_entries": s0_entries,
                "saturation_qps_for_s1": saturation,
                "validation_standard": (
                    "docs/experiments/"
                    "deepseek_v3_experiment_validation_standard.md"
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if not args.execute:
        print(f"Wrote dry-run manifest to {manifest_path}")
        return 0

    completed = 0
    for entry in entries:
        if args.max_runs is not None and completed >= args.max_runs:
            break
        result = execute_entry(entry, output_root=output_root, resume=args.resume)
        print(f"{result['status']}: {result['run_id']}", flush=True)
        if result["status"] != "skipped-valid":
            completed += 1

    if args.phase in ("s0", "all"):
        s0_result = summarize_s0(output_root, s0_entries)
        saturation = s0_result["saturation_qps"]

    if args.phase in ("s1", "all") and saturation is not None:
        s1_entries = build_s1_entries(args, output_root, float(saturation))
        # S1 can only be materialized after S0 determines saturation.
        s1_manifest = output_root / "s1_manifest.json"
        s1_manifest.write_text(
            json.dumps(s1_entries, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if args.phase == "s1":
            completed = 0
        for entry in s1_entries:
            if args.max_runs is not None and completed >= args.max_runs:
                break
            result = execute_entry(
                entry, output_root=output_root, resume=args.resume
            )
            print(f"{result['status']}: {result['run_id']}", flush=True)
            if result["status"] != "skipped-valid":
                completed += 1
        summarize_s1(output_root, s1_entries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
