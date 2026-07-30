#!/usr/bin/env python3
"""Search a mechanism-only no-GC saturation bracket for DeepSeek-V3.

The pilot uses matched-seed aggregate Poisson arrivals at each offered QPS.
It fixes request lengths and prefix reuse so the scan changes load only.  The
result remains mechanism-only while execution time and fabric inputs are dummy
or analytical.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.deepseek_v3_ssd_gc_experiment import (
    build_command,
    file_sha256,
    provenance,
    scenarios,
)


def qps_slug(qps: float) -> str:
    return format(qps, ".8g").replace(".", "p")


def generate_poisson_trace(
    *,
    offered_qps: float,
    num_requests: int,
    num_sessions: int,
    prefill_tokens: int,
    decode_tokens: int,
    prefix_reuse: float,
    block_size: int,
    seed: int,
) -> list[dict[str, object]]:
    """Generate one matched-seed aggregate-Poisson multi-session trace."""
    if offered_qps <= 0:
        raise ValueError("offered_qps must be > 0")
    if num_requests < num_sessions or num_sessions < 1:
        raise ValueError("num_requests must be >= num_sessions >= 1")
    if prefill_tokens <= 0 or decode_tokens <= 0 or block_size <= 0:
        raise ValueError("token counts and block_size must be > 0")
    if not 0.0 <= prefix_reuse <= 1.0:
        raise ValueError("prefix_reuse must be in [0, 1]")

    num_blocks = math.ceil(prefill_tokens / block_size)
    shared_blocks = min(num_blocks - 1, int(num_blocks * prefix_reuse))
    rng = random.Random(seed)
    arrivals: list[float] = []
    now = 0.0
    for _ in range(num_requests):
        now += rng.expovariate(offered_qps)
        arrivals.append(now)

    session_prefixes: dict[int, list[int]] = {}
    next_unique_hash = 10_000_000
    rows: list[dict[str, object]] = []
    for request_index, arrived_at in enumerate(arrivals):
        session_id = request_index % num_sessions + 1
        if session_id not in session_prefixes:
            hashes = list(range(next_unique_hash, next_unique_hash + num_blocks))
            next_unique_hash += num_blocks
            session_prefixes[session_id] = hashes[:shared_blocks]
        else:
            hashes = list(session_prefixes[session_id])
            unique_count = num_blocks - len(hashes)
            hashes.extend(range(next_unique_hash, next_unique_hash + unique_count))
            next_unique_hash += unique_count
        rows.append(
            {
                "arrived_at": round(arrived_at, 9),
                "num_prefill_tokens": prefill_tokens,
                "num_decode_tokens": decode_tokens,
                "session_id": session_id,
                "block_hash_ids": "|".join(str(value) for value in hashes),
            }
        )
    return rows


def write_trace(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_run(
    *,
    offered_qps: float,
    arrival_span_seconds: float,
    request_metrics_path: Path,
    system_metrics_path: Path,
) -> dict[str, float | int]:
    requests = pd.read_csv(request_metrics_path)
    system = json.loads(system_metrics_path.read_text(encoding="utf-8"))
    throughput = system["throughput_metrics"]
    ttft = system["ttft_statistics"]
    e2e = system["request_e2e_time_statistics"]
    waiting = requests["request_waiting_time_total"].astype(float)
    duration = float(throughput["total_duration_seconds"])
    achieved_qps = float(throughput["requests_per_second"])
    return {
        "offered_qps": offered_qps,
        "requests": len(requests),
        "arrival_span_seconds": arrival_span_seconds,
        "total_duration_seconds": duration,
        "drain_seconds": max(0.0, duration - arrival_span_seconds),
        "achieved_qps": achieved_qps,
        "throughput_efficiency": achieved_qps / offered_qps,
        "tokens_per_second": float(throughput["tokens_per_second"]),
        "waiting_mean_ms": float(waiting.mean()),
        "waiting_p95_ms": float(waiting.quantile(0.95)),
        "ttft_p50_ms": float(ttft["p50"]),
        "ttft_p95_ms": float(ttft["p95"]),
        "ttft_p99_ms": float(ttft["p99"]),
        "e2e_p95_ms": float(e2e["p95"]),
    }


def resolve_run_dir(
    output_root: Path, scenario_name: str, seed: int
) -> Path:
    run_root = output_root / "deepseek_v3" / "online_serving"
    run_id = f"{scenario_name}__gc0__lw0__seed{seed}"
    run_dir = run_root / run_id
    if run_dir.exists():
        return run_dir
    # Metrics path normalization collapses repeated separators.
    candidates = list(run_root.glob(f"{scenario_name}*gc0*lw0*seed{seed}"))
    if len(candidates) != 1:
        raise RuntimeError(f"cannot resolve metrics directory for {scenario_name}")
    return candidates[0]


def classify_saturation(rows: list[dict[str, float | int]]) -> dict[str, object]:
    """Return the first QPS point with at least two independent knee signals."""
    ordered = sorted(rows, key=lambda row: float(row["offered_qps"]))
    if not ordered:
        raise ValueError("at least one result row is required")
    baseline_ttft = float(ordered[0]["ttft_p95_ms"])
    baseline_wait = max(float(ordered[0]["waiting_p95_ms"]), 1e-9)
    previous: dict[str, float | int] | None = None
    selected: dict[str, object] | None = None
    for row in ordered:
        slope = 1.0
        if previous is not None:
            offered_delta = float(row["offered_qps"]) - float(previous["offered_qps"])
            achieved_delta = float(row["achieved_qps"]) - float(previous["achieved_qps"])
            slope = achieved_delta / offered_delta if offered_delta > 0 else 0.0
        signals = {
            "efficiency_below_90pct": float(row["throughput_efficiency"]) < 0.90,
            "incremental_slope_below_50pct": previous is not None and slope < 0.50,
            "ttft_p95_at_least_2x_baseline": (
                float(row["ttft_p95_ms"]) >= 2.0 * baseline_ttft
            ),
            "waiting_p95_at_least_2x_baseline": (
                float(row["waiting_p95_ms"]) >= 2.0 * baseline_wait
                and float(row["waiting_p95_ms"]) > 1.0
            ),
        }
        row["incremental_throughput_slope"] = slope
        row["saturation_signal_count"] = sum(signals.values())
        if selected is None and sum(signals.values()) >= 2:
            selected = {
                "saturated_qps": float(row["offered_qps"]),
                "last_unsaturated_qps": (
                    float(previous["offered_qps"]) if previous is not None else None
                ),
                "signals": signals,
            }
        previous = row
    return {
        "classification": "bracketed" if selected is not None else "above_scan_range",
        "baseline_qps": float(ordered[0]["offered_qps"]),
        "baseline_ttft_p95_ms": baseline_ttft,
        "baseline_waiting_p95_ms": baseline_wait,
        "bracket": selected,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qps-grid", default="0.5,1,2,4,8")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--prefill-tokens", type=int, default=512)
    parser.add_argument("--decode-tokens", type=int, default=32)
    parser.add_argument("--prefix-reuse", type=float, default=0.5)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-blocks", type=int, default=64)
    parser.add_argument("--dummy-execution-ms", type=float, default=1.0)
    parser.add_argument("--profile", choices=("a_native", "b_native"), default="a_native")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "outputs/deepseek_v3_no_gc_saturation",
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-mechanism-only", action="store_true")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse completed request/system metrics for matching run IDs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.execute and not args.allow_mechanism_only:
        raise SystemExit("--execute requires --allow-mechanism-only")
    qps_grid = sorted(
        {float(value) for value in args.qps_grid.split(",") if value.strip()}
    )
    if not qps_grid or qps_grid[0] <= 0:
        raise SystemExit("--qps-grid must contain positive values")

    output_root = args.output_root.resolve()
    trace_root = output_root / "traces"
    profile = scenarios()[args.profile]
    runs: list[dict[str, object]] = []
    for qps in qps_grid:
        trace_rows = generate_poisson_trace(
            offered_qps=qps,
            num_requests=args.requests,
            num_sessions=args.sessions,
            prefill_tokens=args.prefill_tokens,
            decode_tokens=args.decode_tokens,
            prefix_reuse=args.prefix_reuse,
            block_size=args.block_size,
            seed=args.seed,
        )
        slug = qps_slug(qps)
        trace_path = trace_root / f"qps_{slug}.csv"
        write_trace(trace_path, trace_rows)
        scenario_name = f"saturation_{args.profile}_qps_{slug}"
        command = build_command(
            profile=profile,
            scenario_name=scenario_name,
            trace=trace_path,
            output_root=output_root,
            seed=args.seed,
            layerwise=False,
            gc_enabled=False,
            num_blocks=args.num_blocks,
            dummy_execution_ms=args.dummy_execution_ms,
        )
        # Saturation analysis consumes request/system metrics only. Avoid the
        # extra batch-metric merge and keep noisy per-token INFO logs out of the
        # orchestration pipe; both materially slow a multi-point pilot on Windows.
        command = [
            value
            for value in command
            if value != "--metrics_config_store_batch_metrics"
        ]
        runs.append(
            {
                "offered_qps": qps,
                "arrival_span_seconds": (
                    float(trace_rows[-1]["arrived_at"])
                    - float(trace_rows[0]["arrived_at"])
                ),
                "trace": str(trace_path),
                "trace_sha256": file_sha256(trace_path),
                "scenario_name": scenario_name,
                "command": command,
            }
        )

    manifest: dict[str, object] = {
        "status": "mechanism-only-uncalibrated",
        "provenance": provenance(),
        "design": {
            "arrival_process": "aggregate_poisson_matched_seed",
            "qps_grid": qps_grid,
            "requests_per_point": args.requests,
            "sessions": args.sessions,
            "prefill_tokens": args.prefill_tokens,
            "decode_tokens": args.decode_tokens,
            "prefix_reuse": args.prefix_reuse,
            "block_size": args.block_size,
            "seed": args.seed,
            "gc_enabled": False,
            "profile": args.profile,
            "num_blocks_per_dp_rank": args.num_blocks,
            "dummy_execution_ms": args.dummy_execution_ms,
        },
        "runs": runs,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "saturation_manifest.json"

    if not args.execute:
        manifest["execution"] = {"executed": False}
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Wrote dry-run manifest with {len(runs)} points to {manifest_path}")
        return 0

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "WANDB_DISABLED": "true",
        "VIDUR_DISABLE_WANDB": "1",
    }
    summary_rows: list[dict[str, float | int]] = []
    for index, run in enumerate(runs, start=1):
        scenario_name = str(run["scenario_name"])
        try:
            run_dir = resolve_run_dir(output_root, scenario_name, args.seed)
        except RuntimeError:
            run_dir = output_root / "deepseek_v3" / "online_serving" / "missing"
        complete = (
            (run_dir / "request_metrics.csv").exists()
            and (run_dir / "system_metrics.json").exists()
        )
        if args.resume and complete:
            print(
                f"[{index}/{len(runs)}] reuse offered_qps={run['offered_qps']}",
                flush=True,
            )
        else:
            print(
                f"[{index}/{len(runs)}] run offered_qps={run['offered_qps']}",
                flush=True,
            )
            completed = subprocess.run(
                run["command"],
                cwd=REPO_ROOT,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"QPS {run['offered_qps']} failed "
                    f"(rc={completed.returncode}):\n{completed.stderr[-4000:]}"
                )
            run_dir = resolve_run_dir(output_root, scenario_name, args.seed)
        request_path = run_dir / "request_metrics.csv"
        system_path = run_dir / "system_metrics.json"
        summary_rows.append(
            summarize_run(
                offered_qps=float(run["offered_qps"]),
                arrival_span_seconds=float(run["arrival_span_seconds"]),
                request_metrics_path=request_path,
                system_metrics_path=system_path,
            )
        )
        run["artifacts"] = {
            "request_metrics": {
                "path": str(request_path.relative_to(output_root)),
                "sha256": file_sha256(request_path),
            },
            "system_metrics": {
                "path": str(system_path.relative_to(output_root)),
                "sha256": file_sha256(system_path),
            },
        }

    saturation = classify_saturation(summary_rows)
    summary_path = output_root / "saturation_summary.csv"
    pd.DataFrame(summary_rows).sort_values("offered_qps").to_csv(
        summary_path, index=False
    )
    manifest["execution"] = {
        "executed": True,
        "completed_points": len(summary_rows),
        "summary": {
            "path": str(summary_path.relative_to(output_root)),
            "sha256": file_sha256(summary_path),
        },
        "saturation": saturation,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(json.dumps(saturation, indent=2, ensure_ascii=False))
    print(f"Wrote manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
