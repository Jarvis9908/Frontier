#!/usr/bin/env python3
"""Calibrate per-request simulated prefill service times.

Runs 2-request no-GC cells at ~5% utilization (negligible queueing) for both
models x four lengths, measures the TTFT p50, and writes
``outputs/experiments/ssd_gc_longtail/service_calibration.json``. The driver
loads this file to anchor QPS (qps = target_util / measured_service) and GC
intervals.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from experiment_ssd_gc_longtail import (  # noqa: E402
    NUM_BLOCKS_BY_LENGTH,
    OUTPUT_ROOT,
    SERVICE_SIM,
    WALL_PER_REQ,
    build_args,
)


def _calibrate(model: str, length: int) -> tuple[str, int, float]:
    n = 2
    qps = 0.05 / SERVICE_SIM[model][length]
    cell = {
        "phase": "calib",
        "model": model,
        "arm": "rps_gc",
        "length": length,
        "hit_ratio": 0.5,
        "tier": "no_gc",
        "freq": None,
        "wb_gb": None,
        "seed": 1,
        "policy": "wait_only",
        "util": 0.05,
        "io_mode": "rdma",
        "num_servers": 1,
        "num_blocks": NUM_BLOCKS_BY_LENGTH[length],
        "num_requests": n,
        "qps": qps,
        "run_id": f"calib_{model}_{length // 1024}k",
        "m_ms": None,
        "p_prob": None,
        "arrival_mode": "fixed",
        "estimated_wall_s": n * WALL_PER_REQ[model][length] + 15.0,
    }
    args = build_args(cell)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    log_path = OUTPUT_ROOT / f"{cell['run_id']}.calib.log"
    with open(log_path, "w", encoding="utf-8") as handle:
        subprocess.run(
            args,
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    run_dir = None
    for model_dir in OUTPUT_ROOT.iterdir():
        if not model_dir.is_dir():
            continue
        for workload_dir in model_dir.iterdir():
            if not workload_dir.is_dir():
                continue
            candidate = workload_dir / cell["run_id"]
            if candidate.is_dir():
                run_dir = candidate
                break
        if run_dir:
            break
    if run_dir is None:
        raise RuntimeError(f"calibration run dir not found for {cell['run_id']}")
    with open(run_dir / "request_metrics.csv", encoding="utf-8") as handle:
        ttfts = [float(r["ttft"]) for r in csv.DictReader(handle)]
    service_s = statistics.median(ttfts) / 1000.0
    print(f"calib {model} {length // 1024}K -> service {service_s:.1f} s", flush=True)
    return model, length, service_s


def main() -> None:
    jobs = [
        (model, length)
        for model in ("v4", "k3")
        for length in (32768, 131072, 524288, 1048576)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda job: _calibrate(*job), jobs))
    table: dict[str, dict[str, float]] = {}
    for model, length, service_s in results:
        table.setdefault(model, {})[str(length)] = round(service_s, 2)
    out_path = OUTPUT_ROOT / "service_calibration.json"
    out_path.write_text(
        json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(table, indent=2, ensure_ascii=False))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
