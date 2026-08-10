#!/usr/bin/env python3
"""Chain: wait for the main matrix to finish, then run the sensitivity batch
(--phase sens) and the full analysis automatically.

The sensitivity batch pushes the per-I/O extreme probability into the
observable regime (p in {1e-2, 5e-2, 5e-1} x M in {100, 1000} ms at
128K/1M x 95% hit x ~100 GC passes) so the four-tier GC effect can be
measured. Writes SENS_COMPLETED.json when done.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "ssd_gc_longtail"


def _non_terminal(manifest: Path, phases: tuple[str, ...] | None = None) -> int:
    if not manifest.exists():
        return 1
    pending = 0
    with open(manifest, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if phases is not None and row.get("phase") not in phases:
                continue
            if row.get("status") not in ("ok", "failed"):
                pending += 1
    return pending


def _wait(
    manifest: Path,
    phases: tuple[str, ...] | None,
    timeout_hours: float,
    label: str,
) -> None:
    deadline = time.time() + timeout_hours * 3600.0
    while True:
        pending = _non_terminal(manifest, phases)
        print(
            f"[chain] {label}: pending={pending} at "
            f"{time.strftime('%H:%M:%S')}",
            flush=True,
        )
        if pending == 0:
            return
        if time.time() > deadline:
            raise TimeoutError(f"{label} did not finish in {timeout_hours}h")
        time.sleep(60)


def _run_driver(phase: str, workers: int) -> None:
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    log_path = OUTPUT_ROOT / f"driver_{phase}.out.log"
    with open(log_path, "w", encoding="utf-8") as handle:
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "experiment_ssd_gc_longtail.py"),
                "--phase", phase,
                "--workers", str(workers),
                "--resume",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            check=True,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout-hours", type=float, default=12.0)
    args = parser.parse_args()

    manifest = OUTPUT_ROOT / "manifest.csv"
    print("[chain] waiting for main matrix to finish...", flush=True)
    _wait(manifest, ("p1_wide", "p1_focus", "p2", "p3"), args.timeout_hours, "main")

    print("[chain] launching sensitivity batch...", flush=True)
    _run_driver("sens", args.workers)

    print("[chain] waiting for sensitivity batch...", flush=True)
    _wait(manifest, ("sens",), args.timeout_hours, "sens")

    print("[chain] running full analysis...", flush=True)
    analyze = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "analyze_ssd_gc_longtail.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "analysis_returncode": analyze.returncode,
        "analysis_stdout_tail": analyze.stdout.strip().splitlines()[-5:],
    }
    with open(OUTPUT_ROOT / "SENS_COMPLETED.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
