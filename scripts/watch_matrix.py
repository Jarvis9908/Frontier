#!/usr/bin/env python3
"""Background watcher: waits for the experiment matrix to finish, then runs
the full analysis automatically.

Polls ``manifest.csv`` until every row is terminal (ok/failed) or the wall
timeout expires, then invokes ``analyze_ssd_gc_longtail.py`` and writes a
completion summary JSON next to the manifest.

Usage:
  python scripts/watch_matrix.py --manifest <path> [--timeout-hours 12]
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


def _status_counts(manifest: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with open(manifest, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            counts[row.get("status", "unknown")] = (
                counts.get(row.get("status", "unknown"), 0) + 1
            )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "outputs" / "experiments" / "ssd_gc_longtail" / "manifest.csv"),
    )
    parser.add_argument("--poll-interval", type=int, default=60)
    parser.add_argument("--timeout-hours", type=float, default=12.0)
    args = parser.parse_args()

    manifest = Path(args.manifest)
    output_root = manifest.parent
    analyze_script = REPO_ROOT / "scripts" / "analyze_ssd_gc_longtail.py"
    started = time.time()
    deadline = started + args.timeout_hours * 3600.0

    print(
        f"[watch] monitoring {manifest} (timeout {args.timeout_hours}h), "
        f"poll {args.poll_interval}s"
    )
    while True:
        counts: dict[str, int] = {}
        if manifest.exists():
            counts = _status_counts(manifest)
        pending = counts.get("pending", 0) + counts.get("unknown", 0)
        done = (
            manifest.exists()
            and counts.get("ok", 0) + counts.get("failed", 0) == sum(counts.values())
            and sum(counts.values()) > 0
        )
        timed_out = time.time() > deadline
        print(
            f"[watch] {time.strftime('%H:%M:%S')} counts={counts} "
            f"done={done} timed_out={timed_out}"
        )
        if done or timed_out:
            break
        time.sleep(args.poll_interval)

    summary: dict = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_seconds": round(time.time() - started, 1),
        "timed_out": timed_out,
        "status_counts": counts,
    }
    if done:
        summary["note"] = "matrix finished; running analysis"
    else:
        summary["note"] = "timeout reached; analyzing completed subset"

    print(f"[watch] {summary['note']}")
    analyze_result = subprocess.run(
        [sys.executable, str(analyze_script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    summary["analysis_returncode"] = analyze_result.returncode
    summary["analysis_stdout_tail"] = analyze_result.stdout.strip().splitlines()[-5:]
    if analyze_result.returncode != 0:
        summary["analysis_stderr_tail"] = analyze_result.stderr.strip().splitlines()[-10:]

    summary["artifacts"] = {
        "summary_metrics_csv": str(output_root / "summary_metrics.csv"),
        "metrics_table_json": str(output_root / "metrics_table.json"),
        "plots_dir": str(output_root / "plots"),
    }
    out_path = output_root / "COMPLETED.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"[watch] wrote {out_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
