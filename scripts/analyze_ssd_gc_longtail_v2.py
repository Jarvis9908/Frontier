#!/usr/bin/env python3
"""Analyze v2 agent-GC experiment runs (design doc §13.6).

Reads the v2 manifest, loads per-run request metrics, classifies each
request as warm (near-full prefix hit) vs cold, pairs GC runs with their
no-GC twins (same trace/seed/QPS), and reports:
- per-cell warm/cold TTFT quantiles and system GC/cache statistics;
- paired Delta-TTFT quantiles (warm/cold), exposure-rate proxy, p99 ratio
  and relative goodput (no-GC warm p99 x 1.5 threshold).

Usage:
  python scripts/analyze_ssd_gc_longtail_v2.py
  python scripts/analyze_ssd_gc_longtail_v2.py --output-root outputs/experiments/ssd_gc_longtail_v2
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "ssd_gc_longtail_v2"

GOODPUT_FACTOR = 1.5
WARM_HIT_FRACTION = 0.9


def _run_dir(output_root: Path, model: str, run_id: str) -> Path | None:
    candidates = {
        run_id,
        run_id.replace(".", "_"),
        run_id.lower().replace(".", "_"),
    }
    for model_dir in output_root.iterdir():
        if not model_dir.is_dir():
            continue
        for workload_dir in model_dir.iterdir():
            if not workload_dir.is_dir():
                continue
            for candidate_name in candidates:
                candidate = workload_dir / candidate_name
                if candidate.is_dir():
                    return candidate
    return None


def _load_requests(run_dir: Path) -> list[dict]:
    path = run_dir / "request_metrics.csv"
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                row["_ttft"] = float(row["ttft"])
            except (KeyError, ValueError):
                continue
            try:
                row["_cached"] = int(float(row.get("request_cached_prefill_tokens", 0) or 0))
            except (KeyError, ValueError):
                row["_cached"] = 0
            rows.append(row)
    return rows


def _quantiles(values: list[float], ps=(50, 90, 99)) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    n = len(ordered)
    out = {}
    for p in ps:
        idx = min(int(n * p / 100), n - 1)
        out[f"p{p}"] = round(ordered[idx], 3)
    out["mean"] = round(statistics.mean(ordered), 3)
    out["n"] = len(ordered)
    return out


def _system_stats(run_dir: Path) -> dict:
    path = run_dir / "system_metrics.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        system = json.load(handle)
    out: dict = {}
    mem = system.get("memory_utilization_percent") or {}
    if isinstance(mem, dict):
        out["memory_utilization_pct"] = round(float(mem.get("MONOLITHIC", 0.0)), 2)
    tp = system.get("throughput_metrics") or {}
    for key in ("requests_per_second", "total_duration_seconds"):
        if tp.get(key) is not None:
            out[key] = round(float(tp[key]), 4)
    stats = system.get("multi_level_kv_cache_statistics") or {}
    for key in ("rps_load_count", "rps_store_count", "rps_load_time_ms", "rps_store_time_ms"):
        if stats.get(key) is not None:
            out[key] = round(float(stats[key]), 3)
    rps_gc = stats.get("rps_gc") or {}
    for key in (
        "ssd_gc_count",
        "ssd_gc_extra_load_ms",
        "ssd_gc_extreme_io_count",
        "ssd_gc_extreme_total_ms",
    ):
        if rps_gc.get(key) is not None:
            out[f"rps_{key}"] = round(float(rps_gc[key]), 3)
    return out


def _twin_key(cell: dict) -> tuple:
    return (
        cell["model"],
        int(cell["length"]),
        float(cell["hit_ratio"]),
        float(cell["util"]),
        int(cell["seed"]),
        cell["io_mode"],
        int(cell["num_servers"]),
        float(cell["bw_efficiency"]),
        cell["arrival_mode"],
    )


def _is_warm(row: dict, length: int, hit: float) -> bool:
    threshold = WARM_HIT_FRACTION * length * hit
    return row["_cached"] >= threshold


def analyze_cell(cell: dict, run_dir: Path, twin_dir: Path | None) -> dict:
    reqs = _load_requests(run_dir)
    length = int(cell["length"])
    hit = float(cell["hit_ratio"])
    m_ms = float(cell.get("m_ms") or 0.0)
    warm = [r for r in reqs if _is_warm(r, length, hit)]
    cold = [r for r in reqs if not _is_warm(r, length, hit)]

    row = dict(cell)
    row["n_requests"] = len(reqs)
    row["n_warm"] = len(warm)
    row["n_cold"] = len(cold)
    row["warm_share"] = round(len(warm) / max(len(reqs), 1), 4)
    for name, group in (("warm", warm), ("cold", cold)):
        q = _quantiles([r["_ttft"] for r in group])
        for k, v in q.items():
            row[f"ttft_{name}_{k}_ms"] = v
    row.update(_system_stats(run_dir))

    # Paired delta vs the no-GC twin (same trace order => same request index).
    if twin_dir is not None:
        twin_reqs = _load_requests(twin_dir)
        twin_by_id = {r.get("Request Id"): r for r in twin_reqs}
        deltas_warm = []
        deltas_cold = []
        for gc_r in reqs:
            base_r = twin_by_id.get(gc_r.get("Request Id"))
            if base_r is None:
                continue
            d = gc_r["_ttft"] - base_r["_ttft"]
            gc_warm = _is_warm(gc_r, length, hit)
            base_warm = _is_warm(base_r, length, hit)
            # Pair only requests whose warm/cold identity is stable across the
            # two runs; flipping requests (cache write timing shifts) would
            # otherwise create spurious +/- tens-of-seconds deltas.
            if gc_warm and base_warm:
                deltas_warm.append(d)
            elif not gc_warm and not base_warm:
                deltas_cold.append(d)
        for name, deltas in (("warm", deltas_warm), ("cold", deltas_cold)):
            q = _quantiles(deltas)
            for k, v in q.items():
                row[f"delta_ttft_{name}_{k}_ms"] = v
        # Exposure-rate proxy: warm request whose TTFT inflation is not
        # absorbed (>= max(10 ms, 0.5 * M)).
        # Exposure = TTFT inflation strictly exceeding one stall magnitude M
        # (a stall that was not absorbed). Using >= 0.5*M would count the
        # gc_fixed_overhead_ms=10 modelling overhead as "exposure" for the
        # optimized tier (M=10ms), inflating its exposure rate to ~0.3-0.9.
        threshold = max(10.0, m_ms)
        row["warm_exposed_count"] = sum(1 for d in deltas_warm if d > threshold)
        row["warm_exposure_rate"] = round(
            row["warm_exposed_count"] / max(len(deltas_warm), 1), 4
        )
        base_warm = [r for r in twin_reqs if _is_warm(r, length, hit)]
        if base_warm:
            base_warm_ttfts = sorted(r["_ttft"] for r in base_warm)
            n = len(base_warm_ttfts)
            base_p50 = base_warm_ttfts[min(int(n * 0.5), n - 1)]
            base_p99 = base_warm_ttfts[min(int(n * 0.99), n - 1)]
            row["baseline_warm_p50_ms"] = round(base_p50, 3)
            row["baseline_warm_p99_ms"] = round(base_p99, 3)
            if warm:
                gc_warm_ttfts = sorted(r["_ttft"] for r in warm)
                gc_p50 = gc_warm_ttfts[min(int(len(gc_warm_ttfts) * 0.5), len(gc_warm_ttfts) - 1)]
                gc_p99 = gc_warm_ttfts[min(int(len(gc_warm_ttfts) * 0.99), len(gc_warm_ttfts) - 1)]
                row["warm_p50_ratio"] = round(gc_p50 / max(base_p50, 1e-6), 3)
                row["warm_p99_ratio"] = round(gc_p99 / max(base_p99, 1e-6), 3)
                threshold_good = GOODPUT_FACTOR * base_p99
                row["goodput_warm_pct"] = round(
                    100.0 * sum(1 for t in gc_warm_ttfts if t <= threshold_good)
                    / len(gc_warm_ttfts),
                    2,
                )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", default=str(DEFAULT_OUTPUT_ROOT / "manifest.csv")
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"manifest not found: {manifest_path}")
        return
    output_root = Path(args.output_root)
    cells: list[dict] = []
    run_dirs: dict[str, Path] = {}
    with open(manifest_path, encoding="utf-8") as handle:
        for cell in csv.DictReader(handle):
            if cell.get("status") != "ok":
                continue
            run_dir = _run_dir(output_root, cell["model"], cell["run_id"])
            if run_dir is None:
                continue
            cells.append(cell)
            run_dirs[cell["run_id"]] = run_dir

    twin_by_key: dict[tuple, str] = {}
    for cell in cells:
        if cell["arm"] == "rps_nogc":
            twin_by_key[_twin_key(cell)] = cell["run_id"]

    rows = []
    for cell in cells:
        twin_run_id = twin_by_key.get(_twin_key(cell))
        twin_dir = run_dirs.get(twin_run_id) if twin_run_id else None
        rows.append(analyze_cell(cell, run_dirs[cell["run_id"]], twin_dir))

    if not rows:
        print("no completed runs found")
        return
    columns = sorted({k for row in rows for k in row})
    with open(output_root / "summary_metrics_v2.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})
    with open(output_root / "metrics_table_v2.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)
    print(f"analyzed {len(rows)} runs -> {output_root / 'summary_metrics_v2.csv'}")


if __name__ == "__main__":
    main()
