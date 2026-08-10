#!/usr/bin/env python3
"""Analyze SSD-GC long-tail experiment runs (design doc §5).

Reads the driver manifest, computes per-run TTFT/TPOT quantiles, SLO
violation rates, throughput, and GC/cache statistics, and writes:
- summary_metrics.csv / metrics_table.json (one row per completed run);
- plots: TTFT ECDF (tier comparison), SLO-violation vs GC frequency,
  Phase-3 recovery bar chart.

Per-request bubble/exposed-load metrics require structured traces; matrix
runs are metrics-only by design, so those are computed on dedicated traced
runs (see scripts/phase0_*).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "ssd_gc_longtail"

SLO_MS = {32768: 2000, 131072: 4000, 524288: 8000, 1048576: 12000}


def _run_dir(output_root: Path, model: str, run_id: str) -> Path | None:
    candidates = {
        run_id,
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


def _request_ttfts(run_dir: Path) -> list[float]:
    path = run_dir / "request_metrics.csv"
    if not path.exists():
        return []
    values: list[float] = []
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                values.append(float(row["ttft"]))
            except (KeyError, ValueError):
                continue
    return values


def _quantiles(values: list[float], ps=(50, 95, 99)) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    out = {}
    n = len(ordered)
    for p in ps:
        idx = min(int(n * p / 100), n - 1)
        out[f"p{p}"] = round(ordered[idx], 3)
    out["mean"] = round(statistics.mean(ordered), 3)
    return out


def _system_stats(run_dir: Path) -> dict:
    path = run_dir / "system_metrics.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        system = json.load(handle)
    out: dict = {}
    ttft = system.get("ttft_statistics", {})
    if isinstance(ttft, dict):
        for key in ("p50", "p95", "p99"):
            if ttft.get(key) is not None:
                out[f"ttft_sys_{key}_ms"] = round(float(ttft[key]), 3)
    tpot = system.get("tpot_statistics", {})
    if isinstance(tpot, dict):
        for key in ("p50", "p95", "p99"):
            if tpot.get(key) is not None:
                out[f"tpot_sys_{key}_ms"] = round(float(tpot[key]), 3)
    for key in (
        "completed_requests",
        "completed_requests_per_second",
        "request_throughput",
        "simulation_duration_s",
    ):
        if system.get(key) is not None:
            out[key] = system[key]
    stats = system.get("multi_level_kv_cache_statistics", {}) or {}
    for key in (
        "rps_load_count",
        "rps_store_count",
        "rps_load_time_ms",
        "rps_store_time_ms",
    ):
        if stats.get(key) is not None:
            out[key] = round(float(stats[key]), 3)
    rps_gc = stats.get("rps_gc") or {}
    for key in (
        "ssd_gc_count",
        "ssd_gc_extra_load_ms",
        "ssd_gc_extra_store_ms",
        "ssd_gc_extreme_io_count",
        "ssd_gc_extreme_total_ms",
        "ssd_io_queue_depth_peak",
    ):
        if rps_gc.get(key) is not None:
            out[f"rps_{key}"] = round(float(rps_gc[key]), 3)
    return out


def _slo_violation_pct(ttfts: list[float], length: int) -> float:
    if not ttfts:
        return float("nan")
    limit = SLO_MS.get(length, 4000)
    return 100.0 * sum(1 for t in ttfts if t > limit) / len(ttfts)


def _relative_violation_pct(
    ttfts: list[float], baseline_p99: float, factor: float = 2.0
) -> float:
    if not ttfts or not baseline_p99 or baseline_p99 <= 0:
        return float("nan")
    limit = factor * baseline_p99
    return 100.0 * sum(1 for t in ttfts if t > limit) / len(ttfts)


def _baseline_key(cell: dict) -> tuple:
    return (
        cell["model"],
        int(cell["length"]),
        float(cell["hit_ratio"]),
        int(cell["seed"]),
        float(cell["util"]),
        cell["io_mode"],
        int(cell["num_servers"]),
        cell["policy"],
    )


def analyze_row(cell: dict, run_dir: Path, baseline_p99: float | None) -> dict:
    ttfts = _request_ttfts(run_dir)
    row = dict(cell)
    row["n_requests"] = len(ttfts)
    row["ttft_p50_ms"] = _quantiles(ttfts).get("p50")
    row["ttft_p95_ms"] = _quantiles(ttfts).get("p95")
    row["ttft_p99_ms"] = _quantiles(ttfts).get("p99")
    row["slo_abs_violation_pct"] = round(
        _slo_violation_pct(ttfts, int(cell["length"])), 3
    )
    if baseline_p99 is not None:
        row["slo_rel_violation_pct_2x"] = round(
            _relative_violation_pct(ttfts, baseline_p99), 3
        )
        row["ttft_p99_over_baseline"] = round(
            (row["ttft_p99_ms"] or 0) / baseline_p99, 3
        )
        row["baseline_p99_ms"] = round(baseline_p99, 3)
    row.update(_system_stats(run_dir))
    return row


def _ecdf(values: list[float]):
    ordered = sorted(values)
    n = len(ordered)
    return ordered, [i / max(n, 1) for i in range(1, n + 1)]


def plot_ttft_cdf(rows: list[dict], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    shown = 0
    for row in rows:
        if row["tier"] not in ("no_gc", "baseline", "overall"):
            continue
        if int(row["length"]) not in (131072, 1048576):
            continue
        run_dir = _run_dir(DEFAULT_OUTPUT_ROOT, row["model"], row["run_id"])
        if run_dir is None:
            continue
        ttfts = _request_ttfts(run_dir)
        if not ttfts:
            continue
        x, y = _ecdf(ttfts)
        label = (
            f"{row['model']} {int(row['length']) // 1024}k "
            f"h{int(float(row['hit_ratio']) * 100)}% {row['tier']}"
        )
        ax.plot(x, y, label=label, linewidth=1.4)
        shown += 1
        if shown >= 12:
            break
    ax.set_xlabel("TTFT (ms)")
    ax.set_ylabel("CDF")
    ax.set_title("TTFT ECDF by scenario (representative cells)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "ttft_cdf.png", dpi=120)
    plt.close(fig)


def plot_slo_vs_freq(rows: list[dict], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    seen = set()
    for row in rows:
        if row["phase"] != "p1_wide" or row["arm"] != "rps_gc":
            continue
        key = (row["model"], int(row["length"]), float(row["hit_ratio"]))
        if key in seen:
            continue
        seen.add(key)
        subset = [
            r
            for r in rows
            if r["phase"] == "p1_wide"
            and r["arm"] == "rps_gc"
            and (r["model"], int(r["length"]), float(r["hit_ratio"])) == key
            and r["freq"]
        ]
        subset.sort(key=lambda r: int(r["freq"]))
        freqs = [int(r["freq"]) for r in subset]
        viol = [
            float(
                r.get("slo_rel_violation_pct_2x")
                if r.get("slo_rel_violation_pct_2x") is not None
                else r.get("slo_abs_violation_pct")
                or 0
            )
            for r in subset
        ]
        ax.plot(
            freqs,
            viol,
            marker="o",
            label=f"{key[0]} {key[1] // 1024}k h{int(key[2] * 100)}%",
        )
    ax.set_xlabel("GC passes per run")
    ax.set_ylabel("SLO violation (%)")
    ax.set_title("SLO violation vs GC frequency (p1_wide, arm A)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "slo_vs_freq.png", dpi=120)
    plt.close(fig)


def plot_recovery_p3(rows: list[dict], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    labels = []
    values = []
    for row in sorted(
        [r for r in rows if r["phase"] == "p3"],
        key=lambda r: (r["model"], r["tier"], r["policy"]),
    ):
        p50 = row.get("ttft_p50_ms")
        if p50 is None:
            continue
        labels.append(f"{row['model']} {int(row['length']) // 1024}k\n{row['tier']}\n{row['policy']}")
        values.append(float(p50))
    if values:
        ax.bar(range(len(values)), values)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, fontsize=6, rotation=60, ha="right")
        ax.set_ylabel("hit TTFT p50 (ms)")
        ax.set_title("Phase 3: recovery policy comparison (all cells)")
        fig.tight_layout()
        fig.savefig(out_dir / "recovery_p3.png", dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_OUTPUT_ROOT / "manifest.csv"),
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--plots-dir", default=str(DEFAULT_OUTPUT_ROOT / "plots"))
    args = parser.parse_args()

    out_dir = Path(args.plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells: list[dict] = []
    run_dirs: dict[str, Path] = {}
    with open(args.manifest, encoding="utf-8") as handle:
        for cell in csv.DictReader(handle):
            if cell.get("status") != "ok":
                continue
            run_dir = _run_dir(Path(args.output_root), cell["model"], cell["run_id"])
            if run_dir is None:
                continue
            cells.append(cell)
            run_dirs[cell["run_id"]] = run_dir

    # Relative SLO baselines: no-GC p99 per (model, length, hit, seed, ...).
    baseline_p99: dict[tuple, float] = {}
    for cell in cells:
        if cell["tier"] == "no_gc" or cell["arm"] == "rps_nogc":
            ttfts = _request_ttfts(run_dirs[cell["run_id"]])
            if ttfts:
                baseline_p99[_baseline_key(cell)] = sorted(ttfts)[
                    min(int(len(ttfts) * 0.99), len(ttfts) - 1)
                ]

    rows = [
        analyze_row(cell, run_dirs[cell["run_id"]], baseline_p99.get(_baseline_key(cell)))
        for cell in cells
    ]

    if not rows:
        print("no completed runs found")
        return
    columns = sorted({k for row in rows for k in row})
    with open(Path(args.output_root) / "summary_metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})
    with open(Path(args.output_root) / "metrics_table.json", "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)

    plot_ttft_cdf(rows, out_dir)
    plot_slo_vs_freq(rows, out_dir)
    plot_recovery_p3(rows, out_dir)
    print(f"analyzed {len(rows)} runs -> {Path(args.output_root) / 'summary_metrics.csv'}")
    print(f"plots -> {out_dir}")


if __name__ == "__main__":
    main()
