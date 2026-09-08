#!/usr/bin/env python3
"""Run the progressive scalar SSD/RPS tail-latency experiment matrix.

This driver keeps the original probabilistic four-arm experiment (G0) and
adds deterministic sensitivity groups whose only changed factor is the
per-read tail latency.  No model-layer mask is used: a tail-affected RPS
layer charges the selected tail delta for every registered RDMA chunk in
that layer.

The driver reuses the original experiment's simulator command builder and
per-run parser, but writes one directory per tail group so each group can be
resumed and inspected independently.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from scripts import experiment_ssd_analytic_recompute_h90 as base


REPO_ROOT = Path(__file__).resolve().parents[1]


TAIL_GROUPS: dict[str, dict[str, Any]] = {
    "g0": {
        "name": "original_probability",
        "mode": "probabilistic_controlled_forced_online",
        "description": "原始概率四档；controlled 保持 p_gc，online 沿用 p_gc=1 压力口径。",
        "arms": (
            {"arm": "avg", "p_gc": 0.0, "ssd_latency_ms": 0.065},
            {"arm": "p999", "p_gc": 0.001, "ssd_latency_ms": 0.400},
            {"arm": "p9999", "p_gc": 0.0001, "ssd_latency_ms": 0.600},
            {"arm": "p99999", "p_gc": 0.00001, "ssd_latency_ms": 1.000},
        ),
    },
    "g1": {
        "name": "low_tail",
        "mode": "forced_scalar_latency",
        "description": "低尾：仍低于 32K V4 的典型 recompute 触发边界。",
        "arms": (
            {"arm": "avg", "p_gc": 0.0, "ssd_latency_ms": 0.065},
            {"arm": "p999", "p_gc": 1.0, "ssd_latency_ms": 2.0},
            {"arm": "p9999", "p_gc": 1.0, "ssd_latency_ms": 4.0},
            {"arm": "p99999", "p_gc": 1.0, "ssd_latency_ms": 8.0},
        ),
    },
    "g2": {
        "name": "transition_tail",
        "mode": "forced_scalar_latency",
        "description": "过渡尾：跨越典型触发边界，观察 LOAD/RECOMPUTE 分界。",
        "arms": (
            {"arm": "avg", "p_gc": 0.0, "ssd_latency_ms": 0.065},
            {"arm": "p999", "p_gc": 1.0, "ssd_latency_ms": 8.0},
            {"arm": "p9999", "p_gc": 1.0, "ssd_latency_ms": 16.0},
            {"arm": "p99999", "p_gc": 1.0, "ssd_latency_ms": 32.0},
        ),
    },
    "g3": {
        "name": "high_tail",
        "mode": "forced_scalar_latency",
        "description": "高尾：明确制造 recompute 收益区间。",
        "arms": (
            {"arm": "avg", "p_gc": 0.0, "ssd_latency_ms": 0.065},
            {"arm": "p999", "p_gc": 1.0, "ssd_latency_ms": 32.0},
            {"arm": "p9999", "p_gc": 1.0, "ssd_latency_ms": 64.0},
            {"arm": "p99999", "p_gc": 1.0, "ssd_latency_ms": 128.0},
        ),
    },
    "g4": {
        "name": "extreme_tail",
        "mode": "forced_scalar_latency",
        "description": "极高尾：验证算法收益上限和 mixed path 稳定性。",
        "arms": (
            {"arm": "avg", "p_gc": 0.0, "ssd_latency_ms": 0.065},
            {"arm": "p999", "p_gc": 1.0, "ssd_latency_ms": 128.0},
            {"arm": "p9999", "p_gc": 1.0, "ssd_latency_ms": 256.0},
            {"arm": "p99999", "p_gc": 1.0, "ssd_latency_ms": 512.0},
        ),
    },
}


def _run_id(cell: dict[str, Any]) -> str:
    return (
        f"{cell['phase']}_{cell['tail_group']}_{cell['model']}_"
        f"{cell['length'] // 1024}k_{cell['arm']}_{cell['strategy']}"
        f"_s{cell['run_seed']}"
    )


def build_matrix(
    phase: str,
    tail_group: str,
    *,
    predictor_recall: float,
) -> list[dict[str, Any]]:
    if phase == "controlled":
        num_requests = 2
    elif phase == "online_stress":
        num_requests = 31
    else:
        raise ValueError(phase)

    group = TAIL_GROUPS[tail_group]
    cells: list[dict[str, Any]] = []
    for model in ("v4", "k3"):
        for length in base.LENGTHS:
            if phase == "controlled":
                interval_s, warmup_gap_s = base._controlled_schedule(model, length)
            else:
                interval_s, warmup_gap_s = base._online_schedule(model, length)
            for arm_config in group["arms"]:
                arm = str(arm_config["arm"])
                gc_seed = base.stable_seed("gc", tail_group, model, length, arm)
                strategies = [("wait_only", 1)] + [
                    ("analytic", seed) for seed in (1, 2, 3)
                ]
                for strategy, run_seed in strategies:
                    predictor_seed = base.stable_seed(
                        "predictor", tail_group, model, length, arm, run_seed
                    )
                    if phase == "online_stress":
                        p_gc = 0.0 if arm == "avg" else 1.0
                    else:
                        p_gc = float(arm_config["p_gc"])
                    cell = {
                        "phase": phase,
                        "tail_group": tail_group,
                        "tail_group_name": group["name"],
                        "tail_mode": group["mode"],
                        "model": model,
                        "length": length,
                        "arm": arm,
                        "p_gc": p_gc,
                        "ssd_latency_ms": float(arm_config["ssd_latency_ms"]),
                        "actual_tail_latency_ms": float(
                            arm_config["ssd_latency_ms"]
                        ),
                        "predictor_recall": float(predictor_recall),
                        "strategy": strategy,
                        "run_seed": run_seed,
                        "workload_seed": base.WORKLOAD_SEED,
                        "gc_seed": gc_seed,
                        "predictor_seed": predictor_seed,
                        "policy_seed": base.stable_seed(
                            "policy", tail_group, model, length, arm, run_seed
                        ),
                        "num_requests": num_requests,
                        "interval_s": interval_s,
                        "warmup_gap_s": warmup_gap_s,
                        "num_blocks": base.CAPACITY_BLOCKS[length],
                        "capacity_model": "explicit_simulation_pool",
                        "cache_residency_model": "forced_rps_prefix_source",
                        "physical_hbm_validation": False,
                        "target_utilization": (
                            0.25 if phase == "online_stress" else None
                        ),
                    }
                    cell["run_id"] = _run_id(cell)
                    cells.append(cell)
    return cells


def _load_existing(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.exists():
        return {}
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        return {
            row["run_id"]: row
            for row in csv.DictReader(handle)
            if row.get("run_id")
        }


def _load_result(root: Path, run_id: str) -> dict[str, Any] | None:
    path = root / "runs" / run_id / "per_run.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _run_cells(
    cells: list[dict[str, Any]],
    root: Path,
    *,
    workers: int,
    timeout_s: float,
    deadline: float,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not cells:
        return results
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for cell in cells:
            if time.perf_counter() >= deadline:
                break
            futures[pool.submit(base._run_cell, cell, root, timeout_s)] = cell
        for future in as_completed(futures):
            cell = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # pragma: no cover - defensive runner path
                result = dict(cell)
                result.update({"status": "failed", "error": repr(exc), "wall_s": 0.0})
            results.append(result)
            status = result.get("status")
            print(
                f"[{status}] {result['run_id']} "
                f"wall={result.get('wall_s', 0)}s "
                f"recompute={result.get('recompute_count', 0)} "
                f"missing={result.get('missing_load_start_count', 0)}",
                flush=True,
            )
    return results


def _write_group_report(
    root: Path,
    group_id: str,
    results: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    *,
    predictor_recall: float,
    online_skipped: str | None,
) -> None:
    group = TAIL_GROUPS[group_id]
    controlled = [row for row in summaries if row["phase"] == "controlled"]
    online = [row for row in summaries if row["phase"] == "online_stress"]
    ok = sum(row.get("status") == "ok" for row in results)
    missing = sum(int(row.get("missing_load_start_count", 0) or 0) for row in results)
    recompute_rows = [
        row for row in results
        if row.get("strategy") == "analytic" and row.get("status") == "ok"
    ]
    audit = {
        "analytic_runs": len(recompute_rows),
        "recompute_count_total": sum(
            int(row.get("recompute_count", 0) or 0) for row in recompute_rows
        ),
        "load_count_total": sum(
            int(row.get("load_count", 0) or 0) for row in recompute_rows
        ),
        "prediction_miss_count_total": sum(
            int(row.get("prediction_miss_count", 0) or 0)
            for row in recompute_rows
        ),
        "prediction_miss_forced_load_count_total": sum(
            int(row.get("prediction_miss_forced_load_count", 0) or 0)
            for row in recompute_rows
        ),
        "no_tail_forced_load_count_total": sum(
            int(row.get("no_tail_forced_load_count", 0) or 0)
            for row in recompute_rows
        ),
        "actual_gc_count_total": sum(
            int(row.get("actual_gc_count", 0) or 0) for row in recompute_rows
        ),
        "predicted_gc_count_total": sum(
            int(row.get("predicted_gc_count", 0) or 0) for row in recompute_rows
        ),
        "missing_load_start_count_total": missing,
    }
    (root / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# SSD tail latency group experiment",
        "",
        f"- group: `{group_id}` / `{group['name']}`",
        f"- mode: `{group['mode']}`",
        f"- predictor recall: `{predictor_recall}`",
        f"- result: `{ok}/{len(results)}` runs succeeded",
        f"- description: {group['description']}",
        "",
        "## Four latency arms",
        "",
        "| arm | p_gc controlled | latency (ms) |",
        "|---|---:|---:|",
    ]
    for arm in group["arms"]:
        lines.append(
            f"| {arm['arm']} | {arm['p_gc']} | {arm['ssd_latency_ms']} |"
        )
    lines += [
        "",
        "## Controlled results",
        "",
        "| model | length | arm | wait TTFT (ms) | analytic TTFT (ms) | improvement |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for model in ("v4", "k3"):
        for length in base.LENGTHS:
            for arm in ("avg", "p999", "p9999", "p99999"):
                wait = next(
                    (
                        row for row in controlled
                        if row["model"] == model
                        and row["length_tokens"] == length
                        and row["arm"] == arm
                        and row["strategy"] == "wait_only"
                    ),
                    None,
                )
                analytic = next(
                    (
                        row for row in controlled
                        if row["model"] == model
                        and row["length_tokens"] == length
                        and row["arm"] == arm
                        and row["strategy"] == "analytic"
                    ),
                    None,
                )
                if wait is None and analytic is None:
                    continue
                wait_value = "-" if wait is None else f"{wait['mean_ttft_ms']:.3f}"
                analytic_value = (
                    "-" if analytic is None else f"{analytic['mean_ttft_ms']:.3f}"
                )
                improvement = (
                    "-"
                    if analytic is None or analytic["improvement_pct"] is None
                    else f"{analytic['improvement_pct']:.2f}%"
                )
                lines.append(
                    f"| {model} | {length // 1024}K | {arm} | "
                    f"{wait_value} | {analytic_value} | {improvement} |"
                )
    lines += [
        "",
        "## Online stress results",
        "",
    ]
    if online_skipped:
        lines.append(f"online stress skipped: {online_skipped}")
    elif not online:
        lines.append("online stress produced no rows.")
    else:
        lines += [
            "| model | length | arm | wait p50/p95/p99 | analytic p50/p95/p99 | improvement |",
            "|---|---:|---|---:|---:|---:|",
        ]
        for model in ("v4", "k3"):
            for length in base.LENGTHS:
                for arm in ("p999", "p9999", "p99999"):
                    wait = next(
                        (
                            row for row in online
                            if row["model"] == model
                            and row["length_tokens"] == length
                            and row["arm"] == arm
                            and row["strategy"] == "wait_only"
                        ),
                        None,
                    )
                    analytic = next(
                        (
                            row for row in online
                            if row["model"] == model
                            and row["length_tokens"] == length
                            and row["arm"] == arm
                            and row["strategy"] == "analytic"
                        ),
                        None,
                    )
                    if wait is None and analytic is None:
                        continue

                    def triplet(row: dict[str, Any] | None) -> str:
                        if row is None:
                            return "-"
                        return "/".join(
                            f"{row[key]:.3f}"
                            for key in ("p50_ttft_ms", "p95_ttft_ms", "p99_ttft_ms")
                        )

                    improvement = (
                        "-"
                        if analytic is None or analytic["improvement_pct"] is None
                        else f"{analytic['improvement_pct']:.2f}%"
                    )
                    lines.append(
                        f"| {model} | {length // 1024}K | {arm} | "
                        f"{triplet(wait)} | {triplet(analytic)} | {improvement} |"
                    )
    lines += [
        "",
        "## Audit",
        "",
        f"- analytic runs: `{audit['analytic_runs']}`",
        f"- recompute decisions: `{audit['recompute_count_total']}`",
        f"- load decisions: `{audit['load_count_total']}`",
        f"- prediction misses: `{audit['prediction_miss_count_total']}` "
        f"(forced LOAD: `{audit['prediction_miss_forced_load_count_total']}`); "
        f"no-tail forced LOAD: `{audit['no_tail_forced_load_count_total']}`",
        f"- actual GC observations: `{audit['actual_gc_count_total']}`",
        f"- predicted GC observations: `{audit['predicted_gc_count_total']}`",
        f"- missing load starts: `{audit['missing_load_start_count_total']}`",
        "",
        "TTFT is request arrival to prefill completion. "
        "`ttft_multi_level_load` is only the serial load component; "
        "the primary comparison is total TTFT.",
        "",
        "Detailed data: `manifest.csv`, `summary_metrics.csv`, "
        "`runs/*/per_run.json`, and `audit.json`.",
        "",
    ]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _aggregate_analysis(
    root: Path,
    all_results: list[dict[str, Any]],
    all_summaries: list[dict[str, Any]],
    group_ids: list[str],
) -> None:
    rows: list[dict[str, Any]] = []
    online_rows: list[dict[str, Any]] = []
    for group_id in group_ids:
        group_results = [row for row in all_results if row.get("tail_group") == group_id]
        group_summaries = [
            row for row in all_summaries if row.get("tail_group") == group_id
        ]
        controlled = [
            row for row in group_summaries if row["phase"] == "controlled"
        ]
        wait_lookup = {
            (row["model"], row["length_tokens"], row["arm"]): row["mean_ttft_ms"]
            for row in controlled
            if row["strategy"] == "wait_only"
        }
        for row in controlled:
            if row["strategy"] != "analytic":
                continue
            key = (row["model"], row["length_tokens"], row["arm"])
            analytic_runs = [
                result for result in group_results
                if result.get("phase") == "controlled"
                and result.get("model") == row["model"]
                and result.get("length") == row["length_tokens"]
                and result.get("arm") == row["arm"]
                and result.get("strategy") == "analytic"
            ]
            rows.append(
                {
                    "tail_group": group_id,
                    "tail_group_name": TAIL_GROUPS[group_id]["name"],
                    "model": row["model"],
                    "length_tokens": row["length_tokens"],
                    "arm": row["arm"],
                    "wait_ttft_ms": wait_lookup.get(key),
                    "analytic_ttft_ms": row["mean_ttft_ms"],
                    "improvement_pct": row["improvement_pct"],
                    "analytic_run_count": len(analytic_runs),
                    "mean_recompute_count": statistics.mean(
                        [int(item.get("recompute_count", 0) or 0) for item in analytic_runs]
                    ) if analytic_runs else None,
                    "mean_load_count": statistics.mean(
                        [int(item.get("load_count", 0) or 0) for item in analytic_runs]
                    ) if analytic_runs else None,
                    "missing_load_start_count": sum(
                        int(item.get("missing_load_start_count", 0) or 0)
                        for item in analytic_runs
                    ),
                    "actual_gc_count": statistics.mean(
                        [int(item.get("actual_gc_count", 0) or 0) for item in analytic_runs]
                    ) if analytic_runs else None,
                    "predicted_gc_count": statistics.mean(
                        [int(item.get("predicted_gc_count", 0) or 0) for item in analytic_runs]
                    ) if analytic_runs else None,
                }
            )

        online = [
            row for row in group_summaries if row["phase"] == "online_stress"
        ]
        online_wait_lookup = {
            (row["model"], row["length_tokens"], row["arm"]): row
            for row in online
            if row["strategy"] == "wait_only"
        }
        for row in online:
            if row["strategy"] != "analytic" or row["arm"] == "avg":
                continue
            key = (row["model"], row["length_tokens"], row["arm"])
            wait_row = online_wait_lookup.get(key)
            analytic_runs = [
                result for result in group_results
                if result.get("phase") == "online_stress"
                and result.get("model") == row["model"]
                and result.get("length") == row["length_tokens"]
                and result.get("arm") == row["arm"]
                and result.get("strategy") == "analytic"
            ]
            online_rows.append(
                {
                    "tail_group": group_id,
                    "tail_group_name": TAIL_GROUPS[group_id]["name"],
                    "model": row["model"],
                    "length_tokens": row["length_tokens"],
                    "arm": row["arm"],
                    "wait_mean_ttft_ms": (
                        wait_row["mean_ttft_ms"] if wait_row else None
                    ),
                    "analytic_mean_ttft_ms": row["mean_ttft_ms"],
                    "wait_p50_ttft_ms": wait_row["p50_ttft_ms"] if wait_row else None,
                    "wait_p95_ttft_ms": wait_row["p95_ttft_ms"] if wait_row else None,
                    "wait_p99_ttft_ms": wait_row["p99_ttft_ms"] if wait_row else None,
                    "analytic_p50_ttft_ms": row["p50_ttft_ms"],
                    "analytic_p95_ttft_ms": row["p95_ttft_ms"],
                    "analytic_p99_ttft_ms": row["p99_ttft_ms"],
                    "improvement_pct": row["improvement_pct"],
                    "analytic_run_count": len(analytic_runs),
                    "mean_recompute_count": statistics.mean(
                        [
                            int(item.get("recompute_count", 0) or 0)
                            for item in analytic_runs
                        ]
                    ) if analytic_runs else None,
                    "missing_load_start_count": sum(
                        int(item.get("missing_load_start_count", 0) or 0)
                        for item in analytic_runs
                    ),
                }
            )

    if rows:
        with (root / "aggregate_controlled.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    if online_rows:
        with (root / "aggregate_online.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(online_rows[0]))
            writer.writeheader()
            writer.writerows(online_rows)

    group_stats: list[dict[str, Any]] = []
    for group_id in group_ids:
        group_rows = [row for row in rows if row["tail_group"] == group_id]
        improvements = [
            float(row["improvement_pct"])
            for row in group_rows
            if row["improvement_pct"] is not None
        ]
        group_stats.append(
            {
                "tail_group": group_id,
                "tail_group_name": TAIL_GROUPS[group_id]["name"],
                "cells": len(group_rows),
                "cells_with_positive_improvement": sum(value > 0 for value in improvements),
                "mean_improvement_pct": statistics.mean(improvements)
                if improvements else None,
                "max_improvement_pct": max(improvements) if improvements else None,
                "mean_recompute_count": statistics.mean(
                    [float(row["mean_recompute_count"]) for row in group_rows
                     if row["mean_recompute_count"] is not None]
                ) if any(row["mean_recompute_count"] is not None for row in group_rows) else None,
                "missing_load_start_count": sum(
                    int(row["missing_load_start_count"] or 0) for row in group_rows
                ),
            }
        )

    online_group_stats: list[dict[str, Any]] = []
    for group_id in group_ids:
        group_rows = [
            row for row in online_rows if row["tail_group"] == group_id
        ]
        improvements = [
            float(row["improvement_pct"])
            for row in group_rows
            if row["improvement_pct"] is not None
        ]
        recompute_values = [
            float(row["mean_recompute_count"])
            for row in group_rows
            if row["mean_recompute_count"] is not None
        ]
        online_group_stats.append(
            {
                "tail_group": group_id,
                "tail_group_name": TAIL_GROUPS[group_id]["name"],
                "cells": len(group_rows),
                "cells_with_positive_improvement": sum(
                    value > 0 for value in improvements
                ),
                "mean_improvement_pct": statistics.mean(improvements)
                if improvements else None,
                "max_improvement_pct": max(improvements)
                if improvements else None,
                "min_improvement_pct": min(improvements)
                if improvements else None,
                "mean_recompute_count": statistics.mean(recompute_values)
                if recompute_values else None,
                "missing_load_start_count": sum(
                    int(row["missing_load_start_count"] or 0)
                    for row in group_rows
                ),
            }
        )
    (root / "aggregate_analysis.json").write_text(
        json.dumps(
            {
                "group_stats": group_stats,
                "controlled_rows": rows,
                "online_group_stats": online_group_stats,
                "online_rows": online_rows,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Progressive SSD tail-latency experiment analysis",
        "",
        "| group | cells | positive-improvement cells | mean improvement | max improvement | mean recompute | missing loads |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for stat in group_stats:
        fmt = lambda value: "-" if value is None else f"{value:.3f}"
        lines.append(
            f"| {stat['tail_group']} ({stat['tail_group_name']}) | "
            f"{stat['cells']} | {stat['cells_with_positive_improvement']} | "
            f"{fmt(stat['mean_improvement_pct'])}% | "
            f"{fmt(stat['max_improvement_pct'])}% | "
            f"{fmt(stat['mean_recompute_count'])} | "
            f"{stat['missing_load_start_count']} |"
        )
    lines += [
        "",
        "Interpretation: G0 is the original probabilistic reference. G1-G4 use "
        "deterministic scalar tail injection so the algorithm sees actual tail "
        "events; their arm labels preserve the four-arm ordering but are not "
        "empirical percentile estimates.",
        "",
        "Detailed paired rows are in `aggregate_controlled.csv`.",
        "",
        "## Online stress aggregate",
        "",
        "| group | cells | positive-improvement cells | mean improvement | max improvement | min improvement | mean recompute | missing loads |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stat in online_group_stats:
        fmt = lambda value: "-" if value is None else f"{value:.3f}"
        lines.append(
            f"| {stat['tail_group']} ({stat['tail_group_name']}) | "
            f"{stat['cells']} | {stat['cells_with_positive_improvement']} | "
            f"{fmt(stat['mean_improvement_pct'])}% | "
            f"{fmt(stat['max_improvement_pct'])}% | "
            f"{fmt(stat['min_improvement_pct'])}% | "
            f"{fmt(stat['mean_recompute_count'])} | "
            f"{stat['missing_load_start_count']} |"
        )
    lines += [
        "",
        "Online improvement is computed from mean request TTFT; p50/p95/p99 "
        "paired values are in the per-group reports and `aggregate_online.csv`.",
        "",
    ]
    (root / "aggregate_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "experiments" / "ssd_tail_latency_groups",
    )
    parser.add_argument("--groups", default=",".join(TAIL_GROUPS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget-hours", type=float, default=12.0)
    parser.add_argument("--per-run-timeout-s", type=float, default=1800.0)
    parser.add_argument("--memory-guard-gb", type=float, default=8.0)
    parser.add_argument("--predictor-recall", type=float, default=base.PREDICTOR_RECALL)
    parser.add_argument("--controlled-only", action="store_true")
    parser.add_argument("--skip-online", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if not 0.0 <= args.predictor_recall <= 1.0:
        parser.error("--predictor-recall must be in [0, 1]")

    group_ids = [item.strip() for item in str(args.groups).split(",") if item.strip()]
    unknown = [item for item in group_ids if item not in TAIL_GROUPS]
    if unknown:
        parser.error(f"unknown groups: {', '.join(unknown)}")

    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    deadline = started + float(args.budget_hours) * 3600.0
    all_results: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    group_status: dict[str, dict[str, Any]] = {}

    for group_id in group_ids:
        group_root = root / group_id
        group_root.mkdir(parents=True, exist_ok=True)
        manifest_path = group_root / "manifest.csv"
        existing = _load_existing(manifest_path) if args.resume else {}
        controlled_cells = build_matrix(
            "controlled", group_id, predictor_recall=args.predictor_recall
        )
        if args.limit:
            controlled_cells = controlled_cells[: args.limit]

        def resume_has_ok_result(cell: dict[str, Any]) -> bool:
            if not args.resume:
                return False
            if existing.get(cell["run_id"], {}).get("status") == "ok":
                return True
            # If a process was interrupted after writing per_run.json but
            # before the group manifest was flushed, resume from that durable
            # artifact instead of rerunning the cell.
            old = _load_result(group_root, cell["run_id"])
            return old is not None and old.get("status") == "ok"

        pending = [
            cell for cell in controlled_cells
            if not resume_has_ok_result(cell)
        ]
        print(
            f"[{group_id}] controlled matrix={len(controlled_cells)} "
            f"pending={len(pending)}",
            flush=True,
        )
        results = _run_cells(
            pending,
            group_root,
            workers=args.workers,
            timeout_s=args.per_run_timeout_s,
            deadline=deadline,
        )
        for cell in controlled_cells:
            if any(row.get("run_id") == cell["run_id"] for row in results):
                continue
            old = _load_result(group_root, cell["run_id"])
            if old is not None:
                results.append(old)
            elif cell["run_id"] in existing:
                results.append(dict(existing[cell["run_id"]]))
        base._write_manifest(manifest_path, results)

        controlled_ok = (
            len(results) == len(controlled_cells)
            and all(row.get("status") == "ok" for row in results)
        )
        online_skipped: str | None = None
        phases = ["controlled"]

        if args.controlled_only or args.skip_online:
            online_skipped = "CLI requested no online phase."
        elif not controlled_ok:
            online_skipped = "controlled matrix did not fully succeed."
        elif time.perf_counter() >= deadline:
            online_skipped = "soft budget exhausted before online phase."
        else:
            phases.append("online_stress")
            online_cells = build_matrix(
                "online_stress", group_id, predictor_recall=args.predictor_recall
            )
            if args.limit:
                online_cells = online_cells[: args.limit]
            base._calibrate_online_cells(online_cells, results)
            online_pending = [
                cell for cell in online_cells
                if not resume_has_ok_result(cell)
            ]
            print(
                f"[{group_id}] online matrix={len(online_cells)} "
                f"pending={len(online_pending)}",
                flush=True,
            )
            online_results = _run_cells(
                online_pending,
                group_root,
                workers=args.workers,
                timeout_s=args.per_run_timeout_s,
                deadline=deadline,
            )
            results.extend(online_results)
            for cell in online_cells:
                if any(row.get("run_id") == cell["run_id"] for row in results):
                    continue
                old = _load_result(group_root, cell["run_id"])
                if old is not None:
                    results.append(old)
            base._write_manifest(manifest_path, results)

        summaries = base._summary_rows(results)
        for summary in summaries:
            summary["tail_group"] = group_id
            summary["tail_group_name"] = TAIL_GROUPS[group_id]["name"]
        base._write_summary_csv(group_root / "summary_metrics.csv", summaries)
        _write_group_report(
            group_root,
            group_id,
            results,
            summaries,
            predictor_recall=args.predictor_recall,
            online_skipped=online_skipped,
        )
        all_results.extend(results)
        all_summaries.extend(summaries)
        group_status[group_id] = {
            "controlled_ok": controlled_ok,
            "runs": len(results),
            "ok_runs": sum(row.get("status") == "ok" for row in results),
            "phases": phases,
            "online_skipped": online_skipped,
        }

    base._write_manifest(root / "manifest.csv", all_results)
    base._write_summary_csv(root / "summary_metrics.csv", all_summaries)
    _aggregate_analysis(root, all_results, all_summaries, group_ids)
    (root / "summary.json").write_text(
        json.dumps(
            {
                "groups": group_ids,
                "predictor_recall": args.predictor_recall,
                "total_runs": len(all_results),
                "ok_runs": sum(row.get("status") == "ok" for row in all_results),
                "failed_runs": sum(row.get("status") != "ok" for row in all_results),
                "elapsed_s": round(time.perf_counter() - started, 3),
                "budget_hours": args.budget_hours,
                "group_status": group_status,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"completed: {root}", flush=True)


if __name__ == "__main__":
    main()
