#!/usr/bin/env python3
"""SSD-GC long-tail online experiment driver (design doc §7).

Builds the Phase 1-3 matrix, generates/caches long-context traces, runs
cells with a bounded worker pool, and writes a manifest CSV plus a summary
JSON. Paired design: the same trace/seed is reused across arms; GC seed and
workload seed are independent.

Usage examples:
  python scripts/experiment_ssd_gc_longtail.py --phase p1_wide --dry-run
  python scripts/experiment_ssd_gc_longtail.py --phase p2 --workers 4
  python scripts/experiment_ssd_gc_longtail.py --phase p3 --only k3 --limit 10

Notes / v1 simplifications (see design doc risk list):
- arrival spacing is fixed (interval = 1/QPS); Poisson/Gamma sensitivity is
  a follow-up;
- QPS defaults are placeholders pending no-GC calibration runs;
- structured traces are off for matrix runs (1M traces are ~1.7 GB);
  bubble metrics come from dedicated verification runs;
- mixed-length trace support is a follow-up (generator is single-length).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "ssd_gc_longtail"
TRACE_DIR = OUTPUT_ROOT / "traces"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase0_scale_smoke import _base_args, _model_config  # noqa: E402


TIERS = {
    "no_gc": None,
    "baseline": (100.0, 5e-4),
    "amplitude": (10.0, 5e-4),
    "probability": (100.0, 1e-4),
    "overall": (10.0, 1e-4),
}
SENS_M_MS = (1000.0,)
SENS_PROBS = (5e-2, 5e-1)
# GPU KV capacity sized to ~2 concurrent requests so the working set
# overflows to the RPS tier (the study's premise: HBM is limited and KV
# lives on the remote pool). Without this, all blocks persist in GPU and
# the RPS load path (and its GC) is never exercised.
NUM_BLOCKS_BY_LENGTH = {
    32768: 512,
    131072: 2048,
    524288: 8192,
    1048576: 16384,
}
FREQS = (10, 30, 100)
WB_THRESHOLDS = (1, 5, 20, 100)
POINTS = ((131072, 0.5), (1048576, 0.95))
SEEDS = (1, 2, 3)

# Per-request counts are trimmed for DES wall-clock feasibility (measured
# 2026-08-05: V4 ~70 s wall per 128K request with per-layer MoE sync events;
# the original 150-500 request cells would take hours each). Percentile
# noise is compensated by seeds; exact counts are a budget decision.
REQUESTS = {
    "v4": {32768: 30, 131072: 20, 524288: 10, 1048576: 5},
    "k3": {32768: 20, 131072: 12, 524288: 6, 1048576: 4},
}
# Per-request wall-clock estimates (s) with --log_level WARNING (measured:
# V4 128K single request = 28.6 s; scale by chunks/layers for other lengths;
# K3 ~1.5x). Used only for the budget guard.
WALL_PER_REQ = {
    "v4": {32768: 7.2, 131072: 28.6, 524288: 114.4, 1048576: 228.8},
    "k3": {32768: 10.8, 131072: 42.9, 524288: 171.6, 1048576: 343.2},
}
# Per-request simulated prefill service (s) used for GC-interval anchoring
# and QPS calibration. Values = chunks x layers x per-layer block time from
# the theoretical predictor after the HBM unit fix (16K-token chunk):
# V4 layer block ~= 81.6 ms, K3 ~= 67.8 ms at 16K tokens (K3 MLA quadratic
# attention adds more at long prefixes; measured runs are authoritative).
SERVICE_SIM = {
    "v4": {32768: 9.95, 131072: 39.8, 524288: 159.3, 1048576: 318.5},
    "k3": {32768: 12.6, 131072: 50.5, 524288: 202.0, 1048576: 403.7},
}


def _load_service_sim() -> dict:
    """Prefer empirical per-request service calibration when available."""
    path = (
        REPO_ROOT
        / "outputs"
        / "experiments"
        / "ssd_gc_longtail"
        / "service_calibration.json"
    )
    if path.exists():
        import json

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {
                model: {int(length): float(sec) for length, sec in table.items()}
                for model, table in data.items()
            }
        except Exception:
            pass
    return SERVICE_SIM


SERVICE_SIM = _load_service_sim()


def _cell(
    phase: str,
    model: str,
    arm: str,
    length: int,
    hit: float,
    tier: str,
    freq: int | None,
    seed: int,
    *,
    wb_gb: int | None = None,
    policy: str = "wait_only",
    util: float = 0.75,
    io_mode: str = "rdma",
    num_servers: int = 1,
    num_blocks: int | None = None,
    m_ms: float | None = None,
    p_prob: float | None = None,
    arrival_mode: str = "poisson",
) -> dict:
    if num_blocks is None:
        num_blocks = NUM_BLOCKS_BY_LENGTH[length]
    nreq = REQUESTS[model][length]
    # QPS is anchored to the target utilization by construction:
    # qps = util / per-request simulated service time (M/D/1 proxy).
    # A no-GC calibration run can refine this per model/length later.
    qps = util / SERVICE_SIM[model][length]
    run_id = (
        f"{phase}_{model}_{arm}_{length // 1024}k_h{int(hit * 100)}"
        f"_{tier}_f{freq or 0}_{seed}"
    )
    if wb_gb is not None:
        run_id += f"_wb{wb_gb}"
    if policy != "wait_only":
        run_id += f"_{policy}"
    if io_mode != "rdma":
        run_id += f"_{io_mode}"
    if num_servers != 1:
        run_id += f"_srv{num_servers}"
    if util != 0.75:
        # Keep default cells' run_ids stable; non-default utilization cells
        # need a distinct id or they collide with the main-scan cells.
        run_id += f"_u{int(util * 100)}"
    if m_ms is not None:
        run_id += f"_M{int(m_ms)}"
    if p_prob is not None:
        run_id += f"_p{p_prob:g}"
    if arrival_mode != "fixed":
        run_id += f"_{arrival_mode}"
    return {
        "phase": phase,
        "model": model,
        "arm": arm,
        "length": length,
        "hit_ratio": hit,
        "tier": tier,
        "freq": freq,
        "wb_gb": wb_gb,
        "seed": seed,
        "policy": policy,
        "util": util,
        "io_mode": io_mode,
        "num_servers": num_servers,
        "num_blocks": num_blocks,
        "num_requests": nreq,
        "qps": round(qps, 6),
        "run_id": run_id,
        "m_ms": m_ms,
        "p_prob": p_prob,
        "arrival_mode": arrival_mode,
        "estimated_wall_s": round(
            nreq * WALL_PER_REQ[model][length] + 15.0, 1
        ),
    }


def build_matrix(phase: str) -> list[dict]:
    cells: list[dict] = []
    models = ("v4", "k3")

    if phase == "p1_wide":
        for model, length, hit, freq in itertools.product(
            models, (32768, 131072, 524288, 1048576), (0.0, 0.5, 0.95), FREQS
        ):
            if length == 1048576 and hit == 0.5:
                continue  # 1M wide scan uses {0, 95} only (budget trim).
            for arm in ("rps_gc", "rps_nogc"):
                cells.append(
                    _cell("p1_wide", model, arm, length, hit, "baseline", freq, 1)
                )
        # Utilization sensitivity at 128K/1M x 50% hit.
        for model, length, util in itertools.product(
            models, (131072, 1048576), (0.5, 0.9)
        ):
            for arm in ("rps_gc", "rps_nogc"):
                cells.append(
                    _cell(
                        "p1_wide",
                        model,
                        arm,
                        length,
                        0.5,
                        "baseline",
                        30,
                        1,
                        util=util,
                    )
                )
        # CPU-local control arm (feasible hit levels per capacity).
        cpu_hits = {
            32768: (0.0, 0.5, 0.95),
            131072: (0.0, 0.5, 0.95),
            524288: (0.0, 0.5),
            1048576: (0.0, 0.5),
        }
        for model, length in itertools.product(models, cpu_hits):
            for hit in cpu_hits[length]:
                cells.append(
                    _cell(
                        "p1_wide", model, "cpu_local", length, hit, "no_gc", None, 1
                    )
                )
        # write_volume realism arm (GC frequency follows store volume).
        for model, length in itertools.product(models, (131072, 1048576)):
            for wb in WB_THRESHOLDS:
                cells.append(
                    _cell(
                        "p1_wide",
                        model,
                        "rps_gc",
                        length,
                        0.5,
                        "baseline",
                        None,
                        1,
                        wb_gb=wb,
                    )
                )
        # staged transport control + 4-server sensitivity + GPU/hierarchy arms.
        for model in models:
            for arm in ("rps_gc", "rps_nogc"):
                cells.append(
                    _cell(
                        "p1_wide",
                        model,
                        arm,
                        131072,
                        0.5,
                        "baseline",
                        30,
                        1,
                        io_mode="staged",
                    )
                )
                cells.append(
                    _cell(
                        "p1_wide",
                        model,
                        arm,
                        131072,
                        0.5,
                        "baseline",
                        30,
                        1,
                        num_servers=4,
                    )
                )
            cells.append(
                _cell(
                    "p1_wide",
                    model,
                    "gpu_prefix",
                    131072,
                    0.5,
                    "baseline",
                    30,
                    1,
                    num_blocks=2048,
                )
            )
            cells.append(
                _cell(
                    "p1_wide", model, "hierarchy", 131072, 0.5, "baseline", 30, 1
                )
            )

    elif phase == "p1_focus":
        focus = (
            (131072, 0.5, 30),
            (131072, 0.95, 100),
            (1048576, 0.95, 100),
        )
        for model, (length, hit, freq), seed in itertools.product(
            models, focus, SEEDS
        ):
            for arm in ("rps_gc", "rps_nogc"):
                cells.append(
                    _cell(
                        "p1_focus",
                        model,
                        arm,
                        length,
                        hit,
                        "baseline",
                        freq,
                        seed,
                    )
                )
            if length == 131072 and hit == 0.5:
                cells.append(
                    _cell(
                        "p1_focus",
                        model,
                        "cpu_local",
                        length,
                        hit,
                        "no_gc",
                        None,
                        seed,
                    )
                )

    elif phase == "p2":
        for model, (length, hit), seed in itertools.product(models, POINTS, SEEDS):
            for tier in ("no_gc", "baseline", "amplitude", "probability", "overall"):
                cells.append(
                    _cell(
                        "p2", model, "rps_gc", length, hit, tier, 30, seed
                    )
                )

    elif phase == "p3":
        for model, (length, hit), seed in itertools.product(models, POINTS, SEEDS):
            for tier in ("overall", "baseline"):
                for policy in ("wait_only", "recompute_oracle", "recompute_observable"):
                    cells.append(
                        _cell(
                            "p3",
                            model,
                            "rps_gc",
                            length,
                            hit,
                            tier,
                            30,
                            seed,
                            policy=policy,
                        )
                    )
            if length == 1048576 and hit == 0.95:
                cells.append(
                    _cell(
                        "p3",
                        model,
                        "rps_gc",
                        length,
                        hit,
                        "overall",
                        30,
                        seed,
                        policy="layer_abort",
                    )
                )
    elif phase == "sens":
        # Sensitivity batch: push extreme stalls into the observable regime.
        # 32K/128K x rdma/staged x M=1000 ms x p in {5e-2, 5e-1}; with the
        # corrected compute times (128K prefill ~40 s) these exceed the
        # masking margin, while 1M (~318 s) remains compute-bound.
        for model, length, io_mode, p_prob in itertools.product(
            models, (32768, 131072), ("rdma", "staged"), SENS_PROBS
        ):
            cells.append(
                _cell(
                    "sens",
                    model,
                    "rps_gc",
                    length,
                    0.95,
                    "sens",
                    100,
                    1,
                    io_mode=io_mode,
                    m_ms=SENS_M_MS[0],
                    p_prob=p_prob,
                )
            )
    elif phase == "p1_gamma":
        # Bursty arrival sensitivity (Gamma CV=2) at representative points.
        for model, length, arm in itertools.product(
            models, (131072, 1048576), ("rps_gc", "rps_nogc")
        ):
            cells.append(
                _cell(
                    "p1_gamma",
                    model,
                    arm,
                    length,
                    0.5,
                    "baseline",
                    30,
                    1,
                    arrival_mode="gamma",
                )
            )
    else:
        raise ValueError(f"unknown phase {phase!r}")
    return cells


def trace_path(cell: dict) -> Path:
    interval = round(1.0 / max(cell["qps"], 1e-6), 3)
    arrival_mode = cell.get("arrival_mode", "poisson")
    return TRACE_DIR / (
        f"{cell['model']}_{cell['length'] // 1024}k"
        f"_h{int(cell['hit_ratio'] * 100)}"
        f"_n{cell['num_requests']}_{arrival_mode}_i{interval}"
        f"_seed{cell['seed']}.csv"
    )


def ensure_trace(cell: dict) -> Path:
    path = trace_path(cell)
    if path.exists():
        return path
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "generate_long_context_trace.py"),
            "--length", str(cell["length"]),
            "--num-requests", str(cell["num_requests"]),
            "--hit-ratio", str(cell["hit_ratio"]),
            "--decode-tokens", "128",
            "--block-size", "128",
            "--arrival-mode", cell.get("arrival_mode", "poisson"),
            "--interval-sec", str(round(1.0 / max(cell["qps"], 1e-6), 6)),
            "--qps", str(cell["qps"]),
            "--gamma-cv", "2.0",
            "--seed", str(cell["seed"]),
            "--output", str(path),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    return path


def build_args(cell: dict) -> list[str]:
    trace_file = ensure_trace(cell)
    output_root = OUTPUT_ROOT
    structured = False
    args = _base_args(
        cell["model"],
        cell["run_id"],
        output_root,
        trace_file,
        cell["length"],
        128,
        cell["num_requests"],
        cell["qps"],
        block_size=128,
        num_blocks=cell["num_blocks"],
        io_mode=cell["io_mode"],
        max_tokens=cell["length"],
        structured_trace=structured,
    )
    args += ["--log_level", "WARNING"]
    # Arm-specific cache layout.
    if cell["arm"] == "cpu_local":
        args += [
            "--analytical_multi_level_cache_config_cpu_capacity_gb", "1024.0",
            "--analytical_multi_level_cache_config_rps_ssds_per_server", "0",
            # rdma is a transport of the RPS tier; with RPS disabled the
            # config validator requires a non-rdma io_mode.
            "--analytical_multi_level_cache_config_rps_io_mode", "staged",
        ]
    elif cell["arm"] == "hierarchy":
        args += [
            "--analytical_multi_level_cache_config_cpu_capacity_gb", "1024.0",
        ]
    elif cell["arm"] == "gpu_prefix":
        args += [
            "--analytical_multi_level_cache_config_cpu_capacity_gb", "0.0",
            "--analytical_multi_level_cache_config_rps_ssds_per_server",
            str(_model_config(cell["model"])["rps_ssds"]),
        ]
    if cell["num_servers"] != 1:
        args += [
            "--analytical_multi_level_cache_config_rps_num_servers",
            str(cell["num_servers"]),
        ]
    # GC configuration.
    tier_params = TIERS.get(cell["tier"])
    if cell.get("m_ms") is not None:
        tier_params = (float(cell["m_ms"]), float(cell["p_prob"]))
    if tier_params is not None and cell["arm"] != "cpu_local":
        m, p = tier_params
        args += [
            "--analytical_multi_level_cache_config_enable_rps_gc",
            "--analytical_multi_level_cache_config_gc_service_policy",
            "full_block",
            "--analytical_multi_level_cache_config_gc_stall_mode", "mixture",
            "--analytical_multi_level_cache_config_gc_fixed_overhead_ms", "10.0",
            "--analytical_multi_level_cache_config_gc_extreme_stall_ms", str(m),
            "--analytical_multi_level_cache_config_gc_extreme_probability",
            str(p),
            "--analytical_multi_level_cache_config_gc_random_seed",
            str(cell["seed"]),
        ]
        if cell["wb_gb"] is not None:
            args += [
                "--analytical_multi_level_cache_config_gc_trigger_mode",
                "write_volume",
                "--analytical_multi_level_cache_config_gc_trigger_write_gb",
                str(cell["wb_gb"]),
            ]
        else:
            nreq = cell["num_requests"]
            last_arrival = max(nreq - 1, 0) / max(cell["qps"], 1e-6)
            sim_duration = last_arrival + nreq * SERVICE_SIM[cell["model"]][
                cell["length"]
            ]
            interval = max(sim_duration / max(cell["freq"], 1), 1.0)
            args += [
                "--analytical_multi_level_cache_config_gc_trigger_mode",
                "periodic",
                "--analytical_multi_level_cache_config_gc_interval_sec",
                str(round(interval, 3)),
                "--analytical_multi_level_cache_config_gc_phase_offset", "0.0",
            ]
    # Load policy.
    if cell["policy"] != "wait_only":
        args += [
            "--vllm_v1_scheduler_config_load_policy", cell["policy"],
            "--vllm_v1_scheduler_config_load_policy_margin", "10.0",
        ]
    return args


def run_cell(cell: dict) -> dict:
    args = build_args(cell)
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    log_path = OUTPUT_ROOT / f"{cell['run_id']}.log"
    started = time.perf_counter()
    try:
        with open(log_path, "w", encoding="utf-8") as handle:
            subprocess.run(
                args,
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        status = "ok"
    except subprocess.CalledProcessError:
        status = "failed"
    wall_s = round(time.perf_counter() - started, 2)
    return {"status": status, "wall_s": wall_s, "log": str(log_path)}


MANIFEST_COLUMNS = [
    "phase", "model", "arm", "length", "hit_ratio", "tier", "freq", "wb_gb",
    "seed", "policy", "util", "io_mode", "num_servers", "num_blocks",
    "num_requests", "qps", "m_ms", "p_prob", "run_id", "estimated_wall_s",
    "status", "wall_s", "log",
]


def _load_manifest_rows(manifest_path: Path) -> dict[str, dict]:
    """Load existing manifest rows keyed by run_id (for incremental merges)."""
    if not manifest_path.exists():
        return {}
    with open(manifest_path, encoding="utf-8") as handle:
        return {row["run_id"]: row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("p1_wide", "p1_focus", "p2", "p3", "sens", "all"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--budget-hrs", type=float, default=48.0)
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Budget-priority order: core Q1 focus + Q2 tiers + policy before the
    # wide scan, so a 48h trim keeps the decisive experiments.
    phases = (
        ("p1_focus", "p2", "p3", "p1_wide", "sens", "p1_gamma")
        if args.phase == "all"
        else (args.phase,)
    )
    cells: list[dict] = []
    for phase in phases:
        cells.extend(build_matrix(phase))
    if args.only:
        pattern = re.compile(args.only)
        cells = [c for c in cells if pattern.search(c["run_id"])]
    if args.limit:
        cells = cells[: args.limit]

    manifest_path = OUTPUT_ROOT / "manifest.csv"
    done_ids: set[str] = set()
    if args.resume and manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") == "ok":
                    done_ids.add(row["run_id"])
        cells = [c for c in cells if c["run_id"] not in done_ids]

    budget_s = args.budget_hrs * 3600.0
    estimated_total = sum(c["estimated_wall_s"] for c in cells)
    print(
        f"matrix: {len(cells)} cells, estimated serial wall "
        f"{estimated_total / 3600:.1f} h (budget {args.budget_hrs} h)"
    )
    if estimated_total > budget_s:
        print(
            f"WARNING: estimate exceeds budget; trimming tail "
            f"({(estimated_total - budget_s) / 3600:.1f} h over)"
        )
        acc = 0.0
        kept: list[dict] = []
        for cell in cells:
            acc += cell["estimated_wall_s"]
            if acc > budget_s:
                break
            kept.append(cell)
        cells = kept

    if args.dry_run:
        existing = _load_manifest_rows(manifest_path)
        cell_ids = {c["run_id"] for c in cells}
        rows = []
        for cell in cells:
            row = {k: cell.get(k, "") for k in MANIFEST_COLUMNS}
            row["status"] = "pending"
            rows.append(row)
        for run_id, row in existing.items():
            if run_id not in cell_ids:
                rows.append(row)
        with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        for cell in cells:
            print(cell["run_id"])
        return

    results: dict[str, dict] = {}
    existing = _load_manifest_rows(manifest_path)
    cell_ids = {c["run_id"] for c in cells}

    def _work(cell: dict) -> tuple[dict, dict]:
        return cell, run_cell(cell)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for cell, result in pool.map(_work, cells):
            results[cell["run_id"]] = result
            print(
                f"[{result['status']}] {cell['run_id']} "
                f"({result['wall_s']} s)"
            )
            rows = []
            for c in cells:
                row = {k: c.get(k, "") for k in MANIFEST_COLUMNS}
                r = results.get(c["run_id"], {})
                row["status"] = r.get("status", "pending")
                row["wall_s"] = r.get("wall_s", "")
                row["log"] = r.get("log", "")
                rows.append(row)
            for run_id, row in existing.items():
                if run_id not in cell_ids:
                    rows.append(row)
            with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

    ok = sum(1 for r in results.values() if r["status"] == "ok")
    summary = {
        "total": len(cells),
        "ok": ok,
        "failed": len(cells) - ok,
        "manifest": str(manifest_path),
    }
    with open(OUTPUT_ROOT / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
