#!/usr/bin/env python3
"""v2 driver for the agent-GC causal-chain experiment (design doc §13).

Builds the v2 matrix (6 lengths x {85,95}% hit x 3 utilizations x 2 models,
GC strength scan, frequency arms, multi-server, bandwidth-efficiency, burst
arrival), generates/caches traces with controllable doc reuse (warm share),
runs cells with a bounded worker pool and per-cell timeout (deadlock guard),
and writes a manifest CSV plus a summary JSON.

Key v2 differences vs v1 (docs/experiments/ssd_gc_longtail_online.md §13):
- decode length 256 (TraceLab median 252);
- SSD peak bandwidth fixed to read 40 / write 20 GB/s (design anchor);
- Poisson arrivals with QPS calibrated to no-GC utilization targets;
- warm/cold stratified analysis is expected (see analyze_ssd_gc_longtail_v2.py);
- mixture (per-I/O tail) AND lognormal (pass-based correlated burst) GC modes;
- per-cell timeout so a deadlocked run cannot hang the worker pool.

Usage:
  python scripts/experiment_ssd_gc_longtail_v2.py --phase v2_main --dry-run
  python scripts/experiment_ssd_gc_longtail_v2.py --phase v2_main --workers 4
  python scripts/experiment_ssd_gc_longtail_v2.py --phase v2_scan --limit 12
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "ssd_gc_longtail_v2"
TRACE_DIR = OUTPUT_ROOT / "traces"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from phase0_scale_smoke import _model_config  # noqa: E402

# ---------------------------------------------------------------------------
# v2 constants
# ---------------------------------------------------------------------------

LENGTHS = (32768, 65536, 131072, 262144, 524288, 1048576)
HITS = (0.85, 0.95)
UTILS = (0.5, 0.75, 0.9)
DECODE_TOKENS = 256

# SSD theoretical peak bandwidth (design anchor, NOT changeable).
PER_SSD_READ_GBPS = 40.0
PER_SSD_WRITE_GBPS = 20.0

# GPU KV capacity sized to overflow into the RPS tier (premise of the study).
NUM_BLOCKS_BY_LENGTH = {
    32768: 512,
    65536: 1024,
    131072: 2048,
    262144: 4096,
    524288: 8192,
    1048576: 16384,
}

# Design request counts (design §13.3); kept for --requests-full.
DESIGN_REQUESTS = {
    "v4": {
        32768: 500,
        65536: 500,
        131072: 500,
        262144: 300,
        524288: 200,
        1048576: 50,
    },
    "k3": {
        32768: 500,
        65536: 500,
        131072: 500,
        262144: 300,
        524288: 200,
        1048576: 30,
    },
}

# Budget-feasible defaults measured on this machine (2026-08-06): the
# per-layer MoE sync event chain costs ~25-40 s wall per V4 request and
# ~100-130 s per K3 request at decode=256. 500-request cells would take
# hours each and the 144-cell matrix weeks, so the default matrix uses
# v1-scale counts; --requests-full restores the design counts.
REQUESTS = {
    "v4": {
        32768: 40,
        65536: 40,
        131072: 30,
        262144: 20,
        524288: 10,
        1048576: 5,
    },
    "k3": {
        32768: 30,
        65536: 30,
        131072: 20,
        262144: 12,
        524288: 6,
        1048576: 3,
    },
}

# Cold full-prefill simulated service times (s), extrapolated from v1
# measured anchors (V4 32K=9.95, 128K=39.8; K3 32K=12.6, 128K=50.5).
COLD_SERVICE_SIM = {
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


def _load_measured_cold_service() -> dict:
    """Prefer measured cold service times (v1 calibration) and interpolate
    the missing 64K/256K lengths geometrically between measured anchors."""
    path = (
        REPO_ROOT
        / "outputs"
        / "experiments"
        / "ssd_gc_longtail"
        / "service_calibration.json"
    )
    base = {model: dict(table) for model, table in COLD_SERVICE_SIM.items()}
    if not path.exists():
        return base
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return base
    measured = {
        model: {int(length): float(sec) for length, sec in table.items()}
        for model, table in data.items()
    }
    for model, table in measured.items():
        base[model].update(table)
        # Interpolate missing lengths (65536, 262144) between measured anchors.
        anchors = sorted(table)
        for missing in (65536, 262144):
            if missing in table:
                continue
            lo = max((a for a in anchors if a < missing), default=None)
            hi = min((a for a in anchors if a > missing), default=None)
            if lo and hi:
                import math as _math

                frac = (missing - lo) / (hi - lo)
                base[model][missing] = round(
                    _math.exp(
                        _math.log(table[lo])
                        + frac * (_math.log(table[hi]) - _math.log(table[lo]))
                    ),
                    2,
                )
    return base


COLD_SERVICE_SIM = _load_measured_cold_service()

# Per-request DES wall-clock estimates (s, measured 2026-08-06 with
# log_level=WARNING and decode=256): V4 32K ~28-30 s, 128K ~40-42 s;
# K3 32K ~100-110 s, 128K ~125-130 s. Longer lengths scale by chunks.
WALL_PER_REQ = {
    "v4": {
        32768: 30.0,
        65536: 36.0,
        131072: 42.0,
        262144: 55.0,
        524288: 80.0,
        1048576: 120.0,
    },
    "k3": {
        32768: 105.0,
        65536: 115.0,
        131072: 130.0,
        262144: 160.0,
        524288: 220.0,
        1048576: 300.0,
    },
}

# Per-model/length request counts for the GC grid (shared by v2_gc_grid,
# v2_u90_verify and v2_opt_pairs so paired runs reuse the same traces).
GRID_N = {
    "v4": {
        32768: 30,
        65536: 30,
        131072: 30,
        262144: 30,
        524288: 20,
        1048576: 15,
    },
    "k3": {
        32768: 30,
        65536: 30,
        131072: 20,
        262144: 15,
        524288: 10,
        1048576: 8,
    },
}

# Doc pool size vs request count: keeps the observed warm request share
# near ~85-90% even for small 1M runs (first occurrence of a doc = cold).
def _num_docs(num_requests: int) -> int:
    return max(4, min(64, num_requests // 8))


def analytic_service_sec(model: str, length: int, hit: float, nreq: int) -> float:
    """Analytic per-request service proxy for QPS seeding.

    warm service ~ (1-hit)*cold; trace warm share ~ 1 - num_docs/nreq.
    Used only before empirical no-GC calibration exists.
    """
    cold = COLD_SERVICE_SIM[model][length]
    warm = max((1.0 - hit) * cold, 0.5)
    warm_share = 1.0 - _num_docs(nreq) / max(nreq, 1)
    return warm_share * warm + (1.0 - warm_share) * cold


def grid_nogc_qps(model: str, length: int) -> float | None:
    """QPS used by the v2_gc_grid no-GC twin (parsed from its trace file),
    so paired phases reuse the exact same trace/arrival process."""
    run_id = f"v2_gc_grid_{model}_{length // 1024}k_h95_u90_nogc_f30_1"
    model_dir = (
        REPO_ROOT / "outputs" / "experiments" / "ssd_gc_longtail_v2"
        / ("deepseek_ai_deepseek_v4_pro" if model == "v4" else "moonshotai_kimi_k3")
        / "online_serving"
    )
    for cand in {run_id, run_id.replace(".", "_"), run_id.lower().replace(".", "_")}:
        config_path = model_dir / cand / "config.json"
        if not config_path.exists():
            continue
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            trace_file = str(
                (cfg.get("request_generator_config") or {}).get("trace_file", "")
            )
            m = re.search(r"_i([\d.]+)_d", trace_file)
            if m:
                return 1.0 / float(m.group(1))
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Cell construction
# ---------------------------------------------------------------------------

def _cell(
    phase: str,
    model: str,
    arm: str,
    length: int,
    hit: float,
    util: float,
    seed: int,
    *,
    freq: int | None = 30,
    wb_gb: int | None = None,
    m_ms: float = 100.0,
    p_prob: float = 5e-4,
    gc_mode: str = "mixture",
    io_mode: str = "rdma",
    num_servers: int = 1,
    bw_efficiency: float = 0.7,
    arrival_mode: str = "poisson",
    qps_override: float | None = None,
    nreq_override: int | None = None,
) -> dict:
    nreq = (
        int(nreq_override)
        if nreq_override is not None
        else REQUESTS[model][length]
    )
    num_blocks = NUM_BLOCKS_BY_LENGTH[length]
    if qps_override is not None:
        qps = float(qps_override)
    else:
        qps = util / analytic_service_sec(model, length, hit, nreq)
    run_id = (
        f"{phase}_{model}_{length // 1024}k"
        f"_h{int(hit * 100)}_u{int(util * 100)}"
        f"_{'gc' if arm == 'rps_gc' else 'nogc'}"
    )
    if freq is not None and wb_gb is None:
        run_id += f"_f{freq}"
    if wb_gb is not None:
        run_id += f"_wb{wb_gb}"
    if m_ms != 100.0 or p_prob != 5e-4 or gc_mode != "mixture":
        run_id += f"_M{int(m_ms)}_p{p_prob:g}"
    if gc_mode != "mixture":
        run_id += f"_{gc_mode}"
    if io_mode != "rdma":
        run_id += f"_{io_mode}"
    if num_servers != 1:
        run_id += f"_srv{num_servers}"
    if bw_efficiency != 0.7:
        run_id += f"_bw{int(bw_efficiency * 100)}"
    if arrival_mode != "poisson":
        run_id += f"_{arrival_mode}"
    run_id += f"_{seed}"
    return {
        "phase": phase,
        "model": model,
        "arm": arm,
        "length": length,
        "hit_ratio": hit,
        "util": util,
        "seed": seed,
        "freq": freq,
        "wb_gb": wb_gb,
        "m_ms": m_ms,
        "p_prob": p_prob,
        "gc_mode": gc_mode,
        "io_mode": io_mode,
        "num_servers": num_servers,
        "bw_efficiency": bw_efficiency,
        "arrival_mode": arrival_mode,
        "decode_tokens": DECODE_TOKENS,
        "num_requests": nreq,
        "num_blocks": num_blocks,
        "num_docs": _num_docs(nreq),
        "qps": round(qps, 6),
        "run_id": run_id,
        "estimated_wall_s": round(nreq * WALL_PER_REQ[model][length] + 15.0, 1),
        "_qps_locked": qps_override is not None,
    }


def build_matrix(phase: str) -> list[dict]:
    cells: list[dict] = []
    models = ("v4", "k3")

    if phase == "v2_main":
        # 6 lengths x 2 hits x 3 utils x 2 models x 2 arms = 144 runs.
        for model, length, hit, util in itertools.product(
            models, LENGTHS, HITS, UTILS
        ):
            for arm in ("rps_gc", "rps_nogc"):
                cells.append(
                    _cell("v2_main", model, arm, length, hit, util, 1)
                )

    elif phase == "v2_scan":
        # GC strength scan: 32K-256K x h95 x u90 x p x M (mixture),
        # plus lognormal pass-contrast at 128K h95 u90.
        scan_lengths = (32768, 65536, 131072, 262144)
        probs = (5e-4, 1e-3, 1e-2, 1e-1)
        mags = (100.0, 500.0, 1000.0)
        for model, length, p_prob, m_ms in itertools.product(
            models, scan_lengths, probs, mags
        ):
            cells.append(
                _cell(
                    "v2_scan", model, "rps_gc", length, 0.95, 0.9, 1,
                    m_ms=m_ms, p_prob=p_prob,
                )
            )
        for model, m_ms in itertools.product(models, (100.0, 1000.0)):
            cells.append(
                _cell(
                    "v2_scan", model, "rps_gc", 131072, 0.95, 0.9, 1,
                    m_ms=m_ms, p_prob=1e-2, gc_mode="lognormal",
                )
            )

    elif phase == "v2_freq":
        # periodic decoupling (128K h95 u90) + write_volume coupling (128K h50).
        for model in models:
            for freq in (10, 30, 100):
                for arm in ("rps_gc", "rps_nogc"):
                    cells.append(
                        _cell(
                            "v2_freq", model, arm, 131072, 0.95, 0.9, 1,
                            freq=freq,
                        )
                    )
            for wb in (1, 5, 20, 100):
                cells.append(
                    _cell(
                        "v2_freq", model, "rps_gc", 131072, 0.5, 0.5, 1,
                        freq=None, wb_gb=wb,
                    )
                )

    elif phase == "v2_servers":
        for model, num_servers, arm in itertools.product(
            models, (4,), ("rps_gc", "rps_nogc")
        ):
            cells.append(
                _cell(
                    "v2_servers", model, arm, 131072, 0.95, 0.9, 1,
                    num_servers=num_servers,
                )
            )

    elif phase == "v2_bw":
        # Peak bandwidth stays 40/20; efficiency changes are the sensitivity.
        for model, length, eff, arm in itertools.product(
            models, (32768, 65536, 131072), (0.5, 0.9), ("rps_gc", "rps_nogc")
        ):
            cells.append(
                _cell(
                    "v2_bw", model, arm, length, 0.95, 0.9, 1,
                    bw_efficiency=eff,
                )
            )

    elif phase == "v2_burst":
        for model, arm in itertools.product(models, ("rps_gc", "rps_nogc")):
            cells.append(
                _cell(
                    "v2_burst", model, arm, 131072, 0.95, 0.9, 1,
                    arrival_mode="gamma",
                )
            )

    elif phase == "v2_focus":
        # 3-seed replication of the agent-relevant corner: h95 x u90, all lengths.
        for model, length, seed, arm in itertools.product(
            models, LENGTHS, (2, 3), ("rps_gc", "rps_nogc")
        ):
            cells.append(
                _cell(
                    "v2_focus", model, arm, length, 0.95, 0.9, seed,
                )
            )

    elif phase == "v2_gc_grid":
        # Main causal-chain grid (expanded p/M range, design §13.14):
        # h95 x u90 x 6 lengths x (p,M) grid, plus shared no-GC twins,
        # h85 sensitivity, and utilization sensitivity.
        grid = (
            (1e-2, 100.0),
            (1e-2, 500.0),
            (1e-2, 1000.0),
            (1e-1, 1000.0),
        )
        for model, length, (p_prob, m_ms) in itertools.product(
            models, LENGTHS, grid
        ):
            cells.append(
                _cell(
                    "v2_gc_grid", model, "rps_gc", length, 0.95, 0.9, 1,
                    m_ms=m_ms, p_prob=p_prob,
                    nreq_override=GRID_N[model][length],
                )
            )
        # Shared no-GC twins (same n so per-request Delta-TTFT pairing stays
        # aligned).
        for model, length in itertools.product(models, LENGTHS):
            cells.append(
                _cell(
                    "v2_gc_grid", model, "rps_nogc", length, 0.95, 0.9, 1,
                    nreq_override=GRID_N[model][length],
                )
            )
    elif phase == "v2_boundary":
        # Realistic p=5e-4/M=100 boundary with seed pooling (3 seeds).
        for model, length, seed in itertools.product(
            models, (32768, 131072), (1, 2, 3)
        ):
            for arm in ("rps_gc", "rps_nogc"):
                cells.append(
                    _cell(
                        "v2_boundary", model, arm, length, 0.95, 0.9, seed,
                    )
                )

    elif phase == "v2_gc_grid_sens":
        # Sensitivity subset deferred to the report stage: h85 at the
        # strongest combo (32K/128K/256K) and u50/u75 at 32K/128K.
        for model, length in itertools.product(
            models, (32768, 131072, 262144)
        ):
            cells.append(
                _cell(
                    "v2_gc_grid_sens", model, "rps_gc", length, 0.85, 0.9, 1,
                    m_ms=1000.0, p_prob=1e-2,
                    nreq_override=GRID_N[model][length],
                )
            )
            cells.append(
                _cell(
                    "v2_gc_grid_sens", model, "rps_nogc", length, 0.85, 0.9, 1,
                    nreq_override=GRID_N[model][length],
                )
            )
        for model, length, util in itertools.product(
            models, (32768, 131072), (0.5, 0.75)
        ):
            cells.append(
                _cell(
                    "v2_gc_grid_sens", model, "rps_gc", length, 0.95, util, 1,
                    m_ms=1000.0, p_prob=1e-2,
                    nreq_override=GRID_N[model][length],
                )
            )
            cells.append(
                _cell(
                    "v2_gc_grid_sens", model, "rps_nogc", length, 0.95, util, 1,
                    nreq_override=GRID_N[model][length],
                )
            )

    elif phase == "v2_opt_tiers":
        # gc_potim.md four-tier alignment, DEFERRED (report-stage supplement):
        # amplitude (10 ms, 5e-4), probability (100 ms, 1e-4), overall
        # (10 ms, 1e-4) at 32K/128K x h95 x u90 x 3 seeds. No-GC twins are
        # reused from v2_boundary (same twin key), so only GC arms run.
        tiers = (
            ("amplitude", 10.0, 5e-4),
            ("probability", 100.0, 1e-4),
            ("overall", 10.0, 1e-4),
        )
        for model, length, seed in itertools.product(
            models, (32768, 131072), (1, 2, 3)
        ):
            for tier_name, m_ms, p_prob in tiers:
                cell = _cell(
                    "v2_opt_tiers", model, "rps_gc", length, 0.95, 0.9, seed,
                    m_ms=m_ms, p_prob=p_prob,
                )
                cell["run_id"] += f"_{tier_name}"
                cells.append(cell)

    elif phase == "v2_u90_verify":
        # Convoy/calibration verification: strongest GC combo (1e-1, 1000ms)
        # at h95 x {32K,128K} x {u50,u90} x 2 models, gc+no-gc pairs.
        # u50 contrast proves utilization amplification; u90 verifies the
        # second-order QPS calibration lands near the 90% target.
        for model, length, util, arm in itertools.product(
            models, (32768, 131072), (0.5, 0.9), ("rps_gc", "rps_nogc")
        ):
            cells.append(
                _cell(
                    "v2_u90_verify", model, arm, length, 0.95, util, 1,
                    m_ms=1000.0, p_prob=1e-1,
                    nreq_override=GRID_N[model][length],
                )
            )

    elif phase == "v2_opt_pairs":
        # Q2 optimization pairs: optimized tier (p=1e-4, M=10ms) at all 6
        # lengths, h95 x u90. No-GC twins are reused from v2_gc_grid, so only
        # GC arms run; pairing is by Request Id so a smaller n is fine.
        for model, length in itertools.product(models, LENGTHS):
            cells.append(
                _cell(
                    "v2_opt_pairs", model, "rps_gc", length, 0.95, 0.9, 1,
                    m_ms=10.0, p_prob=1e-4,
                    nreq_override=GRID_N[model][length],
                    qps_override=grid_nogc_qps(model, length),
                )
            )

    else:
        raise ValueError(f"unknown phase {phase!r}")
    return cells


# ---------------------------------------------------------------------------
# Trace + command building
# ---------------------------------------------------------------------------

def trace_path(cell: dict) -> Path:
    interval = round(1.0 / max(cell["qps"], 1e-6), 3)
    return TRACE_DIR / (
        f"{cell['model']}_{cell['length'] // 1024}k"
        f"_h{int(cell['hit_ratio'] * 100)}"
        f"_n{cell['num_requests']}_{cell['arrival_mode']}_i{interval}"
        f"_d{cell['num_docs']}_seed{cell['seed']}.csv"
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
            "--decode-tokens", str(cell["decode_tokens"]),
            "--num-docs", str(cell["num_docs"]),
            "--block-size", "128",
            "--arrival-mode", cell["arrival_mode"],
            "--qps", str(cell["qps"]),
            "--gamma-cv", "2.0",
            "--seed", str(cell["seed"]),
            "--output", str(path),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    return path


def _base_args_v2(
    model: str,
    run_id: str,
    output_root: Path,
    trace_file: Path,
    prefill: int,
    decode: int,
    num_requests: int,
    qps: float,
    block_size: int = 128,
    num_blocks: int = 2048,
    io_mode: str = "rdma",
    bw_efficiency: float = 0.7,
    structured_trace: bool = False,
) -> list[str]:
    cfg = _model_config(model)
    args_list = [
        sys.executable,
        "-m",
        "frontier.main",
        "--simulation_mode", "online",
        "--sys_arch", "co-location",
        "--cc_backend_config_type", "astra_sim_analytical",
        "--astra_sim_analytical_cc_backend_config_intra_server_bandwidth_gbps",
        "16000",
        "--astra_sim_analytical_cc_backend_config_inter_server_bandwidth_gbps",
        "16000",
        "--cluster_config_num_replicas", "1",
        "--replica_config_model_name", cfg["model_name"],
        "--replica_config_device", "ascend_950pr",
        "--replica_config_network_device", "ascend_950pr_lingqu",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_config_attn_tensor_parallel_size", cfg["attn_tp"],
        "--replica_config_attn_data_parallel_size", cfg["attn_dp"],
        "--replica_config_moe_tensor_parallel_size", "1",
        "--replica_config_moe_expert_parallel_size", cfg["moe_ep"],
        "--replica_config_total_expert_num", cfg["total_experts"],
        "--replica_config_router_topk", cfg["router_topk"],
        "--replica_config_num_pipeline_stages", "1",
        "--replica_scheduler_config_type", "vllm_v1",
        "--decode_cuda_graph_mode", "none",
        "--vllm_v1_scheduler_config_block_size", str(block_size),
        "--vllm_v1_scheduler_config_num_blocks", str(num_blocks),
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", str(trace_file),
        "--trace_request_generator_config_max_tokens", str(prefill),
        "--execution_time_predictor_config_type", "theoretical",
        "--theoretical_execution_time_predictor_config_compute_efficiency",
        "0.35",
        "--theoretical_execution_time_predictor_config_bandwidth_efficiency",
        str(bw_efficiency),
        "--theoretical_execution_time_predictor_config_precision", "fp8",
        "--multi_level_cache_config_type", "analytical",
        "--analytical_multi_level_cache_config_cpu_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_ssd_capacity_gb", "0.0",
        "--analytical_multi_level_cache_config_rps_ssds_per_server",
        cfg["rps_ssds"],
        "--analytical_multi_level_cache_config_rps_num_servers", "1",
        "--analytical_multi_level_cache_config_rps_per_ssd_capacity_gb",
        "65536.0",
        "--analytical_multi_level_cache_config_rps_per_ssd_read_bandwidth_gbps",
        str(PER_SSD_READ_GBPS),
        "--analytical_multi_level_cache_config_rps_per_ssd_write_bandwidth_gbps",
        str(PER_SSD_WRITE_GBPS),
        "--analytical_multi_level_cache_config_rps_io_mode", io_mode,
        "--analytical_multi_level_cache_config_l1_switch_bandwidth_gbps",
        cfg["l1_switch"],
        "--analytical_multi_level_cache_config_l1_switch_efficiency", "1.0",
        "--analytical_multi_level_cache_config_gpu_to_cpu_bandwidth_gbps",
        "256.0",
        "--analytical_multi_level_cache_config_rps_buffer_pool_mb", "256.0",
        "--analytical_multi_level_cache_config_enable_async_load",
        "--analytical_multi_level_cache_config_enable_layerwise_load",
        "--analytical_multi_level_cache_config_load_pipeline_depth", "2",
        "--analytical_multi_level_cache_config_bandwidth_efficiency",
        str(bw_efficiency),
        "--analytical_multi_level_cache_config_cache_domains_per_replica",
        cfg["domains"],
        "--analytical_multi_level_cache_config_cache_domain_assignment",
        "session_hash",
        "--metrics_config_output_dir", str(output_root),
        "--metrics_config_run_id", run_id,
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
    ]
    if structured_trace:
        args_list += [
            "--metrics_config_enable_structured_trace",
            "--metrics_config_enable_structured_trace_check",
            "--metrics_config_structured_trace_check_fail_on_error",
        ]
    return args_list


def _gc_args(cell: dict, sim_duration_s: float) -> list[str]:
    if cell["arm"] == "rps_nogc":
        return []
    args = [
        "--analytical_multi_level_cache_config_enable_rps_gc",
        "--analytical_multi_level_cache_config_gc_service_policy", "full_block",
        "--analytical_multi_level_cache_config_gc_priority_policy", "reads_first",
        "--analytical_multi_level_cache_config_gc_fixed_overhead_ms", "10.0",
        "--analytical_multi_level_cache_config_gc_random_seed",
        str(cell["seed"]),
    ]
    mode = cell["gc_mode"]
    if mode == "mixture":
        args += [
            "--analytical_multi_level_cache_config_gc_stall_mode", "mixture",
            "--analytical_multi_level_cache_config_gc_extreme_stall_ms",
            str(cell["m_ms"]),
            "--analytical_multi_level_cache_config_gc_extreme_probability",
            str(cell["p_prob"]),
        ]
    elif mode == "lognormal":
        # Pass-based correlated burst: median stall = M ms.
        args += [
            "--analytical_multi_level_cache_config_gc_stall_mode", "lognormal",
            "--analytical_multi_level_cache_config_gc_lognormal_mu",
            str(round(math.log(max(cell["m_ms"], 1.0)), 6)),
            "--analytical_multi_level_cache_config_gc_lognormal_sigma", "0.5",
        ]
    else:
        raise ValueError(f"unknown gc_mode {mode!r}")
    if cell["wb_gb"] is not None:
        args += [
            "--analytical_multi_level_cache_config_gc_trigger_mode",
            "write_volume",
            "--analytical_multi_level_cache_config_gc_trigger_write_gb",
            str(cell["wb_gb"]),
        ]
    else:
        freq = int(cell["freq"] or 30)
        interval = max(sim_duration_s / max(freq, 1), 1.0)
        args += [
            "--analytical_multi_level_cache_config_gc_trigger_mode", "periodic",
            "--analytical_multi_level_cache_config_gc_interval_sec",
            str(round(interval, 3)),
            "--analytical_multi_level_cache_config_gc_phase_offset", "0.0",
        ]
    return args


def build_args(cell: dict, structured_trace: bool = False) -> list[str]:
    trace_file = ensure_trace(cell)
    args = _base_args_v2(
        cell["model"],
        cell["run_id"],
        OUTPUT_ROOT,
        trace_file,
        cell["length"],
        cell["decode_tokens"],
        cell["num_requests"],
        cell["qps"],
        block_size=128,
        num_blocks=cell["num_blocks"],
        io_mode=cell["io_mode"],
        bw_efficiency=cell["bw_efficiency"],
        structured_trace=structured_trace,
    )
    args += ["--log_level", "WARNING"]
    if cell["num_servers"] != 1:
        args += [
            "--analytical_multi_level_cache_config_rps_num_servers",
            str(cell["num_servers"]),
        ]
    nreq = cell["num_requests"]
    last_arrival = max(nreq - 1, 0) / max(cell["qps"], 1e-6)
    sim_duration = last_arrival + nreq * COLD_SERVICE_SIM[cell["model"]][
        cell["length"]
    ]
    args += _gc_args(cell, sim_duration)
    return args


def run_cell(cell: dict) -> dict:
    args = build_args(cell)
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(REPO_ROOT))
    env["WANDB_DISABLED"] = "true"
    env["VIDUR_DISABLE_WANDB"] = "1"
    log_path = OUTPUT_ROOT / f"{cell['run_id']}.log"
    # GC stalls lengthen simulation time; use a generous multiplier so a
    # slow-but-progressing run is not mistaken for a deadlock.
    timeout_s = max(cell["estimated_wall_s"] * 3.0 + 180.0, 300.0)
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
                timeout=timeout_s,
            )
        status = "ok"
    except subprocess.TimeoutExpired:
        status = "deadlock"
    except subprocess.CalledProcessError:
        status = "failed"
    wall_s = round(time.perf_counter() - started, 2)
    return {"status": status, "wall_s": wall_s, "log": str(log_path)}


MANIFEST_COLUMNS = [
    "phase", "model", "arm", "length", "hit_ratio", "util", "seed",
    "freq", "wb_gb", "m_ms", "p_prob", "gc_mode", "io_mode", "num_servers",
    "bw_efficiency", "arrival_mode", "decode_tokens", "num_requests",
    "num_blocks", "num_docs", "qps", "run_id", "estimated_wall_s",
    "status", "wall_s", "log",
]


def _load_manifest_rows(manifest_path: Path) -> dict[str, dict]:
    if not manifest_path.exists():
        return {}
    with open(manifest_path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    norm = {k.strip().strip('"'): k for k in rows[0].keys()}
    return {
        row[norm["run_id"]]: {norm.get(k, k): v for k, v in row.items()}
        for row in rows
        if norm.get("run_id") in row
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=(
            "v2_main",
            "v2_scan",
            "v2_freq",
            "v2_servers",
            "v2_bw",
            "v2_burst",
            "v2_focus",
            "v2_gc_grid",
            "v2_gc_grid_sens",
            "v2_boundary",
            "v2_opt_tiers",
            "v2_u90_verify",
            "v2_opt_pairs",
            "all",
        ),
        default="v2_main",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--budget-hrs", type=float, default=48.0)
    parser.add_argument("--qps-file", type=Path, default=None)
    parser.add_argument(
        "--requests-full",
        action="store_true",
        help="Use design request counts (500/500/500/300/200/50/30) instead "
        "of the budget-feasible defaults.",
    )
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.requests_full:
        globals()["REQUESTS"] = DESIGN_REQUESTS
    phases = (
        (
            "v2_gc_grid",
            "v2_boundary",
            "v2_freq",
            "v2_servers",
            "v2_bw",
            "v2_burst",
            "v2_focus",
            "v2_scan",
            "v2_main",
        )
        if args.phase == "all"
        else (args.phase,)
    )
    cells: list[dict] = []
    for phase in phases:
        cells.extend(build_matrix(phase))

    # Optional QPS override file: {"<model>_<length>_h<xx>": {0.5: qps, ...}}.
    if args.qps_file and args.qps_file.exists():
        overrides = json.loads(args.qps_file.read_text(encoding="utf-8"))
        for cell in cells:
            if cell.get("_qps_locked"):
                continue
            key = (
                f"{cell['model']}_{cell['length']}_{int(cell['hit_ratio'] * 100)}"
            )
            table = overrides.get(key)
            if table and str(cell["util"]) in table:
                cell["qps"] = float(table[str(cell["util"])])

    if args.only:
        pattern = re.compile(args.only)
        cells = [c for c in cells if pattern.search(c["run_id"])]
    if args.limit:
        cells = cells[: args.limit]

    manifest_path = OUTPUT_ROOT / "manifest.csv"
    done_ids: set[str] = set()
    if args.resume and manifest_path.exists():
        existing = _load_manifest_rows(manifest_path)
        for run_id, row in existing.items():
            if row.get("status") == "ok":
                done_ids.add(run_id)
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
        "deadlock": sum(1 for r in results.values() if r["status"] == "deadlock"),
        "failed": sum(1 for r in results.values() if r["status"] == "failed"),
        "manifest": str(manifest_path),
    }
    with open(OUTPUT_ROOT / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
