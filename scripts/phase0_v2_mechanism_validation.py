#!/usr/bin/env python3
"""Phase 0 v2 mechanism validation (design doc §13.7).

Five checks on a small V4 32K workload:
  1. cold/warm split: warm TTFT ~= (1-hit)*cold compute + load; cold ~= full;
  2. exposure formula: deterministic mixture (p~1, M=100ms) delta for warm
     requests vs max(0, M - alpha*C_i) summed over layers;
  3. mixture statistics: observed extreme events ~= p * I/O count;
  4. pass contrast: lognormal (pass-based) vs i.i.d. mixture at same M;
  5. bandwidth anchor: effective load bandwidth vs 40 GB/s * efficiency.

Usage:
  python scripts/phase0_v2_mechanism_validation.py            # V4 32K default
  python scripts/phase0_v2_mechanism_validation.py --model k3 --length 32768
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import experiment_ssd_gc_longtail_v2 as driver  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cell(output_root: Path, cell: dict) -> dict:
    driver.OUTPUT_ROOT = output_root
    return driver.run_cell(cell)


def _load_metrics(output_root: Path, model: str, run_id: str) -> tuple[list[dict], dict]:
    run_dir = None
    for model_dir in output_root.iterdir():
        if not model_dir.is_dir():
            continue
        for workload_dir in model_dir.iterdir():
            if not workload_dir.is_dir():
                continue
            candidate = workload_dir / run_id
            if candidate.is_dir():
                run_dir = candidate
                break
    if run_dir is None:
        return [], {}
    reqs = []
    csv_path = run_dir / "request_metrics.csv"
    if csv_path.exists():
        import csv

        with open(csv_path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    row["_ttft"] = float(row["ttft"])
                except (KeyError, ValueError):
                    continue
                try:
                    row["_cached"] = int(
                        float(row.get("request_cached_prefill_tokens", 0) or 0)
                    )
                except (KeyError, ValueError):
                    row["_cached"] = 0
                reqs.append(row)
    system = {}
    sys_path = run_dir / "system_metrics.json"
    if sys_path.exists():
        system = json.loads(sys_path.read_text(encoding="utf-8"))
    return reqs, system


def _warm(reqs: list[dict], length: int, hit: float) -> list[dict]:
    threshold = 0.9 * length * hit
    return [r for r in reqs if r["_cached"] >= threshold]


def _pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    return ordered[min(int(len(ordered) * p), len(ordered) - 1)]


def _service_ms(row: dict) -> float:
    """Prefill service time excluding queueing when available."""
    try:
        return float(row.get("ttft_prefill_only") or row["_ttft"])
    except (KeyError, ValueError, TypeError):
        return row["_ttft"]


def _layerwise_load_ms(row: dict) -> float:
    try:
        return float(row.get("ttft_layerwise_load_total") or 0.0)
    except (KeyError, ValueError, TypeError):
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("v4", "k3"), default="v4")
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--num-requests", type=int, default=30)
    parser.add_argument("--hit", type=float, default=0.95)
    parser.add_argument("--qps", type=float, default=None)
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated cell names (no_gc,mixture_det,mixture_prob,lognormal)",
    )
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "outputs" / "experiments" / "ssd_gc_longtail_v2" / "phase0"),
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    model, length, hit, nreq = args.model, args.length, args.hit, args.num_requests
    if args.qps is not None:
        qps_override = args.qps
    else:
        qps_override = 0.5 / driver.analytic_service_sec(model, length, hit, nreq)

    cells = {
        "no_gc": driver._cell(
            "phase0", model, "rps_nogc", length, hit, 0.5, 1,
            freq=30, qps_override=qps_override,
        ),
        "mixture_det": driver._cell(
            "phase0", model, "rps_gc", length, hit, 0.5, 1,
            freq=30, m_ms=100.0, p_prob=0.999,
            qps_override=qps_override,
        ),
        "mixture_prob": driver._cell(
            "phase0", model, "rps_gc", length, hit, 0.5, 1,
            freq=30, m_ms=1000.0, p_prob=0.05,
            qps_override=qps_override,
        ),
        "lognormal": driver._cell(
            "phase0", model, "rps_gc", length, hit, 0.5, 1,
            freq=30, m_ms=100.0, p_prob=1e-2, gc_mode="lognormal",
            qps_override=qps_override,
        ),
    }
    if args.only:
        wanted = {name.strip() for name in args.only.split(",")}
        cells = {name: cell for name, cell in cells.items() if name in wanted}

    results: dict[str, dict] = {}
    for name, cell in cells.items():
        cell["run_id"] = f"phase0_{model}_{length // 1024}k_{name}"
        cell["num_requests"] = nreq
        cell["num_docs"] = driver._num_docs(nreq)
        cell["qps"] = round(qps_override, 6)
        cell["estimated_wall_s"] = round(
            nreq * driver.WALL_PER_REQ[model][length] * 4.0 + 180.0, 1
        )
        print(f"[phase0] running {cell['run_id']} ...")
        res = _run_cell(output_root, cell)
        reqs, system = _load_metrics(output_root, model, cell["run_id"])
        results[name] = {"cell": cell, "result": res, "reqs": reqs, "system": system}
        print(f"[phase0] {name}: {res['status']} ({res['wall_s']} s), "
              f"n_reqs={len(reqs)}")

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------
    checks: dict[str, dict] = {}
    warm_base = _warm(results["no_gc"]["reqs"], length, hit)
    cold_base = [r for r in results["no_gc"]["reqs"] if r not in warm_base]
    n_layers = 61 if model == "v4" else 93
    checks["cold_warm_split"] = {
        "n_warm": len(warm_base),
        "n_cold": len(cold_base),
        "warm_share": round(len(warm_base) / max(len(results["no_gc"]["reqs"]), 1), 3),
        "warm_service_p50_ms": round(
            _pct([_service_ms(r) for r in warm_base], 0.5), 2
        ),
        "cold_service_p50_ms": round(
            _pct([_service_ms(r) for r in cold_base], 0.5), 2
        ),
        "note": "warm service should be ~(1-hit) of cold service + load",
    }

    # Exposure formula (deterministic mixture).
    warm_det = _warm(results["mixture_det"]["reqs"], length, hit)
    if warm_det and warm_base:
        base_by_id = {r.get("Request Id"): r for r in warm_base}
        delta = [
            g["_ttft"] - base_by_id[g.get("Request Id")]["_ttft"]
            for g in warm_det
            if g.get("Request Id") in base_by_id
        ]
        # Per-layer compute = warm service (excluding load) / num layers.
        warm_service = [
            _service_ms(r) - _layerwise_load_ms(r) for r in warm_base
        ]
        c_i = _pct(warm_service, 0.5) / n_layers
        predicted_alpha1 = max(0.0, 100.0 - c_i) * n_layers
        predicted_alpha2 = max(0.0, 100.0 - 2 * c_i) * n_layers
        measured_p50 = _pct(delta, 0.5)
        checks["exposure_formula"] = {
            "per_layer_compute_ms": round(c_i, 2),
            "predicted_delta_alpha1_ms": round(predicted_alpha1, 1),
            "predicted_delta_alpha2_ms": round(predicted_alpha2, 1),
            "measured_delta_p50_ms": round(measured_p50, 1),
            "measured_delta_p99_ms": round(_pct(delta, 0.99), 1),
            "pass": (
                predicted_alpha2 * 0.7 <= measured_p50 <= predicted_alpha1 * 1.3
            ),
        }

    # Mixture statistics: observed extreme events vs p * I/O count.
    stats = results["mixture_prob"]["system"].get(
        "multi_level_kv_cache_statistics", {}
    ).get("rps_gc", {})
    observed_extreme = stats.get("ssd_gc_extreme_io_count", 0)
    total_io = (
        len(_warm(results["mixture_prob"]["reqs"], length, hit)) * n_layers
    )
    expected_extreme = 0.05 * total_io
    checks["mixture_stats"] = {
        "observed_extreme_io": observed_extreme,
        "expected_extreme_io": round(expected_extreme, 1),
        "total_io_estimate": total_io,
        "pass": expected_extreme > 0 and abs(observed_extreme - expected_extreme) <= max(
            expected_extreme * 0.5, 3.0
        ),
    }

    # Pass contrast: lognormal p99 warm delta vs mixture p99 warm delta.
    warm_logn = _warm(results["lognormal"]["reqs"], length, hit)
    warm_mix = _warm(results["mixture_prob"]["reqs"], length, hit)
    if warm_logn and warm_mix and warm_base:
        base_by_id = {r.get("Request Id"): r for r in warm_base}
        d_logn = [
            g["_ttft"] - base_by_id[g.get("Request Id")]["_ttft"]
            for g in warm_logn
            if g.get("Request Id") in base_by_id
        ]
        d_mix = [
            g["_ttft"] - base_by_id[g.get("Request Id")]["_ttft"]
            for g in warm_mix
            if g.get("Request Id") in base_by_id
        ]
        checks["pass_contrast"] = {
            "lognormal_delta_p99_ms": round(_pct(d_logn, 0.99), 2),
            "mixture_delta_p99_ms": round(_pct(d_mix, 0.99), 2),
            "note": "pass-based stalls should block bursts; compare tails",
        }

    # Bandwidth anchor acceptance.
    rps_stats = results["no_gc"]["system"].get(
        "multi_level_kv_cache_statistics", {}
    )
    load_count = rps_stats.get("rps_load_count", 0)
    load_time_ms = sum(
        _layerwise_load_ms(r) for r in results["no_gc"]["reqs"]
    )
    bytes_per_token_layer = 584.0 if model == "v4" else 1024.0
    loaded_bytes = (
        sum(r["_cached"] for r in results["no_gc"]["reqs"])
        * bytes_per_token_layer
        * n_layers
    )
    eff_bw_gbps = (
        loaded_bytes / max(load_time_ms, 1e-6) * 1e3 / 1e9
        if load_time_ms > 0
        else float("nan")
    )
    anchor_gbps = 40.0 * 0.7
    checks["bandwidth_anchor"] = {
        "load_count": load_count,
        "load_time_ms": round(load_time_ms, 3),
        "loaded_bytes": loaded_bytes,
        "effective_pool_bw_gbps": round(eff_bw_gbps, 2)
        if math.isfinite(eff_bw_gbps)
        else None,
        "anchor_read_x_eff_gbps": anchor_gbps,
        "pass": math.isfinite(eff_bw_gbps) and 0.2 <= eff_bw_gbps / anchor_gbps <= 3.0,
        "note": "contention/domain sharing lowers effective pool bandwidth",
    }

    out = {"checks": checks, "runs": {
        k: {"status": v["result"]["status"], "wall_s": v["result"]["wall_s"]}
        for k, v in results.items()
    }}
    (output_root / "phase0_validation.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
