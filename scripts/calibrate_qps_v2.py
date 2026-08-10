#!/usr/bin/env python3
"""QPS calibration for the v2 agent-GC experiment (design doc §13.3).

The v2 driver seeds QPS with an analytic M/D/1 proxy:
``qps = util / E[S]`` where E[S] uses measured cold service times and the
trace's warm share. This script optionally verifies the proxy by running a
short no-GC cell per (model, length, hit) combo, measuring the true busy
utilization (sum of per-request service time / simulation duration), and
writing a linear correction (slope = measured_util / offered_qps) used to
derive QPS for the 50/75/90% utilization targets.

Output: ``outputs/experiments/ssd_gc_longtail_v2/qps_file.json`` in the
driver's override format::

    {"v4_32768_95": {"0.5": qps, "0.75": qps, "0.9": qps}, ...}

Usage:
  # analytic-only (no runs): writes qps for every combo
  python scripts/calibrate_qps_v2.py

  # verify representative combos with short no-GC runs
  python scripts/calibrate_qps_v2.py --verify --model v4 \
      --lengths 32768,131072 --hits 0.85,0.95
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import experiment_ssd_gc_longtail_v2 as driver  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = driver.OUTPUT_ROOT
QPS_FILE = OUTPUT_ROOT / "qps_file.json"
CALIB_FILE = OUTPUT_ROOT / "qps_calibration_v2.json"

# Calibration run sizes (small; enough for a utilization point, not tail stats).
CALIB_REQUESTS = {
    32768: 10,
    65536: 10,
    131072: 6,
    262144: 5,
    524288: 4,
    1048576: 4,
}


def _busy_utilization(run_dir: Path) -> tuple[float | None, float | None]:
    """Busy utilization = sum(request service) / simulation duration."""
    req_path = run_dir / "request_metrics.csv"
    sys_path = run_dir / "system_metrics.json"
    if not req_path.exists() or not sys_path.exists():
        return None, None
    busy_ms = 0.0
    with open(req_path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                prefill = float(
                    row.get("prefill_execution_plus_preemption") or 0.0
                )
                decode = float(row.get("decode_e2e_time") or 0.0)
            except (KeyError, ValueError):
                continue
            busy_ms += prefill + decode
    system = json.loads(sys_path.read_text(encoding="utf-8"))
    duration = (system.get("throughput_metrics") or {}).get(
        "total_duration_seconds"
    )
    if not duration:
        return None, None
    return busy_ms / 1000.0 / float(duration), duration


def _find_run_dir(output_root: Path, model: str, run_id: str) -> Path | None:
    for model_dir in output_root.iterdir():
        if not model_dir.is_dir():
            continue
        for workload_dir in model_dir.iterdir():
            if not workload_dir.is_dir():
                continue
            candidate = workload_dir / run_id
            if candidate.is_dir():
                return candidate
    return None


def _combos(models, lengths, hits):
    for model in models:
        for length in lengths:
            for hit in hits:
                yield model, length, hit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--model", choices=("v4", "k3"), default=None,
        help="Restrict verification to one model (default: both).",
    )
    parser.add_argument(
        "--lengths", type=str, default="32768,65536,131072,262144,524288,1048576"
    )
    parser.add_argument("--hits", type=str, default="0.85,0.95")
    parser.add_argument("--target-util", type=float, default=0.75)
    args = parser.parse_args()

    models = (args.model,) if args.model else ("v4", "k3")
    lengths = tuple(int(x) for x in args.lengths.split(","))
    hits = tuple(float(x) for x in args.hits.split(","))
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    calibration: dict = {}
    if CALIB_FILE.exists():
        try:
            calibration = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
        except Exception:
            calibration = {}
    if args.verify:
        driver.OUTPUT_ROOT = OUTPUT_ROOT
        for model, length, hit in _combos(models, lengths, hits):
            nreq = CALIB_REQUESTS.get(length, 6)
            e_s = driver.analytic_service_sec(model, length, hit, nreq)
            qps_seed = round(args.target_util / max(e_s, 1e-6), 6)
            cell = driver._cell(
                "calib", model, "rps_nogc", length, hit, args.target_util, 1,
                freq=30, qps_override=qps_seed,
            )
            cell["run_id"] = (
                f"calib_{model}_{length // 1024}k_h{int(hit * 100)}"
            )
            cell["num_requests"] = nreq
            cell["num_docs"] = driver._num_docs(nreq)
            cell["qps"] = qps_seed
            cell["estimated_wall_s"] = round(
                nreq * driver.WALL_PER_REQ[model][length] * 4.0 + 180.0, 1
            )
            print(
                f"[calib] {cell['run_id']} qps_seed={qps_seed} "
                f"E[S]={e_s:.2f}s n={nreq}"
            )
            result = driver.run_cell(cell)
            run_dir = _find_run_dir(OUTPUT_ROOT, model, cell["run_id"])
            util, duration = (
                _busy_utilization(run_dir) if run_dir is not None else (None, None)
            )
            status = result["status"]
            print(
                f"[calib] {cell['run_id']}: {status} ({result['wall_s']} s) "
                f"util={util if util is not None else 'n/a'}"
            )
            if status == "ok" and util and util > 0:
                slope = util / max(qps_seed, 1e-9)
                calibration[f"{model}_{length}_{int(hit * 100)}"] = {
                    "measured_util": round(util, 4),
                    "duration_s": round(duration, 1),
                    "qps_seed": qps_seed,
                    "slope": round(slope, 6),
                    "qps": {
                        "0.5": round(0.5 / slope, 6),
                        "0.75": round(0.75 / slope, 6),
                        "0.9": round(0.9 / slope, 6),
                    },
                }
            else:
                calibration[f"{model}_{length}_{int(hit * 100)}"] = {
                    "status": status,
                    "note": "analytic fallback",
                }
        CALIB_FILE.write_text(
            json.dumps(calibration, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # Build the driver qps override file: measured slope where available,
    # analytic proxy otherwise (with per-model length-bucket correction from
    # verified combos, so unverified combos inherit the nearest verified one).
    verified: dict = {}
    for key, entry in calibration.items():
        if entry.get("qps"):
            model, length, hit = key.split("_")
            verified.setdefault(model, []).append(
                (int(length), entry["slope"])
            )

    qps_file: dict = {}
    for model, length, hit in _combos(
        ("v4", "k3"), driver.LENGTHS, driver.HITS
    ):
        nreq = driver.REQUESTS[model][length]
        e_s = driver.analytic_service_sec(model, length, hit, nreq)
        key = f"{model}_{length}_{int(hit * 100)}"
        if key in calibration and calibration[key].get("qps"):
            qps_file[key] = calibration[key]["qps"]
            continue
        # Nearest verified slope for this model (by length), scaled by the
        # cold-service ratio so long lengths do not inherit a short-length
        # slope (which would oversaturate the QPS).
        slope = None
        if verified.get(model):
            ref_length, ref_slope = min(
                verified[model], key=lambda item: abs(item[0] - length)
            )
            ratio = (
                driver.COLD_SERVICE_SIM[model][length]
                / driver.COLD_SERVICE_SIM[model][ref_length]
            )
            slope = ref_slope * ratio
        if slope:
            qps_file[key] = {
                "0.5": round(0.5 / slope, 6),
                "0.75": round(0.75 / slope, 6),
                "0.9": round(0.9 / slope, 6),
            }
        else:
            qps_file[key] = {
                "0.5": round(0.5 / e_s, 6),
                "0.75": round(0.75 / e_s, 6),
                "0.9": round(0.9 / e_s, 6),
            }
    QPS_FILE.write_text(
        json.dumps(qps_file, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {QPS_FILE}")


if __name__ == "__main__":
    main()
