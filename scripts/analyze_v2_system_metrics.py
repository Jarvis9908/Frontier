#!/usr/bin/env python3
"""System-level performance analysis for the v2 report (Q1/Q2 extension).

Computes per-run system metrics (duration, throughput, busy NPU utilization,
RPS load time/count, hit ratio) and pairs GC runs with their no-GC twins to
derive:
- duration inflation and throughput ratio (overall system performance);
- NPU busy-utilization drop (GC idle-wait cost);
- relative TTFT inflation (% vs baseline warm p50) and optimization relative
  reduction.

Output: outputs/experiments/ssd_gc_longtail_v2/system_perf_v2.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "experiments" / "ssd_gc_longtail_v2"


def find_dir(run_id: str) -> Path | None:
    for md in ("deepseek_ai_deepseek_v4_pro", "moonshotai_kimi_k3"):
        base = ROOT / md / "online_serving"
        if not base.exists():
            continue
        for cand in {run_id, run_id.replace(".", "_"), run_id.lower().replace(".", "_")}:
            p = base / cand
            if p.is_dir():
                return p
    return None


def system_metrics(run_dir: Path) -> dict:
    sysm = run_dir / "system_metrics.json"
    if not sysm.exists():
        return {}
    s = json.loads(sysm.read_text(encoding="utf-8"))
    tp = s.get("throughput_metrics") or {}
    mkv = s.get("multi_level_kv_cache_statistics") or {}
    pc = s.get("prefix_cache_statistics") or {}
    mem = s.get("memory_utilization_percent") or {}
    out = {
        "duration_s": tp.get("total_duration_seconds"),
        "requests_per_second": tp.get("requests_per_second"),
        "tokens_per_second": tp.get("tokens_per_second"),
        "decode_tokens_per_second": tp.get("decode_tokens_per_second"),
        "rps_load_time_ms": mkv.get(
            "rps_load_time_ms", mkv.get("load_time_ms")
        ),
        "rps_load_count": mkv.get("rps_load_count"),
        "hit_ratio": pc.get("hit_ratio"),
        "memory_util_pct": (mem.get("MONOLITHIC") if isinstance(mem, dict) else None),
    }
    req = run_dir / "request_metrics.csv"
    if req.exists():
        busy = 0.0
        with open(req, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    busy += float(r.get("prefill_execution_plus_preemption") or 0) + float(
                        r.get("decode_e2e_time") or 0
                    )
                except ValueError:
                    pass
        out["busy_util"] = (
            round(busy / 1000.0 / out["duration_s"], 4)
            if out.get("duration_s")
            else None
        )
    return out


def fnum(v):
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def main() -> None:
    manifest = list(csv.DictReader(open(ROOT / "manifest.csv", encoding="utf-8-sig")))
    summary = list(csv.DictReader(open(ROOT / "summary_metrics_v2.csv", encoding="utf-8")))
    ok = [r for r in manifest if r.get("status") == "ok"]

    def twin_key(cell):
        return (
            cell["model"], int(cell["length"]), float(cell["hit_ratio"]),
            float(cell["util"]), int(cell["seed"]), cell["io_mode"],
            int(cell["num_servers"]), float(cell["bw_efficiency"]),
            cell["arrival_mode"],
        )

    nogc_by_key = {
        twin_key(r): r
        for r in ok
        if r.get("arm") == "rps_nogc"
    }
    # baseline warm p50 from the analyzed summary (no-gc rows)
    base_p50 = {}
    for r in summary:
        if r.get("arm") == "rps_nogc" and r.get("ttft_warm_p50_ms"):
            base_p50[twin_key(r)] = fnum(r.get("ttft_warm_p50_ms"))

    rows_out = []
    for cell in ok:
        d = find_dir(cell["run_id"])
        if d is None:
            continue
        sysm = system_metrics(d)
        row = {
            "phase": cell.get("phase"),
            "model": cell.get("model"),
            "length": cell.get("length"),
            "arm": cell.get("arm"),
            "hit_ratio": cell.get("hit_ratio"),
            "util": cell.get("util"),
            "m_ms": cell.get("m_ms"),
            "p_prob": cell.get("p_prob"),
            "run_id": cell.get("run_id"),
        }
        row.update(sysm)
        if cell.get("arm") == "rps_gc":
            key = twin_key(cell)
            ng = nogc_by_key.get(key)
            ng_dir = find_dir(ng["run_id"]) if ng else None
            ng_sysm = system_metrics(ng_dir) if ng_dir else {}
            dur_ng = fnum(ng_sysm.get("duration_s")) or 0
            dur_gc = fnum(sysm.get("duration_s")) or 0
            rps_ng = fnum(ng_sysm.get("requests_per_second")) or 0
            rps_gc = fnum(sysm.get("requests_per_second")) or 0
            util_ng = fnum(ng_sysm.get("busy_util")) or 0
            util_gc = fnum(sysm.get("busy_util")) or 0
            base = base_p50.get(key)
            delta = None
            for s in summary:
                if s.get("run_id") == cell.get("run_id"):
                    delta = fnum(s.get("delta_ttft_warm_p50_ms"))
                    break
            row["duration_inflation_pct"] = (
                round((dur_gc / dur_ng - 1) * 100, 1) if dur_ng > 0 else None
            )
            row["throughput_ratio"] = (
                round(rps_gc / rps_ng, 3) if rps_ng > 0 else None
            )
            tokens_ng = fnum(ng_sysm.get("tokens_per_second")) or 0
            tokens_gc = fnum(sysm.get("tokens_per_second")) or 0
            row["tokens_ratio"] = (
                round(tokens_gc / tokens_ng, 3) if tokens_ng > 0 else None
            )
            row["eff_util_pct"] = (
                round(min(100.0 * tokens_gc / tokens_ng, 100.0), 1)
                if tokens_ng > 0
                else None
            )
            if base and delta is not None:
                row["relative_ttft_inflation_pct"] = round(delta / base * 100, 1)
        rows_out.append(row)

    fields = [
        "phase", "model", "length", "arm", "hit_ratio", "util", "m_ms", "p_prob",
        "run_id", "duration_s", "requests_per_second", "tokens_per_second",
        "decode_tokens_per_second", "busy_util", "rps_load_time_ms",
        "rps_load_count", "hit_ratio", "memory_util_pct",
        "duration_inflation_pct", "throughput_ratio", "tokens_ratio",
        "eff_util_pct", "relative_ttft_inflation_pct",
    ]
    with open(ROOT / "system_perf_v2.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    # Print representative table: V4/K3 x 32K/128K/1M x no-GC / weak / strong
    print(
        f"{'model':>4} {'len':>6} {'arm':>7} {'dur_inf%':>8} {'thr_ratio':>9} "
        f"{'tokens_ratio':>11} {'eff_util%':>9} {'rel_inf%':>8} {'load_ms':>9}"
    )
    for model in ("v4", "k3"):
        for L in (32768, 131072, 1048576):
            for arm, pm in (("rps_nogc", None), ("rps_gc", (1e-2, 100)), ("rps_gc", (1e-1, 1000))):
                r = next(
                    (
                        x
                        for x in rows_out
                        if x["model"] == model
                        and int(x["length"]) == L
                        and x["arm"] == arm
                        and (
                            pm is None
                            or (abs(float(x["p_prob"]) - pm[0]) < 1e-12
                                and abs(float(x["m_ms"]) - pm[1]) < 1e-9)
                        )
                        and x["phase"] == "v2_gc_grid"
                    ),
                    None,
                )
                if r is None:
                    continue
                print(
                    f"{model:>4} {L // 1024:>5}k {arm:>7} "
                    f"{r.get('duration_inflation_pct') or 0:8.1f} "
                    f"{r.get('throughput_ratio') or 0:9.3f} "
                    f"{r.get('tokens_ratio') or 0:11.3f} "
                    f"{r.get('eff_util_pct') or 0:9.1f} "
                    f"{r.get('relative_ttft_inflation_pct') or 0:8.1f} "
                    f"{r.get('rps_load_time_ms') or 0:9.0f}"
                )
    print(f"\nwrote {ROOT / 'system_perf_v2.csv'}")


if __name__ == "__main__":
    main()
