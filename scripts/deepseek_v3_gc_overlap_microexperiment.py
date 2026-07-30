#!/usr/bin/env python3
"""Deterministic DeepSeek-V3 KV-load/SSD-GC overlap microexperiment.

This experiment intentionally bypasses workload-dependent HBM eviction.  It
opens a known GC window, injects one prefix-cache load inside that window, and
measures the bandwidth time, layer-wise-hidden time, GC queue wait, and exposed
load-gate delay independently.  The output is mechanism validation, not a
calibrated prediction of production TTFT.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontier.kv_cache.multi_tier_storage.ssd_tier import SSDTier
from frontier.kv_cache.multi_tier_storage.tier_latency import (
    TierLatencyCalculator,
)


MODEL_CONFIG = REPO_ROOT / "data/config/models/deepseek-v3.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance() -> dict[str, object]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=REPO_ROOT, text=True
        ).splitlines()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
        status = ["git metadata unavailable"]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": bool(status),
        "git_status_short": status,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "invocation": [sys.executable, *sys.argv],
    }


def deepseek_v3_kv_bytes_per_token() -> int:
    """Return original DeepSeek-V3 MLA KV bytes per token per TP rank.

    DeepSeek-V3 stores the compressed MLA latent (kv_lora_rank) and RoPE key
    component (qk_rope_head_dim) for every transformer layer.  The checked-in
    model uses bfloat16 KV cache, hence two bytes per element.
    """

    config = json.loads(MODEL_CONFIG.read_text(encoding="utf-8"))
    elements_per_layer = (
        int(config["kv_lora_rank"]) + int(config["qk_rope_head_dim"])
    )
    return int(config["num_hidden_layers"]) * elements_per_layer * 2


def run_case(
    *,
    profile: str,
    cached_tokens: int,
    stall_ms: float,
    layerwise: bool,
    load_arrival_ms: float,
    per_layer_compute_ms: float,
    overlap_efficiency: float,
) -> dict[str, object]:
    if profile == "ssd_a":
        gds = True
        read_gbps = 20.0
        direct_gbps = 20.0
    elif profile == "ssd_b":
        gds = False
        read_gbps = 7.0
        direct_gbps = 0.0
    else:
        raise ValueError(f"unsupported profile: {profile}")

    kv_bytes_per_token = deepseek_v3_kv_bytes_per_token()
    load_bytes = cached_tokens * kv_bytes_per_token
    latency = TierLatencyCalculator(
        host_link_bandwidth_gbps=56.0,
        dram_to_ssd_read_bandwidth_gbps=read_gbps,
        dram_to_ssd_write_bandwidth_gbps=10.0 if gds else 5.0,
        ssd_direct_bandwidth_gbps=direct_gbps,
        gds_enabled=gds,
        ssd_active=True,
    )
    raw_sec = latency.load_latency(load_bytes)
    effective_sec = (
        latency.layerwise_effective_load_latency(
            load_bytes,
            num_layers=61,
            per_layer_compute_sec=per_layer_compute_ms / 1000.0,
            efficiency=overlap_efficiency,
        )
        if layerwise
        else raw_sec
    )

    arrival_sec = load_arrival_ms / 1000.0
    gc_enabled = stall_ms > 0.0
    tier = SSDTier(
        capacity_blocks=2,
        bytes_per_block=1,
        enable_gc=gc_enabled,
        gc_trigger_write_bytes=1,
        gc_lognormal_mu=math.log(stall_ms) if gc_enabled else 0.0,
        gc_lognormal_sigma=0.0,
        gc_random_seed=0,
        gc_service_policy_type="full_block",
        serialize_io=True,
    )

    gc_end_sec = 0.0
    if gc_enabled:
        gc_events = tier.record_write(0.0, 1)
        if len(gc_events) != 2:
            raise RuntimeError("deterministic GC trigger did not emit event pair")
        gc_end_sec = float(gc_events[1].time)

    completed: list[float] = []
    enqueued, direct_end, _ = tier.plan_io(
        arrival_sec,
        effective_sec,
        lambda end_time: completed.append(float(end_time)),
    )
    if enqueued:
        tier.on_gc_end(gc_end_sec)
        if len(completed) != 1:
            raise RuntimeError("queued load was not released exactly once")
        end_sec = completed[0]
    else:
        if direct_end is None:
            raise RuntimeError("direct load has no completion time")
        end_sec = float(direct_end)

    exposed_sec = max(0.0, end_sec - arrival_sec)
    queue_sec = max(0.0, exposed_sec - effective_sec)
    return {
        "profile": profile,
        "gds_enabled": int(gds),
        "cached_tokens": cached_tokens,
        "kv_bytes_per_token_per_npu": kv_bytes_per_token,
        "load_gib": load_bytes / (1024**3),
        "gc_stall_ms": stall_ms,
        "load_arrival_ms": load_arrival_ms,
        "load_overlapped_gc": int(enqueued),
        "layerwise": int(layerwise),
        "raw_load_ms": raw_sec * 1000.0,
        "layerwise_hidden_ms": (raw_sec - effective_sec) * 1000.0,
        "effective_bandwidth_load_ms": effective_sec * 1000.0,
        "gc_queue_wait_ms": queue_sec * 1000.0,
        "exposed_load_gate_ms": exposed_sec * 1000.0,
        "ttft_delta_proxy_ms": exposed_sec * 1000.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-tokens", type=int, default=4096)
    parser.add_argument("--gc-stalls-ms", default="0,1,5,20,100")
    parser.add_argument("--load-arrival-ms", type=float, default=0.1)
    parser.add_argument("--per-layer-compute-ms", type=float, default=1.0)
    parser.add_argument("--overlap-efficiency", type=float, default=0.8)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPO_ROOT
            / "outputs/deepseek_v3_ssd_gc_overlap/microexperiment.csv"
        ),
    )
    args = parser.parse_args()
    if args.cached_tokens <= 0:
        raise SystemExit("--cached-tokens must be > 0")
    if args.load_arrival_ms < 0:
        raise SystemExit("--load-arrival-ms must be >= 0")
    if not 0.0 <= args.overlap_efficiency <= 1.0:
        raise SystemExit("--overlap-efficiency must be in [0, 1]")

    stalls = [
        float(value)
        for value in args.gc_stalls_ms.split(",")
        if value.strip()
    ]
    if not stalls or any(value < 0 for value in stalls):
        raise SystemExit("--gc-stalls-ms must contain non-negative values")

    rows = [
        run_case(
            profile=profile,
            cached_tokens=args.cached_tokens,
            stall_ms=stall_ms,
            layerwise=layerwise,
            load_arrival_ms=args.load_arrival_ms,
            per_layer_compute_ms=args.per_layer_compute_ms,
            overlap_efficiency=args.overlap_efficiency,
        )
        for profile in ("ssd_a", "ssd_b")
        for stall_ms in stalls
        for layerwise in (False, True)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata_path = args.output.with_name(f"{args.output.stem}_metadata.json")
    metadata = {
        "status": "mechanism-only-uncalibrated",
        "provenance": provenance(),
        "parameters": {
            "cached_tokens": args.cached_tokens,
            "gc_stalls_ms": stalls,
            "load_arrival_ms": args.load_arrival_ms,
            "per_layer_compute_ms": args.per_layer_compute_ms,
            "overlap_efficiency": args.overlap_efficiency,
        },
        "inputs": {
            "model_config": {
                "path": str(MODEL_CONFIG),
                "sha256": file_sha256(MODEL_CONFIG),
            }
        },
        "artifacts": {
            "results_csv": {
                "path": str(args.output.resolve()),
                "sha256": file_sha256(args.output),
                "rows": len(rows),
            }
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        "profile gc_ms lw raw_ms hidden_ms queue_ms exposed_ms "
        "overlap"
    )
    for row in rows:
        print(
            f"{row['profile']:7} {row['gc_stall_ms']:6.1f} "
            f"{row['layerwise']:2d} {row['raw_load_ms']:7.3f} "
            f"{row['layerwise_hidden_ms']:9.3f} "
            f"{row['gc_queue_wait_ms']:8.3f} "
            f"{row['exposed_load_gate_ms']:10.3f} "
            f"{row['load_overlapped_gc']}"
        )
    print(f"Wrote {len(rows)} rows to {args.output.resolve()}")
    print(f"Wrote provenance to {metadata_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
