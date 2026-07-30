#!/usr/bin/env python3
"""Generate theory-only DeepSeek-V3 KV transport and GC envelopes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[1]


EFFICIENCY_CASES = {
    "pessimistic": {"ssd": 0.50, "host": 0.30},
    "base": {"ssd": 0.70, "host": 0.50},
    "optimistic": {"ssd": 0.90, "host": 0.70},
}

MEDIA = {
    "A": {"read_gbps": 20.0, "write_gbps": 10.0, "gds": True},
    "B": {"read_gbps": 7.0, "write_gbps": 5.0, "gds": False},
}

GC_CASES = {
    "low": {"median_ms": 1.0, "sigma": 0.5, "write_interval_gb": 16.0},
    "base": {"median_ms": 10.0, "sigma": 1.0, "write_interval_gb": 4.0},
    "high": {"median_ms": 100.0, "sigma": 1.5, "write_interval_gb": 1.0},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kv_bytes_per_token(*, dtype_bytes: int, tp: int = 8) -> int:
    """MLA runtime KV footprint per NPU from the checked-in model config."""
    runtime_kv_heads = 1
    runtime_head_size = 576
    layers = 61
    local_heads = math.ceil(runtime_kv_heads / tp)
    return dtype_bytes * local_heads * runtime_head_size * layers


def transport_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for dtype_name, dtype_bytes in (("fp8", 1), ("bf16", 2)):
        bytes_per_token = kv_bytes_per_token(dtype_bytes=dtype_bytes)
        for tokens in (1024, 4096, 16384, 65536, 262144, 1_000_000):
            payload = tokens * bytes_per_token
            for media_name, media in MEDIA.items():
                for case_name, efficiency in EFFICIENCY_CASES.items():
                    ssd_bw = media["read_gbps"] * efficiency["ssd"] * 1e9
                    host_bw = 56.0 * efficiency["host"] * 1e9
                    ssd_ms = payload / ssd_bw * 1000.0
                    host_ms = 0.0 if media["gds"] else payload / host_bw * 1000.0
                    rows.append(
                        {
                            "dtype": dtype_name,
                            "dtype_bytes": dtype_bytes,
                            "prefix_tokens": tokens,
                            "kv_bytes_per_token_per_npu": bytes_per_token,
                            "payload_gib_per_npu": payload / 1024**3,
                            "media": media_name,
                            "gds": bool(media["gds"]),
                            "efficiency_case": case_name,
                            "ssd_efficiency": efficiency["ssd"],
                            "host_efficiency": efficiency["host"],
                            "ssd_read_gbps_peak": media["read_gbps"],
                            "host_link_gbps_peak": 56.0,
                            "ssd_service_ms": ssd_ms,
                            "host_stage_ms": host_ms,
                            "load_lower_bound_ms": ssd_ms + host_ms,
                        }
                    )
    return rows


def gc_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for name, case in GC_CASES.items():
        mu = math.log(case["median_ms"])
        for quantile in (0.5, 0.95, 0.99, 0.999):
            stall = math.exp(mu + case["sigma"] * norm.ppf(quantile))
            rows.append(
                {
                    "gc_case": name,
                    "write_interval_gb": case["write_interval_gb"],
                    "median_ms": case["median_ms"],
                    "sigma": case["sigma"],
                    "quantile": quantile,
                    "stall_ms": stall,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "outputs/deepseek_v3_theoretical_envelope",
    )
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    transport_path = root / "transport_envelope.csv"
    gc_path = root / "gc_assumption_envelope.csv"
    pd.DataFrame(transport_rows()).to_csv(transport_path, index=False)
    pd.DataFrame(gc_rows()).to_csv(gc_path, index=False)
    metadata = {
        "status": "theory-only-conditional",
        "model": {
            "name": "deepseek-v3",
            "layers": 61,
            "runtime_kv_heads": 1,
            "runtime_head_size": 576,
            "attention_tp": 8,
        },
        "assumptions": {
            "efficiency_cases": EFFICIENCY_CASES,
            "media": MEDIA,
            "gc_cases": GC_CASES,
            "gc_note": (
                "GC distributions are explicit sensitivity assumptions, not "
                "vendor measurements."
            ),
        },
        "artifacts": {
            transport_path.name: sha256(transport_path),
            gc_path.name: sha256(gc_path),
        },
    }
    metadata_path = root / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(pd.DataFrame(transport_rows()).to_string(index=False))
    print(pd.DataFrame(gc_rows()).to_string(index=False))
    print(f"Wrote theory-only envelope to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
