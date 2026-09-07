#!/usr/bin/env python3
"""Generate the deterministic h90 trace used by the analytical SSD study.

The first row is a warm-up request.  Every later request reuses exactly
``ceil(0.9 * total_blocks)`` prefix blocks and receives a disjoint suffix.
The block construction is intentionally explicit: the effective hit ratio is
the block ratio, not a token-level approximation.

The output schema is the trace-replay schema consumed by Frontier.  The
experiment-only ``force_rps_prefix_lookup`` column is false for warm-up and
true for measured requests; it selects the lower-tier source without changing
the simulator's explicit GPU capacity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def block_count(tokens: int, block_size: int) -> int:
    if tokens <= 0 or block_size <= 0:
        raise ValueError("tokens and block_size must be positive")
    return max(1, math.ceil(tokens / block_size))


def build_trace_rows(
    *,
    length: int,
    num_requests: int,
    block_size: int,
    decode_tokens: int,
    interval_s: float,
    warmup_gap_s: float,
    session_id: int,
    shared_ratio: float = 0.90,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    if num_requests < 1:
        raise ValueError("num_requests must be >= 1")
    if interval_s <= 0 or warmup_gap_s < 0:
        raise ValueError("interval_s must be > 0 and warmup_gap_s must be >= 0")
    if not 0.0 < shared_ratio < 1.0:
        raise ValueError("shared_ratio must be in (0, 1)")

    total_blocks = block_count(length, block_size)
    shared_blocks = min(total_blocks, math.ceil(shared_ratio * total_blocks))
    unique_blocks = total_blocks - shared_blocks
    shared_hashes = [10_000_000 + i for i in range(shared_blocks)]

    rows: list[dict[str, object]] = []
    for request_index in range(num_requests):
        if request_index == 0:
            arrived_at = 0.0
        else:
            arrived_at = warmup_gap_s + (request_index - 1) * interval_s
        unique_hashes = [
            20_000_000 + request_index * 1_000_000 + i
            for i in range(unique_blocks)
        ]
        rows.append(
            {
                "arrived_at": round(arrived_at, 6),
                "num_prefill_tokens": int(length),
                "num_decode_tokens": int(decode_tokens),
                "session_id": int(session_id),
                "block_hash_ids": "|".join(
                    str(value) for value in (shared_hashes + unique_hashes)
                ),
                "force_rps_prefix_lookup": int(request_index > 0),
            }
        )

    metadata = {
        "length_tokens": int(length),
        "block_size": int(block_size),
        "total_blocks": int(total_blocks),
        "shared_blocks": int(shared_blocks),
        "unique_blocks": int(unique_blocks),
        "target_shared_ratio": float(shared_ratio),
        "effective_shared_ratio": shared_blocks / total_blocks,
        "num_requests": int(num_requests),
        "warmup_requests": 1,
        "measured_requests": max(num_requests - 1, 0),
        "decode_tokens": int(decode_tokens),
        "interval_s": float(interval_s),
        "warmup_gap_s": float(warmup_gap_s),
        "session_id": int(session_id),
        "hash_layout": "fixed shared prefix + request-disjoint suffix",
        "cache_source_control": "warmup normal; measured shared prefix forced to RPS",
        "physical_hbm_validation": False,
    }
    return rows, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--num-requests", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=1)
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--warmup-gap-s", type=float, default=60.0)
    parser.add_argument("--session-id", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path, default=None)
    args = parser.parse_args()

    rows, metadata = build_trace_rows(
        length=args.length,
        num_requests=args.num_requests,
        block_size=args.block_size,
        decode_tokens=args.decode_tokens,
        interval_s=args.interval_s,
        warmup_gap_s=args.warmup_gap_s,
        session_id=args.session_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metadata_path = args.metadata_output or args.output.with_suffix(".json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {len(rows)} rows to {args.output}; "
        f"blocks={metadata['total_blocks']} shared={metadata['shared_blocks']} "
        f"effective_h90={metadata['effective_shared_ratio']:.6f}"
    )


if __name__ == "__main__":
    main()
