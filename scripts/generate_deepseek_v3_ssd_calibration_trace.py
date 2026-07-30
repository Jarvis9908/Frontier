#!/usr/bin/env python3
"""Generate a short trace that forces HBM eviction and an SSD prefix reload."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=9)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--decode-tokens", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument(
        "--arrival-interval",
        type=float,
        default=10.0,
        help="Seconds between new sessions; use a small value for concurrency.",
    )
    args = parser.parse_args()
    if args.tokens % args.block_size:
        raise SystemExit("--tokens must be divisible by --block-size")
    if args.arrival_interval < 0:
        raise SystemExit("--arrival-interval must be >= 0")

    rows = []
    blocks = args.tokens // args.block_size
    for session_id in range(1, args.sessions + 1):
        base = 100_000 + session_id * 10_000
        rows.append(
            {
                "arrived_at": float(
                    (session_id - 1) * args.arrival_interval
                ),
                "num_prefill_tokens": args.tokens,
                "num_decode_tokens": args.decode_tokens,
                "session_id": session_id,
                "block_hash_ids": "|".join(
                    str(base + index) for index in range(blocks)
                ),
            }
        )
    # Sticky round-robin maps session 1 back to DP0. By this point the shared
    # HBM block pool has cycled through enough unique prefixes to evict it,
    # while DP0's local SSD group still owns the stored prefix.
    replay = dict(rows[0])
    replay["arrived_at"] = float(args.sessions * args.arrival_interval)
    rows.append(replay)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} requests to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
