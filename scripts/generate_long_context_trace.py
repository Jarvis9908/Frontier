#!/usr/bin/env python3
"""Generate long-context online trace fixtures for the SSD-GC study.

Output CSV columns: ``arrived_at, num_prefill_tokens, num_decode_tokens,
session_id, block_hash_ids`` (design: docs/experiments/ssd_gc_longtail_online.md).

Hash scheme (deterministic, disjoint ranges):
- system prompt blocks: 1_000_000 + block index (shared by every request);
- document prefix blocks: 2_000_000 + doc*1_000_000 + block index;
- request-unique suffix blocks: 3_000_000 + req*1_000_000 + block index.

Hit ratio = (system + doc shared blocks) / total blocks. Documents are
assigned to requests with Zipf heat; ``session_id`` is the doc id so
``cache_domain_assignment=session_hash`` maps a hot doc to one domain.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _blocks(tokens: int, block_size: int) -> int:
    return max(int(math.ceil(tokens / block_size)), 1)


def _hash_list(start: int, count: int) -> list[int]:
    return [start + i for i in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=131072,
                        help="Prompt length in tokens (32K..1M).")
    parser.add_argument("--num-requests", type=int, default=500)
    parser.add_argument("--hit-ratio", type=float, default=0.0,
                        help="Shared-prefix fraction of the prompt (0..0.95).")
    parser.add_argument("--system-prompt-tokens", type=int, default=4096)
    parser.add_argument("--num-docs", type=int, default=64)
    parser.add_argument("--zipf-exponent", type=float, default=1.2)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument(
        "--arrival-mode",
        choices=("fixed", "poisson", "gamma"),
        default="fixed",
        help="Inter-arrival process: fixed interval, Poisson (exp), or Gamma(CV).",
    )
    parser.add_argument("--interval-sec", type=float, default=0.05,
                        help="Fixed inter-arrival time in seconds (arrival-mode=fixed).")
    parser.add_argument("--qps", type=float, default=None,
                        help="Arrival rate for poisson/gamma (default 1/interval-sec).")
    parser.add_argument("--gamma-cv", type=float, default=2.0,
                        help="Coefficient of variation for gamma arrivals.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not 0.0 <= args.hit_ratio <= 0.95:
        parser.error("--hit-ratio must be in [0, 0.95]")
    if args.length <= args.system_prompt_tokens:
        parser.error("--length must be > --system-prompt-tokens")
    if args.num_docs < 1:
        parser.error("--num-docs must be >= 1")

    rng = np.random.default_rng(args.seed)
    qps = args.qps if args.qps is not None else (1.0 / args.interval_sec)
    if args.arrival_mode in ("poisson", "gamma") and qps <= 0:
        parser.error("--qps must be > 0 for poisson/gamma arrivals")
    total_blocks = _blocks(args.length, args.block_size)
    sys_blocks = _blocks(args.system_prompt_tokens, args.block_size)
    shared_blocks = max(
        int(math.floor(args.length * args.hit_ratio / args.block_size)),
        sys_blocks if args.hit_ratio > 0 else 0,
    )
    shared_blocks = min(shared_blocks, total_blocks)
    doc_blocks = max(shared_blocks - sys_blocks, 0)
    unique_blocks = total_blocks - shared_blocks

    sys_hashes = _hash_list(1_000_000, sys_blocks)
    # One fixed document-prefix hash range per doc id.
    doc_hash_ranges = {
        d: _hash_list(2_000_000 + d * 1_000_000, doc_blocks)
        for d in range(args.num_docs)
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "arrived_at",
                "num_prefill_tokens",
                "num_decode_tokens",
                "session_id",
                "block_hash_ids",
            ]
        )
        arrival_time = 0.0
        for req in range(args.num_requests):
            if args.arrival_mode == "fixed":
                arrival_time = float(req) * args.interval_sec
            elif args.arrival_mode == "poisson":
                arrival_time += float(rng.exponential(1.0 / qps))
            else:  # gamma
                shape = 1.0 / (args.gamma_cv**2)
                scale = (args.gamma_cv**2) / qps
                arrival_time += float(rng.gamma(shape, scale))
            arrived_at = round(arrival_time, 6)
            doc = int(rng.zipf(args.zipf_exponent) % args.num_docs)
            doc_hashes = doc_hash_ranges[doc]
            unique_hashes = _hash_list(
                3_000_000 + req * 1_000_000, unique_blocks
            )
            hashes = sys_hashes + doc_hashes + unique_hashes
            writer.writerow(
                [
                    arrived_at,
                    args.length,
                    args.decode_tokens,
                    doc,
                    "|".join(str(h) for h in hashes),
                ]
            )

    print(
        f"wrote {args.num_requests} requests to {args.output}: "
        f"length={args.length} hit_ratio={args.hit_ratio} "
        f"sys={sys_blocks} doc={doc_blocks} unique={unique_blocks} blocks"
    )


if __name__ == "__main__":
    main()
