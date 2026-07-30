#!/usr/bin/env python3
"""Generate multi-agent workload traces for DeepSeek V3 + multi-tier KV cache experiments.

Designed for GC tail-latency experiments where the key mechanism is:
  1. Multi-agent sessions with growing shared prefixes (prefix caching)
  2. HBM sized small enough that concurrent sessions overflow → eviction to SSD
  3. Subsequent turns reload evicted prefixes from SSD → KV load events
  4. Cumulative SSD writes trigger GC → stochastic tail latency injection

DeepSeek V3 MLA KV cache:
  Per token: ~35 KB (61 layers × 576 bytes/layer, FP8)
  Per block (16 tokens): ~560 KB

Three built-in presets:
  --preset quick     Phase A: parameter scan (~50 requests, 10s × 5t)
  --preset medium    Phase B: validation (~200 requests, 20s × 10t)
  --preset stress    Phase C: long-context stress (~400 requests, 20s × 20t, up to 1M tokens)

Output CSV columns:
  arrived_at, num_prefill_tokens, num_decode_tokens, session_id, block_hash_ids
"""

import argparse
import csv
import math
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Per-preset defaults
# ---------------------------------------------------------------------------
PRESETS = {
    "quick": {
        # Phase A: fast sensitivity scan. Mix of short and moderately long prefills.
        "num_sessions": 8,
        "min_turns": 3,
        "max_turns": 6,
        "first_prefill_min": 1024,
        "first_prefill_max": 131072,       # up to 128K
        "later_new_min": 1024,
        "later_new_max": 16384,
        "qps": 0.2,
        "duration_seconds": 600.0,
        "min_decode": 32,
        "max_decode": 2048,
        "prefill_decode_ratio": 15.0,
        "zipf_theta": 0.8,                 # heavier skew: most requests moderate, few large
    },
    "medium": {
        # Phase B: statistical validation. Broader range with more sessions/seeds.
        "num_sessions": 15,
        "min_turns": 6,
        "max_turns": 12,
        "first_prefill_min": 1024,
        "first_prefill_max": 524288,       # up to 512K
        "later_new_min": 2048,
        "later_new_max": 32768,
        "qps": 0.3,
        "duration_seconds": 1800.0,
        "min_decode": 64,
        "max_decode": 4096,
        "prefill_decode_ratio": 15.0,
        "zipf_theta": 0.7,
    },
    "stress": {
        # Phase C: long-context stress. Full 1K-1M range, extreme tail.
        "num_sessions": 20,
        "min_turns": 10,
        "max_turns": 25,
        "first_prefill_min": 1024,
        "first_prefill_max": 1048576,      # up to 1M tokens
        "later_new_min": 4096,
        "later_new_max": 65536,
        "qps": 0.15,
        "duration_seconds": 3600.0,
        "min_decode": 64,
        "max_decode": 8192,
        "prefill_decode_ratio": 20.0,
        "zipf_theta": 0.6,                 # shallower skew: more large requests
    },
}

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "examples" / "fixtures"
BLOCK_SIZE = 16  # tokens per KV cache block (DeepSeek V3 default)


def blocks_for_tokens(num_tokens: int) -> int:
    """Number of KV cache blocks needed for a given number of tokens."""
    return max(1, math.ceil(num_tokens / BLOCK_SIZE))


def sample_zipf(min_val: int, max_val: int, theta: float) -> int:
    """Sample from a discrete Zipf-like distribution in [min_val, max_val]."""
    n = max_val - min_val + 1
    ranks = [1.0 / ((k + 1) ** theta) for k in range(n)]
    total = sum(ranks)
    r = random.random() * total
    cum = 0.0
    for k in range(n):
        cum += ranks[k]
        if r <= cum:
            return min_val + k
    return max_val


def generate_trace(
    *,
    num_sessions: int,
    min_turns: int,
    max_turns: int,
    first_prefill_min: int,
    first_prefill_max: int,
    later_new_min: int,
    later_new_max: int,
    qps: float,
    duration_seconds: float,
    min_decode: int,
    max_decode: int,
    prefill_decode_ratio: float,
    zipf_theta: float,
    seed: int = 42,
) -> list[dict]:
    """Generate the full multi-agent workload trace."""
    random.seed(seed)

    # ── 1. Per-session turn counts ──
    session_turns: list[tuple[int, int]] = []
    for sid in range(1, num_sessions + 1):
        turns = random.randint(min_turns, max_turns)
        session_turns.append((sid, turns))

    total_requests = sum(t for _, t in session_turns)
    print(f"Generating {total_requests} requests across {num_sessions} sessions")

    # ── 2. Generate arrival events (Poisson process) ──
    events: list[dict] = []
    current_time = 0.0
    remaining_turns: dict[int, int] = {sid: t for sid, t in session_turns}

    while sum(remaining_turns.values()) > 0:
        interval = random.expovariate(qps * len(remaining_turns))
        current_time += interval
        if current_time > duration_seconds:
            break

        active = [s for s, t in remaining_turns.items() if t > 0]
        if not active:
            break
        sid = random.choice(active)
        turn_idx = session_turns[sid - 1][1] - remaining_turns[sid]
        remaining_turns[sid] -= 1

        events.append({
            "session_id": sid,
            "turn_idx": turn_idx,
            "arrived_at": round(current_time, 3),
        })

    # Sort by arrival time
    events.sort(key=lambda e: e["arrived_at"])

    # ── 3. Assign request lengths and block hashes ──
    rows: list[dict] = []
    session_hash_ids: dict[int, list[int]] = {}
    next_hash_id = 1_000_000
    max_cumulative_blocks = 0

    for evt in events:
        session_id = evt["session_id"]
        turn_idx = evt["turn_idx"]

        if turn_idx == 0:
            # First turn: initial agent prompt (system + first question)
            prefill = sample_zipf(first_prefill_min, first_prefill_max, theta=zipf_theta)
            n_blocks = blocks_for_tokens(prefill)
            hash_ids = list(range(next_hash_id, next_hash_id + n_blocks))
            next_hash_id += n_blocks
            session_hash_ids[session_id] = list(hash_ids)
        else:
            # Continuation: shared prefix + new message content
            existing_ids = session_hash_ids.get(session_id, [])
            existing_blocks = len(existing_ids)
            new_tokens = sample_zipf(later_new_min, later_new_max, theta=zipf_theta)
            new_blocks = blocks_for_tokens(new_tokens)

            # Reuse ALL existing block hashes (shared prefix) + append new blocks
            new_hash_ids = list(range(next_hash_id, next_hash_id + new_blocks))
            next_hash_id += new_blocks
            hash_ids = existing_ids + new_hash_ids
            prefill = existing_blocks * BLOCK_SIZE + new_tokens
            session_hash_ids[session_id] = list(hash_ids)

        cumulative_blocks = len(hash_ids)
        if cumulative_blocks > max_cumulative_blocks:
            max_cumulative_blocks = cumulative_blocks

        # Decode tokens (roughly prefill / ratio, with random variation)
        decode = max(
            min_decode,
            min(max_decode,
                int(prefill / prefill_decode_ratio * random.uniform(0.5, 2.0)))
        )

        rows.append({
            "arrived_at": evt["arrived_at"],
            "num_prefill_tokens": prefill,
            "num_decode_tokens": decode,
            "session_id": session_id,
            "block_hash_ids": "|".join(str(h) for h in hash_ids),
        })

    return rows, max_cumulative_blocks


def print_summary(rows: list[dict], max_cumulative_blocks: int) -> None:
    """Print trace statistics."""
    if not rows:
        print("ERROR: No requests generated!", file=sys.stderr)
        return

    prefill_lengths = [r["num_prefill_tokens"] for r in rows]
    decode_lengths = [r["num_decode_tokens"] for r in rows]
    n_blocks_all = [len(r["block_hash_ids"].split("|")) for r in rows]
    sessions = sorted(set(r["session_id"] for r in rows))
    arrivals = [r["arrived_at"] for r in rows]

    total_prefill_tokens = sum(prefill_lengths)
    total_blocks_written = sum(n_blocks_all)
    per_token_kv_kb = 35.136  # DeepSeek V3 MLA
    total_kv_gb = total_prefill_tokens * per_token_kv_kb / (1024 * 1024)

    print(f"\n{'='*60}")
    print(f"  Trace Statistics")
    print(f"{'='*60}")
    print(f"  Total requests:          {len(rows)}")
    print(f"  Sessions:                {len(sessions)}")
    print(f"  Duration:                {arrivals[-1] - arrivals[0]:.1f} s")
    print(f"  Avg QPS:                 {len(rows) / max(1, arrivals[-1] - arrivals[0]):.4f}")
    print(f"  Prefill tokens:          min={min(prefill_lengths)}, "
          f"max={max(prefill_lengths)}, "
          f"mean={sum(prefill_lengths)/len(prefill_lengths):.0f}")
    print(f"  Decode tokens:           min={min(decode_lengths)}, "
          f"max={max(decode_lengths)}, "
          f"mean={sum(decode_lengths)/len(decode_lengths):.0f}")
    print(f"  Blocks per request:      min={min(n_blocks_all)}, "
          f"max={max(n_blocks_all)}, "
          f"mean={sum(n_blocks_all)/len(n_blocks_all):.0f}")
    print(f"  Max cumulative blocks:   {max_cumulative_blocks}")
    print(f"  Total prefill tokens:    {total_prefill_tokens:,}")
    print(f"  Total KV data (MLA):     {total_kv_gb:.2f} GB")
    print(f"  Total blocks written:    {total_blocks_written:,}")

    # Per-session summary
    print(f"\n  --- Per-Session Stats ---")
    for sid in sessions[:5]:
        srows = [r for r in rows if r["session_id"] == sid]
        b = [len(r["block_hash_ids"].split("|")) for r in srows]
        p_pre = [r["num_prefill_tokens"] for r in srows]
        print(f"    S{sid:2d}: {len(srows):2d} turns, "
              f"prefill {min(p_pre)}→{max(p_pre)}, "
              f"blocks {min(b)}→{max(b)}")
    if len(sessions) > 5:
        print(f"    ... ({len(sessions) - 5} more sessions)")

    # GC triggering estimate
    print(f"\n  --- GC Triggering Estimate ---")
    for hbm_blocks in [256, 512, 1024, 2048, 4096]:
        hbm_tokens = hbm_blocks * BLOCK_SIZE
        overflow_requests = sum(1 for p in prefill_lengths if p > hbm_tokens)
        print(f"    HBM {hbm_blocks} blocks ({hbm_blocks * 560 / 1024:.0f} MB): "
              f"{overflow_requests}/{len(rows)} requests overflow HBM")

    for ssd_gb in [2, 5, 10, 50, 100]:
        gc_threshold_min = ssd_gb * 0.01  # min op_factor
        gc_threshold_max = ssd_gb * 1.0   # max op_factor
        fills_min = total_kv_gb / gc_threshold_min if gc_threshold_min > 0 else float("inf")
        fills_max = total_kv_gb / gc_threshold_max if gc_threshold_max > 0 else float("inf")
        print(f"    SSD {ssd_gb} GB: GC fires "
              f"{fills_min:.0f}–{fills_max:.0f}× (op_factor 0.01–1.0)")

    # Prefix sharing verification
    print(f"\n  --- Prefix Sharing (first 2 sessions) ---")
    for sid in sessions[:2]:
        srows = [r for r in rows if r["session_id"] == sid]
        print(f"    Session {sid}:")
        for i, r in enumerate(srows[:4]):
            hashes = r["block_hash_ids"].split("|")
            shared = len(hashes) - (blocks_for_tokens(r["num_prefill_tokens"])
                                    if i == 0 else blocks_for_tokens(
                r["num_prefill_tokens"] - len(
                    srows[i - 1]["block_hash_ids"].split("|")
                ) * BLOCK_SIZE if i > 0 else 0
            ))
            print(f"      turn {i}: prefill={r['num_prefill_tokens']}, "
                  f"total_blocks={len(hashes)}, "
                  f"hashes={hashes[:3]}...{hashes[-2:]}")


def main():
    ap = argparse.ArgumentParser(
        description="Generate multi-agent workload trace for DeepSeek V3 + GC experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Presets:
  quick   - Phase A: parameter scan (~50 requests, 10s × 5t)
  medium  - Phase B: validation (~200 requests, 20s × 10t)
  stress  - Phase C: long-context stress (~400 requests, 20s × 20t)

Examples:
  python scripts/generate_deepseek_v3_agent_trace.py --preset quick
  python scripts/generate_deepseek_v3_agent_trace.py --preset medium --seed 123
  python scripts/generate_deepseek_v3_agent_trace.py --preset stress \\
      --first-prefill-max 131072 --max-turns 30
        """,
    )
    ap.add_argument("--preset", choices=["quick", "medium", "stress"],
                    default="medium", help="Built-in preset (default: medium)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    ap.add_argument("--output", type=str, default=None,
                    help="Output file path (default: examples/fixtures/<preset>_agent_trace.csv)")

    # Override individual parameters
    ap.add_argument("--num-sessions", type=int, default=None)
    ap.add_argument("--min-turns", type=int, default=None)
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--first-prefill-min", type=int, default=None)
    ap.add_argument("--first-prefill-max", type=int, default=None)
    ap.add_argument("--later-new-min", type=int, default=None)
    ap.add_argument("--later-new-max", type=int, default=None)
    ap.add_argument("--qps", type=float, default=None)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--min-decode", type=int, default=None)
    ap.add_argument("--max-decode", type=int, default=None)

    args = ap.parse_args()

    # Resolve parameters: preset defaults + CLI overrides
    preset = PRESETS[args.preset]
    params = {
        "num_sessions": args.num_sessions or preset["num_sessions"],
        "min_turns": args.min_turns or preset["min_turns"],
        "max_turns": args.max_turns or preset["max_turns"],
        "first_prefill_min": args.first_prefill_min or preset["first_prefill_min"],
        "first_prefill_max": args.first_prefill_max or preset["first_prefill_max"],
        "later_new_min": args.later_new_min or preset["later_new_min"],
        "later_new_max": args.later_new_max or preset["later_new_max"],
        "qps": args.qps or preset["qps"],
        "duration_seconds": args.duration or preset["duration_seconds"],
        "min_decode": args.min_decode or preset["min_decode"],
        "max_decode": args.max_decode or preset["max_decode"],
        "prefill_decode_ratio": preset["prefill_decode_ratio"],
        "zipf_theta": preset["zipf_theta"],
        "seed": args.seed,
    }

    rows, max_cumulative_blocks = generate_trace(**params)

    if not rows:
        print("ERROR: No requests generated!", file=sys.stderr)
        sys.exit(1)

    # Output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = OUTPUT_DIR / f"{args.preset}_agent_trace.csv"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["arrived_at", "num_prefill_tokens", "num_decode_tokens",
                        "session_id", "block_hash_ids"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWritten {len(rows)} requests to {output_path}")
    print_summary(rows, max_cumulative_blocks)


if __name__ == "__main__":
    main()
