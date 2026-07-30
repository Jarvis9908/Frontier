#!/usr/bin/env python3
"""Generate a realistic multi-tier KV cache workload trace.

Simulates multi-agent / long-conversation scenarios where:
- Multiple sessions (agents) each have several turns (requests)
- Within a session, requests share the conversation prefix (shared block hashes)
- As the conversation grows, new blocks accumulate
- Request lengths follow a Zipf-like distribution (heavy-tailed)
- Arrival times follow a Poisson process

Output: CSV with columns:
    arrived_at, num_prefill_tokens, num_decode_tokens, session_id, block_hash_ids
"""

import csv
import math
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Configurable parameters
# ---------------------------------------------------------------------------
NUM_SESSIONS = 6                # Number of independent agent conversations
MIN_TURNS_PER_SESSION = 2       # Minimum turns per session
MAX_TURNS_PER_SESSION = 5       # Maximum turns per session
# First-turn prefill: initial agent prompt (moderate length)
FIRST_MIN_PREFILL = 512
FIRST_MAX_PREFILL = 4096
# Later-turn NEW prefill: additional context/messages appended
LATER_MIN_NEW_PREFILL = 128
LATER_MAX_NEW_PREFILL = 2048
BLOCK_SIZE = 16                 # KV cache block size in tokens
QPS = 0.15                      # Average queries per second (sporadic agent traffic)
DURATION_SECONDS = 1200.0       # 20 minutes of simulation time
RANDOM_SEED = 42
MIN_DECODE_TOKENS = 64
MAX_DECODE_TOKENS = 4096
PREFILL_DECODE_RATIO = 20.0     # Average prefill:decode ratio (fewer decode tokens → faster sim)


OUTPUT_DIR = Path(__file__).resolve().parent.parent / "examples" / "fixtures"
OUTPUT_FILE = "enterprise_agent_workload_trace.csv"


def sample_zipf(min_val: int, max_val: int, theta: float) -> int:
    """Sample from a discrete Zipf-like distribution bounded by [min_val, max_val]."""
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


def blocks_for_tokens(num_tokens: int) -> int:
    """Number of KV cache blocks needed."""
    return max(1, math.ceil(num_tokens / BLOCK_SIZE))


def generate_trace() -> list[dict]:
    """Generate the full workload trace."""
    random.seed(RANDOM_SEED)
    rows = []

    # Store actual hash IDs per session for prefix reuse
    session_hash_ids: dict[int, list[int]] = {}  # session_id -> list of ALL hash IDs so far
    next_hash_id = 1_000_000

    # 1. Generate per-session turn counts
    session_turns = []
    for sid in range(1, NUM_SESSIONS + 1):
        turns = random.randint(MIN_TURNS_PER_SESSION, MAX_TURNS_PER_SESSION)
        session_turns.append((sid, turns))

    total_requests = sum(t for _, t in session_turns)
    print(f"Generating {total_requests} requests across {NUM_SESSIONS} sessions")

    # 2. Generate all events with Poisson arrival times, interleaved across sessions
    events = []
    current_time = 0.0
    remaining_turns = dict(session_turns)  # session_id -> turns left

    while sum(remaining_turns.values()) > 0:
        interval = random.expovariate(QPS * len(remaining_turns))
        current_time += interval
        if current_time > DURATION_SECONDS:
            break

        # Pick a random active session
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

    # 3. Assign request lengths and block hashes
    for event in events:
        session_id = event["session_id"]
        turn_idx = event["turn_idx"]

        if turn_idx == 0:
            # First turn: initial agent prompt
            prefill = sample_zipf(FIRST_MIN_PREFILL, FIRST_MAX_PREFILL, theta=0.7)
            n_blocks = blocks_for_tokens(prefill)
            hash_ids = list(range(next_hash_id, next_hash_id + n_blocks))
            next_hash_id += n_blocks
            session_hash_ids[session_id] = list(hash_ids)
        else:
            # Continuation: shared history + new message
            existing_ids = session_hash_ids.get(session_id, [])
            existing_blocks = len(existing_ids)
            new_tokens = sample_zipf(LATER_MIN_NEW_PREFILL, LATER_MAX_NEW_PREFILL, theta=0.6)
            new_blocks = blocks_for_tokens(new_tokens)

            # Reuse ALL existing block hashes (this is the shared prefix!)
            # Plus append new blocks for the new message content
            new_hash_ids = list(range(next_hash_id, next_hash_id + new_blocks))
            next_hash_id += new_blocks
            hash_ids = existing_ids + new_hash_ids
            prefill = existing_blocks * BLOCK_SIZE + new_tokens
            session_hash_ids[session_id] = list(hash_ids)

        # Decode tokens
        decode = max(
            MIN_DECODE_TOKENS,
            min(MAX_DECODE_TOKENS,
                int(prefill / PREFILL_DECODE_RATIO * random.uniform(0.5, 2.0)))
        )

        rows.append({
            "arrived_at": event["arrived_at"],
            "num_prefill_tokens": prefill,
            "num_decode_tokens": decode,
            "session_id": session_id,
            "block_hash_ids": "|".join(str(h) for h in hash_ids),
        })

    return rows


def main():
    rows = generate_trace()
    if not rows:
        print("ERROR: No requests generated!", file=sys.stderr)
        sys.exit(1)

    output_path = OUTPUT_DIR / OUTPUT_FILE
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["arrived_at", "num_prefill_tokens", "num_decode_tokens",
                        "session_id", "block_hash_ids"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Written {len(rows)} requests to {output_path}")

    # Summary
    prefill_lengths = [r["num_prefill_tokens"] for r in rows]
    decode_lengths = [r["num_decode_tokens"] for r in rows]
    sessions = sorted(set(r["session_id"] for r in rows))
    n_blocks_all = [len(r["block_hash_ids"].split("|")) for r in rows]

    print(f"\n--- Trace Statistics ---")
    print(f"Total requests:          {len(rows)}")
    print(f"Sessions:                {len(sessions)}")
    print(f"Duration:                {rows[-1]['arrived_at'] - rows[0]['arrived_at']:.1f} s")
    print(f"Avg QPS:                 {len(rows) / max(1, rows[-1]['arrived_at'] - rows[0]['arrived_at']):.3f}")
    print(f"Prefill tokens:          min={min(prefill_lengths)}, max={max(prefill_lengths)}, "
          f"mean={sum(prefill_lengths)/len(prefill_lengths):.0f}, "
          f"median={sorted(prefill_lengths)[len(prefill_lengths)//2]}")
    print(f"Decode tokens:           min={min(decode_lengths)}, max={max(decode_lengths)}, "
          f"mean={sum(decode_lengths)/len(decode_lengths):.0f}")
    print(f"Blocks per request:      min={min(n_blocks_all)}, max={max(n_blocks_all)}, "
          f"mean={sum(n_blocks_all)/len(n_blocks_all):.0f}")

    print(f"\n--- Per-Session Stats ---")
    for sid in sessions:
        srows = [r for r in rows if r["session_id"] == sid]
        p_pre = [r["num_prefill_tokens"] for r in srows]
        p_blk = [len(r["block_hash_ids"].split("|")) for r in srows]
        shared = p_blk[0] if p_blk else 0
        print(f"  S{sid:2d}: {len(srows):2d} turns, "
              f"prefill {min(p_pre)}→{max(p_pre)}, "
              f"blocks {min(p_blk)}→{max(p_blk)}, "
              f"shared_prefix={shared} blocks")

    # Verify prefix sharing
    print(f"\n--- Prefix Sharing Verification ---")
    for sid in sessions[:3]:
        srows = [r for r in rows if r["session_id"] == sid]
        print(f"  Session {sid}:")
        for r in srows:
            hashes = r["block_hash_ids"].split("|")
            print(f"    turn: prefill={r['num_prefill_tokens']}, blocks={len(hashes)}, "
                  f"first_hashes={hashes[:3]}...")


if __name__ == "__main__":
    main()
