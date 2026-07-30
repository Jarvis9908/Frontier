#!/usr/bin/env python3
"""Generate a multi-tier KV cache stress trace.

Design:
- 8 sessions × 4-6 turns = ~35 requests
- Shared prefixes within each session
- HBM sized so concurrent sessions overflow → eviction to SSD → reload
- For 1B model with 64 HBM blocks: each ~1024-token request = 64 blocks
  → 1 request fills HBM; 2+ concurrent → eviction

Output: CSV with columns:
    arrived_at, num_prefill_tokens, num_decode_tokens, session_id, block_hash_ids
"""

import csv
import math
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
NUM_SESSIONS = 8
TURNS_PER_SESSION = 5       # Fixed for simplicity
PREFILL_TOKENS = 1024        # Each request = 1024 prefill tokens
NEW_TOKENS_PER_TURN = 512    # New tokens added each turn (shared prefix grows)
DECODE_TOKENS = 128
BLOCK_SIZE = 16
RANDOM_SEED = 42
HASH_ID_BASE = 1_000_000

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "examples" / "fixtures"
OUTPUT_FILE = "enterprise_multitier_stress_trace.csv"


def blocks_for_tokens(n: int) -> int:
    return max(1, math.ceil(n / BLOCK_SIZE))


def generate():
    random.seed(RANDOM_SEED)
    rows = []
    next_hash_id = HASH_ID_BASE

    # Generate events: each session's N turns arrive close together
    # Session batches are spaced apart
    current_time = 0.0
    events = []

    for sid in range(1, NUM_SESSIONS + 1):
        # Session start time
        session_start = current_time
        for turn in range(TURNS_PER_SESSION):
            # Turns within a session arrive rapidly (0.1s apart)
            t = session_start + turn * 0.1
            events.append({
                "session_id": sid,
                "turn_idx": turn,
                "arrived_at": round(t, 3),
            })
        # Next session starts after some gap
        current_time += random.uniform(5.0, 15.0)

    # Sort by arrival time
    events.sort(key=lambda e: e["arrived_at"])

    # Assign block hashes with prefix sharing
    session_hashes: dict[int, list[int]] = {}

    for evt in events:
        sid = evt["session_id"]
        turn = evt["turn_idx"]

        if turn == 0:
            # First turn: all new blocks
            prefill = PREFILL_TOKENS
            n_blk = blocks_for_tokens(prefill)
            hashes = list(range(next_hash_id, next_hash_id + n_blk))
            next_hash_id += n_blk
            session_hashes[sid] = list(hashes)
        else:
            # Later turn: shared prefix + new tokens
            existing = session_hashes[sid]
            additional_tokens = NEW_TOKENS_PER_TURN
            n_new = blocks_for_tokens(additional_tokens)
            new_hashes = list(range(next_hash_id, next_hash_id + n_new))
            next_hash_id += n_new
            hashes = existing + new_hashes
            prefill = len(existing) * BLOCK_SIZE + additional_tokens
            session_hashes[sid] = list(hashes)

        decode = DECODE_TOKENS + random.randint(-32, 32)
        decode = max(16, decode)

        rows.append({
            "arrived_at": evt["arrived_at"],
            "num_prefill_tokens": prefill,
            "num_decode_tokens": decode,
            "session_id": sid,
            "block_hash_ids": "|".join(str(h) for h in hashes),
        })

    return rows


def main():
    rows = generate()

    output_path = OUTPUT_DIR / OUTPUT_FILE
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "arrived_at", "num_prefill_tokens", "num_decode_tokens",
            "session_id", "block_hash_ids",
        ])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Written {len(rows)} requests to {output_path}")

    # Stats
    pf = [r["num_prefill_tokens"] for r in rows]
    dc = [r["num_decode_tokens"] for r in rows]
    blk = [len(r["block_hash_ids"].split("|")) for r in rows]
    sids = sorted(set(r["session_id"] for r in rows))

    print(f"\n--- Trace Stats ---")
    print(f"Requests: {len(rows)} | Sessions: {len(sids)}")
    print(f"Duration: {rows[-1]['arrived_at'] - rows[0]['arrived_at']:.1f}s")
    print(f"Prefill: {min(pf)}-{max(pf)} | Decode: {min(dc)}-{max(dc)}")
    print(f"Blocks/req: {min(blk)}-{max(blk)} (total unique: ~{len(set(h for r in rows for h in r['block_hash_ids'].split('|')))}))")

    print(f"\n--- Per Session ---")
    for sid in sids:
        sr = [r for r in rows if r["session_id"] == sid]
        b = [len(r["block_hash_ids"].split("|")) for r in sr]
        print(f"  S{sid}: {len(sr)} turns, blocks {b[0]}→{b[-1]}, "
              f"arrival {sr[0]['arrived_at']:.1f}s→{sr[-1]['arrived_at']:.1f}s")

    # Verify prefix sharing
    print(f"\n--- Prefix Verification (S1) ---")
    sr = [r for r in rows if r["session_id"] == 1]
    for r in sr:
        h = r["block_hash_ids"].split("|")
        print(f"  turn: prefill={r['num_prefill_tokens']}, blocks={len(h)}, "
              f"first3={h[:3]}, last3={h[-3:]}")


if __name__ == "__main__":
    main()
