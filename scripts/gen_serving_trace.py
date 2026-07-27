#!/usr/bin/env python3
"""生成更接近真实推理服务的合成 trace。

场景: 在线服务, 50 个请求在 30s 内按 Poisson 到达
- 混合 prefill 长度: 256/512/1024/2048 tokens (30%/30%/25%/15%)
- Decode: 64~256 tokens
- 5 个共享 prefix (模拟 system prompt)
- 请求以 30% 概率使用共享 prefix → prefix cache hit + below-hit

输出: CSV trace 文件, 可直接被 trace_replay generator 消费
"""

import argparse
import math
import random
import sys
from pathlib import Path


def generate(
    num_requests: int = 50,
    duration_s: float = 30.0,
    seed: int = 42,
    shared_prefix_tokens: int = 128,
    shared_prefix_count: int = 5,  # number of distinct shared prefixes
    block_size: int = 16,
    output: str = "serving_trace.csv",
) -> None:
    rng = random.Random(seed)

    # Prefill token distribution: short/medium/long/very-long
    prefill_bins = [
        (256, 0.30),
        (512, 0.30),
        (1024, 0.25),
        (2048, 0.15),
    ]
    # Decode token distribution
    decode_bins = [
        (64, 0.30),
        (128, 0.35),
        (192, 0.20),
        (256, 0.15),
    ]

    # Poisson arrival: generate inter-arrival times
    avg_interval = duration_s / num_requests
    arrivals = [0.0]
    for _ in range(num_requests - 1):
        gap = rng.expovariate(1.0 / avg_interval)
        arrivals.append(arrivals[-1] + gap)
    # Scale to fit within duration_s
    scale = duration_s / arrivals[-1] if arrivals[-1] > 0 else 1.0
    arrivals = [a * scale for a in arrivals]

    # Sort by arrival time
    arrivals.sort()

    rows = []
    prefix_pool = [i * 1000 for i in range(1, shared_prefix_count + 1)]  # 1000,2000,...,5000

    for i in range(num_requests):
        t = round(arrivals[i], 6)

        # Select prefill/decode lengths
        prefill_choice = rng.random()
        prefill_tokens = prefill_bins[-1][0]
        cum = 0
        for val, prob in prefill_bins:
            cum += prob
            if prefill_choice <= cum:
                prefill_tokens = val
                break

        decode_choice = rng.random()
        decode_tokens = decode_bins[-1][0]
        cum = 0
        for val, prob in decode_bins:
            cum += prob
            if decode_choice <= cum:
                decode_tokens = val
                break

        # Generate block hashes
        num_blocks = max(1, prefill_tokens // block_size)
        hashes = []

        # 30% probability of using a shared prefix
        use_shared = rng.random() < 0.30
        if use_shared and shared_prefix_tokens >= block_size:
            shared_id = rng.choice(prefix_pool)
            shared_blocks = shared_prefix_tokens // block_size
            for b in range(shared_blocks):
                hashes.append(shared_id * 100 + b)
            # Remaining blocks are unique to this request
            remaining = num_blocks - shared_blocks
            for b in range(remaining):
                hashes.append(i * 10000 + b + shared_blocks)
        else:
            for b in range(num_blocks):
                hashes.append(i * 10000 + b)

        hash_str = "|".join(str(h) for h in hashes)
        session_id = i + 1
        rows.append(f"{t},{prefill_tokens},{decode_tokens},{session_id},{hash_str}")

    header = "arrived_at,num_prefill_tokens,num_decode_tokens,session_id,block_hash_ids"
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(header + "\n")
        for row in rows:
            f.write(row + "\n")

    # Statistics
    prefill_lens = [int(r.split(",")[1]) for r in rows]
    decode_lens = [int(r.split(",")[2]) for r in rows]
    print(f"Generated {num_requests} requests → {out_path}")
    print(f"  Duration: {arrivals[-1]:.1f}s")
    print(f"  Prefill tokens: min={min(prefill_lens)} max={max(prefill_lens)} mean={sum(prefill_lens)/len(prefill_lens):.0f}")
    print(f"  Decode tokens:  min={min(decode_lens)} max={max(decode_lens)} mean={sum(decode_lens)/len(decode_lens):.0f}")
    print(f"  Shared prefixes: {shared_prefix_count} × {shared_prefix_tokens}tok (30% requests)")
    print(f"  Total tokens: {sum(prefill_lens) + sum(decode_lens)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate synthetic serving trace")
    ap.add_argument("-n", "--num-requests", type=int, default=50)
    ap.add_argument("-d", "--duration", type=float, default=30.0)
    ap.add_argument("-s", "--seed", type=int, default=42)
    ap.add_argument("-o", "--output", type=str, default="scripts/serving_trace.csv")
    args = ap.parse_args()
    generate(
        num_requests=args.num_requests,
        duration_s=args.duration,
        seed=args.seed,
        output=args.output,
    )
