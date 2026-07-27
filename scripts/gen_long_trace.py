#!/usr/bin/env python3
"""企业级推理服务 trace — 50 请求, 适度大小, 避免 HBM 死锁。"""
import argparse, random
from pathlib import Path

def generate(output="scripts/long_trace.csv", seed=42):
    rng = random.Random(seed)
    rows, rid = [], 0
    SP = 5; ST = 128  # 5 system prompts, 128 tokens each

    waves = [
        (0.0,  6, (128,256),  (64,128),  0.5),
        (0.0,  6, (128,256),  (32,64),   0.3),
        (0.1,  8, (64,192),   (128,256), 0.6),
        (0.1,  6, (256,384),  (16,64),   0.2),
        (0.2,  8, (128,256),  (64,128),  0.5),
        (0.2,  6, (128,384),  (32,64),   0.3),
        (0.3,  5, (128,256),  (64,128),  0.7),
        (0.3,  5, (64,192),   (128,256), 0.5),
    ]

    for arr, count, pf_range, dc_range, shared_pct in waves:
        for i in range(count):
            prefill = rng.randint(*pf_range)
            decode = rng.randint(*dc_range)
            blocks = prefill // 16
            use_shared = rng.random() < shared_pct
            if use_shared:
                sys_id = rng.randint(0, SP - 1)
                sys_blocks = ST // 16
                prefix = [sys_id * 100000 + b for b in range(sys_blocks)]
                unique_start = sys_blocks
                hashes = prefix + [rid * 10000 + b for b in range(unique_start, blocks)]
            else:
                hashes = [rid * 10000 + b for b in range(blocks)]
            rows.append(f"{arr:.6f},{prefill},{decode},{rid+1},{'|'.join(str(h) for h in hashes)}")
            rid += 1

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("arrived_at,num_prefill_tokens,num_decode_tokens,session_id,block_hash_ids\n")
        for r in rows: f.write(r + "\n")

    pf = [int(r.split(",")[1]) for r in rows]
    dc = [int(r.split(",")[2]) for r in rows]
    print(f"{rid} requests → {out}")
    print(f"  Prefill: {min(pf)}-{max(pf)} mean={sum(pf)/len(pf):.0f}")
    print(f"  Decode: {min(dc)}-{max(dc)} total={sum(pf)+sum(dc)}")
    print(f"  8 waves | {SP} sys prompts × {ST}tok")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o","--output",default="scripts/long_trace.csv")
    ap.add_argument("-s","--seed",type=int,default=42)
    args = ap.parse_args()
    generate(args.output, args.seed)
