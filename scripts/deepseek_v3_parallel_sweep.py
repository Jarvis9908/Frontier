#!/usr/bin/env python3
"""Sweep vLLM-compatible TP x DP layouts for DeepSeek-V3 on 64 NPUs."""

from __future__ import annotations

import argparse
import csv
import sys
from math import ceil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontier.config.config import ReplicaConfig
from frontier.types import ClusterType
from frontier.utils.param_counter import ParamCounter


def all_to_all_ms(
    *,
    tokens: int,
    topk: int,
    hidden_dim: int,
    ep: int,
    bandwidth_gbyte_s: float,
    latency_us: float,
) -> float:
    if ep <= 1:
        return 0.0
    payload = tokens * topk * hidden_dim * 2
    effective_bytes = payload * (ep - 1) / ep
    return latency_us / 1000.0 + effective_bytes / (
        bandwidth_gbyte_s * 1e9
    ) * 1000.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world-size", type=int, default=64)
    parser.add_argument("--cluster-prefill-tokens", type=int, default=32768)
    parser.add_argument("--cluster-decode-tokens", type=int, default=1024)
    parser.add_argument("--link-gbyte-s", type=float, default=56.0)
    parser.add_argument("--cross-node-latency-us", type=float, default=5.0)
    args = parser.parse_args()

    rows = []
    for tp in (1, 2, 4, 8):
        if args.world_size % tp:
            continue
        pp = 1
        dp = args.world_size // (pp * tp)
        # vLLM derives EP; it is not an independent user dimension.
        ep = tp * dp
        replica = ReplicaConfig(
            model_name="deepseek-v3",
            device="theoretical_288g",
            network_device="theoretical_8gpu",
            num_pipeline_stages=pp,
            attn_tensor_parallel_size=tp,
            attn_data_parallel_size=dp,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=ep,
            total_expert_num=256,
            router_topk=8,
        )
        params = ParamCounter(
            replica_config=replica,
            cluster_type=ClusterType.MONOLITHIC,
        ).get_num_parameters_per_device()
        bf16_weight_bytes = 2 * params
        kv_bytes_per_token_per_npu = (
            2
            * ceil(
                replica.model_config.get_runtime_num_kv_heads()
                / replica.attn_tensor_parallel_size
            )
            * replica.model_config.get_runtime_head_size()
            * replica.model_config.num_layers
        )
        usable_hbm_bytes = int(
            replica.device_config.total_memory_gb * 0.90 * 1024**3
        )
        max_hbm_kv_tokens = max(
            0,
            (usable_hbm_bytes - bf16_weight_bytes)
            // kv_bytes_per_token_per_npu,
        )
        prefill_tokens_per_dp_rank = ceil(args.cluster_prefill_tokens / dp)
        decode_tokens_per_dp_rank = ceil(args.cluster_decode_tokens / dp)
        prefill_tokens_per_ep_group = args.cluster_prefill_tokens
        decode_tokens_per_ep_group = args.cluster_decode_tokens
        rows.append(
            {
                "pp": pp,
                "vllm_tp": tp,
                "vllm_dp": dp,
                "derived_ep": ep,
                "frontier_attn_tp": tp,
                "frontier_attn_dp": dp,
                "frontier_moe_tp": 1,
                "frontier_moe_ep": ep,
                "local_experts_per_npu": replica.local_expert_num,
                "params_per_npu": params,
                "fp8_weight_lower_bound_gib": params / (1024**3),
                "bf16_weight_upper_bound_gib": bf16_weight_bytes / (1024**3),
                "kv_bytes_per_token_per_npu": kv_bytes_per_token_per_npu,
                "max_hbm_kv_tokens_at_90pct_bf16_weights": max_hbm_kv_tokens,
                "one_million_token_hbm_fit_before_runtime_overhead": (
                    max_hbm_kv_tokens >= 1_000_000
                ),
                "prefill_tokens_per_dp_rank_at_fixed_cluster_load": (
                    prefill_tokens_per_dp_rank
                ),
                "prefill_tokens_per_ep_group": prefill_tokens_per_ep_group,
                "prefill_ep_alltoall_ms": all_to_all_ms(
                    tokens=prefill_tokens_per_ep_group,
                    topk=replica.router_topk,
                    hidden_dim=replica.model_config.embedding_dim,
                    ep=ep,
                    bandwidth_gbyte_s=args.link_gbyte_s,
                    latency_us=args.cross_node_latency_us,
                ),
                "decode_tokens_per_dp_rank_at_fixed_cluster_load": (
                    decode_tokens_per_dp_rank
                ),
                "decode_tokens_per_ep_group": decode_tokens_per_ep_group,
                "decode_ep_alltoall_ms": all_to_all_ms(
                    tokens=decode_tokens_per_ep_group,
                    topk=replica.router_topk,
                    hidden_dim=replica.model_config.embedding_dim,
                    ep=ep,
                    bandwidth_gbyte_s=args.link_gbyte_s,
                    latency_us=args.cross_node_latency_us,
                ),
                "vllm_cli": (
                    f"--pipeline-parallel-size {pp} "
                    f"--tensor-parallel-size {tp} "
                    f"--data-parallel-size {dp} "
                    "--enable-expert-parallel"
                ),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(f"Wrote {len(rows)} configurations to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
