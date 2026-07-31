"""Roofline-style analytical operator model for the theoretical NPU target.

This is an explicitly uncalibrated model.  It converts model dimensions and
hardware peak specifications into auditable lower-bound/sensitivity estimates
using configurable compute and HBM efficiency factors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class AnalyticalNPUParameters:
    fp8_matmul_tflops: float = 1890.0
    fp16_vector_tflops: float = 59.0
    hbm_bandwidth_gbyte_s: float = 8000.0
    matmul_efficiency: float = 0.45
    vector_efficiency: float = 0.35
    hbm_efficiency: float = 0.65
    kernel_launch_us: float = 5.0
    weight_bytes: float = 1.0
    activation_bytes: float = 2.0

    def __post_init__(self) -> None:
        for name in (
            "fp8_matmul_tflops",
            "fp16_vector_tflops",
            "hbm_bandwidth_gbyte_s",
            "kernel_launch_us",
            "weight_bytes",
            "activation_bytes",
        ):
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be > 0")
        for name in ("matmul_efficiency", "vector_efficiency", "hbm_efficiency"):
            value = float(getattr(self, name))
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")


@dataclass(frozen=True)
class DeepSeekV3Dimensions:
    hidden_size: int = 7168
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    num_heads: int = 128
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    routed_experts: int = 256
    experts_per_token: int = 8
    moe_intermediate_size: int = 2048
    dense_intermediate_size: int = 18432
    shared_experts: int = 1

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim


class DeepSeekV3AnalyticalNPUModel:
    def __init__(
        self,
        parameters: AnalyticalNPUParameters,
        dimensions: DeepSeekV3Dimensions | None = None,
        *,
        attention_tp: int = 8,
        expert_parallel: int = 64,
    ) -> None:
        if attention_tp <= 0 or expert_parallel <= 0:
            raise ValueError("parallel sizes must be > 0")
        self.p = parameters
        self.d = dimensions or DeepSeekV3Dimensions()
        self.attention_tp = attention_tp
        self.expert_parallel = expert_parallel

    def _roofline_matmul_ms(
        self, *, flops: float, weight_elements: float, activation_elements: float
    ) -> float:
        compute_ms = flops / (
            self.p.fp8_matmul_tflops * self.p.matmul_efficiency * 1e12
        ) * 1e3
        bytes_moved = (
            weight_elements * self.p.weight_bytes
            + activation_elements * self.p.activation_bytes
        )
        memory_ms = bytes_moved / (
            self.p.hbm_bandwidth_gbyte_s * self.p.hbm_efficiency * 1e9
        ) * 1e3
        return max(compute_ms, memory_ms) + self.p.kernel_launch_us / 1e3

    def _vector_ms(self, elements: float, *, passes: float = 1.0) -> float:
        flops = max(1.0, elements * passes)
        compute_ms = flops / (
            self.p.fp16_vector_tflops * self.p.vector_efficiency * 1e12
        ) * 1e3
        memory_ms = (
            elements * passes * self.p.activation_bytes
            / (self.p.hbm_bandwidth_gbyte_s * self.p.hbm_efficiency * 1e9)
            * 1e3
        )
        return max(compute_ms, memory_ms) + self.p.kernel_launch_us / 1e3

    def linear_ms(
        self, tokens: int, input_dim: int, output_dim: int, *, shards: int = 1
    ) -> float:
        local_output = output_dim / shards
        return self._roofline_matmul_ms(
            flops=2.0 * tokens * input_dim * local_output,
            weight_elements=input_dim * local_output,
            activation_elements=tokens * (input_dim + local_output),
        )

    def attention_operator_times_ms(
        self,
        *,
        token_counts: Iterable[int],
        processed_tokens: Iterable[int],
    ) -> dict[str, float]:
        pairs = [
            (max(0, int(q)), max(0, int(kv)))
            for q, kv in zip(token_counts, processed_tokens)
        ]
        tokens = sum(q for q, _ in pairs)
        if tokens <= 0:
            return {}
        d = self.d
        tp = self.attention_tp
        q_width = d.num_heads * d.q_head_dim
        kv_width = d.num_heads * (
            d.qk_nope_head_dim + d.v_head_dim
        )
        pre_proj = self.linear_ms(tokens, d.hidden_size, d.q_lora_rank)
        pre_proj += self.linear_ms(tokens, d.q_lora_rank, q_width, shards=tp)
        pre_proj += self.linear_ms(
            tokens,
            d.hidden_size,
            d.kv_lora_rank + d.qk_rope_head_dim,
        )
        pre_proj += self.linear_ms(
            tokens, d.kv_lora_rank, kv_width, shards=tp
        )
        attention_flops = 0.0
        attention_elements = 0.0
        for query_tokens, prior_tokens in pairs:
            kv_tokens = prior_tokens + query_tokens
            attention_flops += (
                4.0
                * query_tokens
                * kv_tokens
                * (d.num_heads / tp)
                * max(d.q_head_dim, d.v_head_dim)
            )
            attention_elements += (
                query_tokens + 2.0 * kv_tokens
            ) * (d.num_heads / tp) * max(d.q_head_dim, d.v_head_dim)
        core = self._roofline_matmul_ms(
            flops=attention_flops,
            weight_elements=0.0,
            activation_elements=attention_elements,
        )
        post_proj = self.linear_ms(
            tokens, d.num_heads * d.v_head_dim, d.hidden_size, shards=tp
        )
        return {
            "input_layernorm": self._vector_ms(tokens * d.hidden_size, passes=3),
            "attn_mla_prefill_kv_up_proj": pre_proj
            + self._vector_ms(
                tokens * d.num_heads * d.qk_rope_head_dim / tp,
                passes=4,
            ),
            "attn_mla_decode_q_latent_proj": pre_proj,
            "attn_mla_kv_cache_save": self._vector_ms(
                tokens
                * (d.kv_lora_rank + d.qk_rope_head_dim)
                / tp,
                passes=2,
            ),
            "attn_mla_prefill": core,
            "attn_mla_decode": core,
            "attn_mla_v_up_proj": post_proj,
            "add_attn_residual": self._vector_ms(
                tokens * d.hidden_size, passes=2
            ),
        }

    def moe_operator_times_ms(
        self, *, tokens: int, is_moe_layer: bool
    ) -> dict[str, float]:
        tokens = max(0, int(tokens))
        if tokens <= 0:
            return {}
        d = self.d
        if not is_moe_layer:
            return {
                "post_attention_layernorm": self._vector_ms(
                    tokens * d.hidden_size, passes=3
                ),
                "mlp_up_proj": 2.0
                * self.linear_ms(
                    tokens,
                    d.hidden_size,
                    d.dense_intermediate_size,
                    shards=self.attention_tp,
                ),
                "mlp_act": self._vector_ms(
                    tokens * d.dense_intermediate_size / self.attention_tp,
                    passes=4,
                ),
                "mlp_down_proj": self.linear_ms(
                    tokens,
                    d.dense_intermediate_size,
                    d.hidden_size,
                    shards=self.attention_tp,
                ),
                "add_ffn_residual": self._vector_ms(
                    tokens * d.hidden_size, passes=2
                ),
            }
        local_routed_tokens = (
            tokens * d.experts_per_token / self.expert_parallel
        )
        # SwiGLU has gate/up projections plus one down projection.
        expert_ms = 2.0 * self.linear_ms(
            max(1, int(round(local_routed_tokens))),
            d.hidden_size,
            d.moe_intermediate_size,
        )
        expert_ms += self.linear_ms(
            max(1, int(round(local_routed_tokens))),
            d.moe_intermediate_size,
            d.hidden_size,
        )
        shared_ms = 0.0
        if d.shared_experts:
            shared_ms = 2.0 * self.linear_ms(
                tokens, d.hidden_size, d.moe_intermediate_size
            )
            shared_ms += self.linear_ms(
                tokens, d.moe_intermediate_size, d.hidden_size
            )
        return {
            "post_attention_layernorm": self._vector_ms(
                tokens * d.hidden_size, passes=3
            ),
            "moe_gating_linear": self.linear_ms(
                tokens, d.hidden_size, d.routed_experts
            ),
            "moe_gating_routing_topk": self._vector_ms(
                tokens * d.routed_experts, passes=6
            ),
            "moe_shuffling": self._vector_ms(
                tokens * d.experts_per_token * d.hidden_size,
                passes=2,
            ),
            "moe_grouped_gemm": expert_ms,
            "share_expert_up_proj": shared_ms * 2.0 / 3.0,
            "share_expert_act": self._vector_ms(
                tokens * d.moe_intermediate_size, passes=4
            ),
            "share_expert_down_proj": shared_ms / 3.0,
            "add_ffn_residual": self._vector_ms(
                tokens * d.hidden_size, passes=2
            ),
        }
