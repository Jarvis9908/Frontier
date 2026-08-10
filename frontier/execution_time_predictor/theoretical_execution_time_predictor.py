"""Theoretical roofline execution-time predictor.

Implements the Ascend 950PR / DeepSeek-V3 theoretical modeling path from
docs/roadmap/deepseek-v3-ascend-950pr-simulation-design.md. Per-operator time is
``max(FLOPs / (peak * compute_efficiency), bytes / (bandwidth * bandwidth_efficiency))``
using device SKU peak throughput and HBM bandwidth, so no profiling CSVs are
required. Communication collectives delegate to the configured CC backend.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, TYPE_CHECKING

from frontier.config import (
    BaseExecutionTimePredictorConfig,
    BaseReplicaSchedulerConfig,
    MetricsConfig,
    ReplicaConfig,
)
from frontier.entities import Batch, ExecutionTime
from frontier.entities.time_components import AttentionTime, MLPTime, MoETime
from frontier.execution_time_predictor.base_execution_time_predictor import (
    BaseExecutionTimePredictor,
)
from frontier.types import ClusterType
from frontier.logger import init_logger

if TYPE_CHECKING:
    from frontier.cc_backend import BaseCCBackend
    from frontier.entities import EPBatchGroup

logger = init_logger(__name__)


class TheoreticalExecutionTimePredictor(BaseExecutionTimePredictor):
    """Roofline predictor driven by theoretical device specs.

    The predictor always operates in "normal" (non-dummy) mode from the base
    class perspective but bypasses the sklearn training/cache machinery by
    overriding ``_initialize_normal_mode`` and every prediction entry point.
    """

    # ExecutionTime constructor fields that are accumulated per layer
    # (single-layer granularity; stage-level overheads added once).
    _EXECUTION_TIME_FIELD_NAMES: tuple[str, ...] = (
        "attention_rope_execution_time",
        "attention_kv_cache_save_execution_time",
        "attention_decode_execution_time",
        "attention_prefill_execution_time",
        "attention_layer_pre_proj_execution_time",
        "attention_layer_post_proj_execution_time",
        "attn_norm_time",
        "mlp_norm_time",
        "add_time",
        "tensor_parallel_communication_time",
        "pipeline_parallel_communication_time",
        "expert_parallel_communication_time",
        "moe_gating_time",
        "moe_shuffling_time",
        "schedule_time",
        "sampler_e2e_time",
        "prepare_inputs_e2e_time",
        "process_model_outputs_time",
        "ray_comm_time",
        "mlp_layer_up_proj_execution_time",
        "mlp_layer_down_proj_execution_time",
        "mlp_layer_act_execution_time",
        "moe_grouped_gemm_time",
        "moe_gating_linear_time",
        "moe_gating_routing_topk_time",
        "add_attn_residual_time",
        "add_ffn_residual_time",
        "share_expert_up_proj_time",
        "share_expert_down_proj_time",
        "share_expert_act_time",
        "tensor_parallel_allgather_time",
        "share_expert_tensor_parallel_allreduce_time",
        "dp_input_allreduce_time",
        "dp_output_allreduce_time",
        "attn_tensor_parallel_allreduce_time",
        "moe_tensor_parallel_allreduce_time",
        "attn_mla_kv_cache_save_time",
        "attn_mla_prefill_kv_up_proj_time",
        "attn_mla_prefill_time",
        "attn_mla_decode_q_latent_proj_time",
        "attn_mla_decode_time",
        "attn_mla_v_up_proj_time",
        "attn_v4_mhc_time",
        "attn_v4_indexer_time",
        "attn_v4_compressor_time",
        "attn_v4_swa_kv_cache_save_time",
        "attn_v4_compressed_kv_cache_save_time",
        "attn_v4_prefill_time",
        "attn_v4_decode_time",
        "attn_v4_o_proj_time",
        "attn_kda_proj_time",
        "attn_kda_conv_time",
        "attn_kda_gate_time",
        "attn_kda_prefill_time",
        "attn_kda_decode_time",
        "attn_kda_state_save_time",
        "attn_kda_o_proj_time",
    )

    def __init__(
        self,
        predictor_config: BaseExecutionTimePredictorConfig,
        replica_config: ReplicaConfig,
        replica_scheduler_config: BaseReplicaSchedulerConfig,
        metrics_config: MetricsConfig,
        cc_backend: Optional["BaseCCBackend"] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            predictor_config,
            replica_config,
            replica_scheduler_config,
            metrics_config,
        )
        self._cc_backend = cc_backend
        self._precision = str(getattr(predictor_config, "precision", "fp8")).lower()
        self._compute_efficiency = float(
            getattr(predictor_config, "compute_efficiency", 0.35)
        )
        self._bandwidth_efficiency = float(
            getattr(predictor_config, "bandwidth_efficiency", 0.8)
        )
        self._kv_cache_dtype_bytes = float(
            getattr(predictor_config, "kv_cache_dtype_bytes", 2.0)
        )
        self._cpu_overhead_ms = float(
            getattr(predictor_config, "cpu_overhead_ms", 0.0)
        )
        self._fallback_network_bandwidth_gbps = float(
            getattr(predictor_config, "fallback_network_bandwidth_gbps", 16000.0)
        )
        self._fallback_network_latency_us = float(
            getattr(predictor_config, "fallback_network_latency_us", 1.0)
        )

        device = replica_config.device_config
        self._fp16_tflops = float(getattr(device, "fp16_tflops", 0) or 0)
        self._fp8_tflops = float(getattr(device, "fp8_tflops", 0) or 0)
        self._fp4_tflops = float(getattr(device, "fp4_tflops", 0) or 0)
        self._hbm_bandwidth_gbps = float(
            getattr(device, "hbm_bandwidth_gbps", 0) or 0
        )
        self._use_fp8 = self._precision == "fp8" and self._fp8_tflops > 0
        self._gemm_tflops = self._fp8_tflops if self._use_fp8 else self._fp16_tflops
        self._bytes_per_elem = 1.0 if self._use_fp8 else 2.0
        # MXFP4 (E2M1 + UE8M0 scale): 0.5 B payload plus 1 scale byte per
        # 32-element block (configurable default matching Kimi-K3/V4 experts).
        self._mxfp4_scale_bytes_per_elem = 1.0 / 32.0
        self._expert_bytes_per_elem = 0.5 + self._mxfp4_scale_bytes_per_elem
        if self._gemm_tflops <= 0 or self._hbm_bandwidth_gbps <= 0:
            raise ValueError(
                "TheoreticalExecutionTimePredictor requires a device SKU with "
                "fp16_tflops > 0 and hbm_bandwidth_gbps > 0 (e.g. 'ascend_950pr'). "
                f"Got fp16={self._fp16_tflops}, fp8={self._fp8_tflops}, "
                f"hbm_bw={self._hbm_bandwidth_gbps}."
            )
        # MLA attention kernels use BF16 in the DSV3 op-precision map.
        self._attn_tflops = self._fp16_tflops
        self._attn_bytes_per_elem = 2.0
        logger.info(
            "TheoreticalExecutionTimePredictor initialized: precision=%s, "
            "gemm_peak=%.1f TFLOPS (eff=%.2f), hbm=%.1f GB/s (eff=%.2f), "
            "device=%s",
            self._precision,
            self._gemm_tflops,
            self._compute_efficiency,
            self._hbm_bandwidth_gbps,
            self._bandwidth_efficiency,
            getattr(replica_config, "device", "?"),
        )

    # ------------------------------------------------------------------
    # Roofline helpers
    # ------------------------------------------------------------------

    def _compute_ms(self, flops: float, tflops: Optional[float] = None) -> float:
        peak = tflops or self._gemm_tflops
        effective = peak * self._compute_efficiency
        if effective <= 0 or flops <= 0:
            return 0.0
        return flops / (effective * 1e12) * 1e3

    def _memory_ms(self, num_bytes: float) -> float:
        if num_bytes <= 0 or self._hbm_bandwidth_gbps <= 0:
            return 0.0
        effective = self._hbm_bandwidth_gbps * self._bandwidth_efficiency
        if effective <= 0:
            return 0.0
        # hbm_bandwidth_gbps is in GB/s (Ascend 950PR HBM = 1.6 TB/s ->
        # 1600.0 GB/s), so bytes/s = effective * 1e9. The previous /8
        # treated the field as Gb/s and inflated every memory-bound time
        # by 8x.
        return num_bytes / (effective * 1e9) * 1e3

    def _op_ms(
        self,
        flops: float,
        num_bytes: float,
        tflops: Optional[float] = None,
    ) -> float:
        return max(self._compute_ms(flops, tflops), self._memory_ms(num_bytes))

    @staticmethod
    def _tokens(batch_or_group: Any) -> int:
        return max(
            0,
            int(
                getattr(batch_or_group, "total_num_tokens", 0)
                or getattr(batch_or_group, "num_tokens", 0)
                or 0
            ),
        )

    def _prefill_decode_tokens(self, batch: Batch) -> tuple[int, int]:
        prefill = max(0, int(getattr(batch, "num_prefill_tokens", 0) or 0))
        decode = max(0, int(getattr(batch, "num_decode_tokens", 0) or 0))
        return prefill, decode

    # ------------------------------------------------------------------
    # Attention (MLA-aware)
    # ------------------------------------------------------------------

    def predict_attention_layer_time(
        self,
        batch: Batch,
        layer_id: int,
        cluster_type: ClusterType,
    ) -> AttentionTime:
        model = self._model_config
        family_id = model.get_attention_family().family_id
        if family_id == "sparse_mla_v4_attention":
            return self._predict_v4_attention_time(batch, layer_id)
        if family_id == "kimi_k3_hybrid_attention":
            return self._predict_kimi_k3_attention_time(batch, layer_id)
        if getattr(model, "use_mla", False):
            return self._predict_mla_attention_time(batch)

        hidden = int(model.embedding_dim)
        tokens = self._tokens(batch)
        prefill, decode = self._prefill_decode_tokens(batch)
        prefill_time = (
            self._op_ms(
                2 * prefill * hidden * hidden,
                prefill * hidden * self._bytes_per_elem,
            )
            if prefill > 0
            else 0.0
        )
        decode_time = (
            self._op_ms(2 * decode * hidden * hidden, decode * hidden * 2.0)
            if decode > 0
            else 0.0
        )
        norm = self._memory_ms(2 * tokens * hidden * 2.0)
        return AttentionTime(
            attention_prefill_execution_time=prefill_time,
            attention_decode_execution_time=decode_time,
            attention_rope_execution_time=0.0,
            attention_kv_cache_save_execution_time=self._memory_ms(
                tokens * hidden * self._kv_cache_dtype_bytes
            ),
            attn_norm_time=norm,
        )

    def _predict_v4_attention_time(
        self, batch: Batch, layer_id: int
    ) -> AttentionTime:
        """DeepSeek-V4 sparse-MLA layer roofline (per-layer formula set)."""
        model = self._model_config
        hidden = int(model.embedding_dim)
        heads = max(1, int(model.num_q_heads))
        head_dim = int(model.get_head_dim())
        q_lora = int(getattr(model, "q_lora_rank", 0) or 0)
        o_lora = int(getattr(model, "o_lora_rank", 0) or 0)
        o_groups = max(1, int(getattr(model, "o_groups", 1) or 1))
        hc_mult = max(1, int(getattr(model, "hc_mult", 1) or 1))
        window = int(getattr(model, "sliding_window", 128) or 128)
        index_topk = int(getattr(model, "index_topk", 0) or 0)
        index_width = int(
            getattr(model, "index_n_heads", 0) or 0
        ) * int(getattr(model, "index_head_dim", 0) or 0)
        ratio = model.get_compress_ratio(layer_id)
        layer_type = model.get_v4_layer_type(layer_id)
        attn_tp = max(1, int(self._replica_config.attn_tensor_parallel_size))
        local_heads = max(1, heads // attn_tp)

        tokens = self._tokens(batch)
        prefill, decode = self._prefill_decode_tokens(batch)
        if tokens == 0:
            return AttentionTime()

        # Effective attention read set per query token: SWA window + topk
        # compressed entries (C4 uses the indexer topk; C128 uses the same
        # index_topk until an official per-layer topk field is present).
        if layer_type == "c4":
            local_window = 8
            topk = index_topk
        elif layer_type == "c128":
            local_window = window
            topk = index_topk
        else:
            local_window = window
            topk = 0
        read_keys = local_window + topk

        # mHC pre/post mix (small GEMMs, FP8).
        mhc_flops = 2 * tokens * hidden * (hc_mult * hc_mult + 2 * hc_mult)
        mhc_bytes = (
            tokens * (hc_mult * hidden + hc_mult * hc_mult + 2 * hc_mult)
        ) * self._bytes_per_elem
        mhc_time = self._op_ms(mhc_flops, mhc_bytes)

        # fused wqa/wkv (replicated per rank): H -> q_lora + head_dim.
        fused_flops = 2 * tokens * hidden * (q_lora + head_dim)
        fused_bytes = (
            tokens * (hidden + q_lora + head_dim)
        ) * self._bytes_per_elem
        fused_time = self._op_ms(fused_flops, fused_bytes)

        # wq_b (TP-sharded): q_lora -> heads * head_dim.
        wq_b_flops = 2 * tokens * q_lora * (heads * head_dim // attn_tp)
        wq_b_bytes = (
            tokens * (q_lora + local_heads * head_dim)
        ) * self._bytes_per_elem
        wq_b_time = self._op_ms(wq_b_flops, wq_b_bytes)

        # Indexer (C4 only): weights_proj + topk selection.
        if layer_type == "c4" and index_width > 0:
            indexer_flops = 2 * tokens * hidden * index_width
            indexer_bytes = (
                tokens * (hidden + index_width) * self._bytes_per_elem
                + tokens * index_topk * 4
            )
            indexer_time = self._op_ms(indexer_flops, indexer_bytes)
        else:
            indexer_time = 0.0

        # Compressor (ratio > 1): fused_wkv_wgate H -> 2*coff*head_dim.
        if ratio > 1:
            coff = 2 if ratio == 4 else 1
            compressor_ge_mms = 2 if ratio == 4 else 1
            compressor_flops = (
                2 * tokens * hidden * (2 * coff * head_dim) * compressor_ge_mms
            )
            compressor_bytes = (
                tokens
                * (hidden + 2 * coff * head_dim)
                * self._bytes_per_elem
                * compressor_ge_mms
            )
            compressor_time = self._op_ms(compressor_flops, compressor_bytes)
        else:
            compressor_time = 0.0

        # KV cache writes: 584 B/token SWA + 584 B per compressed group.
        swa_save = self._memory_ms(tokens * 584.0)
        compressed_save = (
            self._memory_ms((tokens // ratio) * 584.0) if ratio > 1 else 0.0
        )

        # Sparse attention kernels (BF16 attention path). The per-query
        # key set is bounded by the SWA window plus compressed entries
        # (read_keys), so prefill cost is linear in T:
        # 2 * T * heads * head_dim * (window + topk) / TP (design doc).
        v4_prefill = (
            self._op_ms(
                2 * prefill * local_heads * head_dim * read_keys,
                prefill * read_keys * 584.0,
                tflops=self._attn_tflops,
            )
            if prefill > 0
            else 0.0
        )
        v4_decode = (
            self._op_ms(
                2 * decode * local_heads * head_dim * read_keys,
                decode * read_keys * 584.0,
                tflops=self._attn_tflops,
            )
            if decode > 0
            else 0.0
        )

        # Grouped output projection: wo_a (heads*head_dim/groups ->
        # groups*o_lora) then wo_b (groups*o_lora -> H), TP-sharded.
        wo_a_flops = 2 * tokens * heads * head_dim * o_lora // attn_tp
        wo_b_flops = 2 * tokens * (o_groups * o_lora // attn_tp) * hidden
        o_proj_bytes = (
            tokens * (local_heads * head_dim + hidden)
        ) * self._bytes_per_elem
        o_proj_time = self._op_ms(wo_a_flops + wo_b_flops, o_proj_bytes)

        norm = self._memory_ms(2 * tokens * hidden * 2.0)

        return AttentionTime(
            attn_norm_time=norm,
            attn_v4_mhc_time=mhc_time,
            attn_v4_indexer_time=indexer_time,
            attn_v4_compressor_time=compressor_time + fused_time + wq_b_time,
            attn_v4_swa_kv_cache_save_time=swa_save,
            attn_v4_compressed_kv_cache_save_time=compressed_save,
            attn_v4_prefill_time=v4_prefill,
            attn_v4_decode_time=v4_decode,
            attn_v4_o_proj_time=o_proj_time,
        )

    def _predict_mla_attention_time(self, batch: Batch) -> AttentionTime:
        model = self._model_config
        hidden = int(model.embedding_dim)
        attn_tp = max(1, int(self._replica_config.attn_tensor_parallel_size))
        num_local_heads = max(1, int(model.num_q_heads) // attn_tp)
        kv_rank = int(getattr(model, "kv_lora_rank", 0) or 0)
        rope = int(getattr(model, "qk_rope_head_dim", 0) or 0)
        if bool(getattr(model, "mla_use_nope", False)):
            # Kimi-K3 Gated MLA is NoPE: no rotary KV cache dimension.
            rope = 0
        qk_nope = int(getattr(model, "qk_nope_head_dim", 0) or 0)
        v_dim = int(getattr(model, "v_head_dim", 0) or 0)
        q_lora = int(getattr(model, "q_lora_rank", 0) or 0)
        latent = kv_rank + rope
        tokens = self._tokens(batch)
        prefill, decode = self._prefill_decode_tokens(batch)

        # kv_a projection (replicated per TP rank, BF16): h -> (kv_lora_rank + rope)
        kv_up_proj = (
            self._op_ms(
                2 * tokens * latent * hidden,
                (tokens * latent + tokens * hidden) * self._attn_bytes_per_elem,
                tflops=self._attn_tflops,
            )
            if latent > 0 and tokens > 0
            else 0.0
        )
        # Prefill attention kernel (BF16): local heads read the full latent.
        prefill_seq = max(1, prefill)
        attn_prefill = (
            self._op_ms(
                2 * prefill * prefill_seq * num_local_heads * (qk_nope + rope),
                prefill * prefill_seq * latent * self._attn_bytes_per_elem,
                tflops=self._attn_tflops,
            )
            if prefill > 0 and latent > 0
            else 0.0
        )
        # Decode q latent projection (q_a replicated + q_b per local heads, BF16).
        if q_lora > 0:
            decode_q_flops = (
                2 * decode * hidden * q_lora
                + 2 * decode * q_lora * num_local_heads * (qk_nope + rope)
            )
        else:
            decode_q_flops = (
                2 * decode * hidden * num_local_heads * (qk_nope + rope)
            )
        decode_q_bytes = (
            decode * hidden + decode * num_local_heads * (qk_nope + rope)
        ) * self._attn_bytes_per_elem
        decode_q_proj = (
            self._op_ms(
                decode_q_flops, decode_q_bytes, tflops=self._attn_tflops
            )
            if decode > 0
            else 0.0
        )
        # Decode attention kernel (BF16): per token reads its cached latent.
        decode_seq = max(1, decode)
        attn_decode = (
            self._op_ms(
                2 * decode * decode_seq * num_local_heads
                * (qk_nope * kv_rank + rope * rope),
                decode * decode_seq * latent * self._attn_bytes_per_elem,
                tflops=self._attn_tflops,
            )
            if decode > 0 and latent > 0
            else 0.0
        )
        # v_up projection (BF16): kv_rank -> local heads * v_dim.
        v_up_proj = (
            self._op_ms(
                2 * tokens * num_local_heads * v_dim * kv_rank,
                (tokens * num_local_heads * v_dim + tokens * kv_rank)
                * self._attn_bytes_per_elem,
                tflops=self._attn_tflops,
            )
            if tokens > 0 and kv_rank > 0 and v_dim > 0
            else 0.0
        )
        # KV cache save: latent vector per token (BF16 by default).
        kv_save = (
            self._memory_ms(tokens * latent * self._kv_cache_dtype_bytes)
            if latent > 0
            else 0.0
        )
        # o_proj (outside MLA scope, FP8 per the DSV3 precision map).
        o_gate_flops = 0.0
        if bool(getattr(model, "mla_use_output_gate", False)):
            o_gate_flops = 2 * tokens * hidden * (
                num_local_heads * v_dim
            )
        post_proj = (
            self._op_ms(
                2 * tokens * hidden * (num_local_heads * v_dim)
                + o_gate_flops,
                (tokens * hidden + tokens * num_local_heads * v_dim)
                * self._bytes_per_elem,
            )
            if tokens > 0 and v_dim > 0
            else 0.0
        )
        rope_time = (
            self._op_ms(
                2 * tokens * num_local_heads * rope * 4,
                tokens * num_local_heads * rope * self._attn_bytes_per_elem,
                tflops=self._attn_tflops,
            )
            if tokens > 0 and rope > 0
            else 0.0
        )
        norm = self._memory_ms(2 * tokens * hidden * 2.0)

        return AttentionTime(
            attention_layer_post_proj_execution_time=post_proj,
            attention_rope_execution_time=rope_time,
            attn_norm_time=norm,
            attn_mla_kv_cache_save_time=kv_save,
            attn_mla_prefill_kv_up_proj_time=kv_up_proj,
            attn_mla_prefill_time=attn_prefill,
            attn_mla_decode_q_latent_proj_time=decode_q_proj,
            attn_mla_decode_time=attn_decode,
            attn_mla_v_up_proj_time=v_up_proj,
        )

    def _predict_kimi_k3_attention_time(
        self, batch: Batch, layer_id: int
    ) -> AttentionTime:
        """Kimi-K3 per-layer attention: KDA layers vs Gated MLA layers."""
        model = self._model_config
        if model.is_kda_layer(layer_id):
            return self._predict_kda_attention_time(batch, layer_id)
        return self._predict_mla_attention_time(batch)

    def _predict_kda_attention_time(
        self, batch: Batch, layer_id: int
    ) -> AttentionTime:
        """Exact KDA recurrent-state roofline for one Kimi-K3 layer.

        State shapes mirror vLLM's MambaStateShapeCalculator.kda_state_shape:
        recurrent ``(heads, head_dim, head_dim)`` plus conv state
        ``(3*heads*head_dim, conv_kernel-1)`` per TP rank.
        """
        model = self._model_config
        hidden = int(model.embedding_dim)
        linear_attn_config = model.linear_attn_config or {}
        heads = int(linear_attn_config.get("num_heads", 0) or 0)
        head_dim = int(linear_attn_config.get("head_dim", 0) or 0)
        conv_kernel = int(linear_attn_config.get("short_conv_kernel_size", 4) or 4)
        chunk_size = 128
        attn_tp = max(1, int(self._replica_config.attn_tensor_parallel_size))
        tokens = self._tokens(batch)
        prefill, decode = self._prefill_decode_tokens(batch)
        if tokens == 0 or heads <= 0 or head_dim <= 0:
            return AttentionTime()

        proj_size = heads * head_dim
        local_proj = proj_size // attn_tp

        # q/k/v projections (TP-sharded).
        qkv_flops = 2 * tokens * hidden * (3 * local_proj)
        qkv_bytes = (tokens * hidden + tokens * 3 * local_proj) * 2.0
        proj_time = self._op_ms(qkv_flops, qkv_bytes, tflops=self._attn_tflops)

        # Short depthwise convolutions (memory-bound).
        conv_flops = 2 * tokens * conv_kernel * (3 * local_proj)
        conv_bytes = tokens * 3 * local_proj * conv_kernel * 2.0
        conv_time = self._op_ms(conv_flops, conv_bytes, tflops=self._attn_tflops)

        # Forget gate (f_a/f_b) + full-rank output gate (g_a/g_b).
        gate_flops = 2 * tokens * (hidden * head_dim + head_dim * proj_size // attn_tp)
        gate_flops += 2 * tokens * (hidden * head_dim + head_dim * proj_size // attn_tp)
        gate_bytes = (
            tokens * (2 * hidden + 2 * local_proj) * 2.0
        )
        gate_time = self._op_ms(gate_flops, gate_bytes, tflops=self._attn_tflops)

        # Per-head beta projection.
        beta_flops = 2 * tokens * hidden * heads
        beta_bytes = (tokens * hidden + tokens * heads) * 2.0
        beta_time = self._op_ms(beta_flops, beta_bytes, tflops=self._attn_tflops)

        # Chunked prefill: intra-chunk quadratic (C) + inter-chunk state (hd).
        kda_prefill = (
            self._op_ms(
                2
                * prefill
                * heads
                * head_dim
                * (chunk_size + head_dim)
                // attn_tp,
                prefill * local_proj * (chunk_size + head_dim) * 2.0,
                tflops=self._attn_tflops,
            )
            if prefill > 0
            else 0.0
        )

        # Recurrent decode: state read + delta-rule update per token.
        kda_decode = (
            self._op_ms(
                2 * decode * heads * head_dim * head_dim * 2 // attn_tp,
                decode * local_proj * head_dim * 2.0 * 2,
                tflops=self._attn_tflops,
            )
            if decode > 0
            else 0.0
        )

        # Recurrent + conv state bytes (full replica, BF16). Written once per
        # request at prefill; decode per-token state traffic is in kda_decode.
        state_bytes = (
            heads * head_dim * head_dim
            + 3 * heads * head_dim * (conv_kernel - 1)
        ) * 2.0
        state_save = self._memory_ms(state_bytes) if prefill > 0 else 0.0

        # Output projection (TP-sharded) + gated o_norm.
        o_proj_flops = 2 * tokens * proj_size * hidden // attn_tp
        o_proj_bytes = (tokens * local_proj + tokens * hidden) * 2.0
        o_proj_time = self._op_ms(
            o_proj_flops, o_proj_bytes, tflops=self._attn_tflops
        )

        norm = self._memory_ms(2 * tokens * hidden * 2.0)
        return AttentionTime(
            attn_norm_time=norm,
            attn_kda_proj_time=proj_time + beta_time,
            attn_kda_conv_time=conv_time,
            attn_kda_gate_time=gate_time,
            attn_kda_prefill_time=kda_prefill,
            attn_kda_decode_time=kda_decode,
            attn_kda_state_save_time=state_save,
            attn_kda_o_proj_time=o_proj_time,
        )

    # ------------------------------------------------------------------
    # MLP / MoE
    # ------------------------------------------------------------------

    def predict_mlp_layer_time(
        self,
        batch: Batch,
        layer_id: int,
        cluster_type: ClusterType,
    ) -> MLPTime:
        model = self._model_config
        hidden = int(model.embedding_dim)
        intermediate = int(
            getattr(model, "dense_mlp_hidden_dim", 0)
            or getattr(model, "mlp_hidden_dim", 0)
            or 0
        )
        tokens = self._tokens(batch)
        if tokens == 0 or intermediate <= 0:
            return MLPTime(mlp_norm_time=self._memory_ms(0))
        up_proj = self._op_ms(
            2 * tokens * hidden * intermediate,
            (tokens * hidden + tokens * intermediate) * self._bytes_per_elem,
        )
        down_proj = self._op_ms(
            2 * tokens * intermediate * hidden,
            (tokens * intermediate + tokens * hidden) * self._bytes_per_elem,
        )
        act_time = self._op_ms(0, tokens * intermediate * self._bytes_per_elem)
        norm = self._memory_ms(2 * tokens * hidden * 2.0)
        return MLPTime(
            mlp_layer_up_proj_execution_time=up_proj,
            mlp_layer_down_proj_execution_time=down_proj,
            mlp_layer_act_execution_time=act_time,
            mlp_norm_time=norm,
        )

    def predict_moe_layer_time(
        self,
        batch_or_group: "Batch | EPBatchGroup",
        layer_id: int,
        cluster_type: ClusterType,
        per_expert_tokens: Optional[Dict[int, int]] = None,
    ) -> MoETime:
        model = self._model_config
        hidden = int(model.embedding_dim)
        num_experts = max(1, int(model.num_experts))
        topk = max(1, int(model.num_experts_per_tok or 1))
        moe_intermediate = int(model.mlp_hidden_dim)
        latent = int(getattr(model, "routed_expert_hidden_size", 0) or 0)
        expert_input_dim = latent if latent > 0 else hidden
        ep_size = max(1, int(self._replica_config.moe_expert_parallel_size))
        local_experts = max(1, num_experts // ep_size)
        tokens = self._tokens(batch_or_group)
        expert_dtype = str(getattr(model, "expert_dtype", "") or "").lower()
        use_fp4_experts = expert_dtype == "fp4" and self._fp4_tflops > 0
        expert_tflops = (
            self._fp4_tflops if use_fp4_experts else self._gemm_tflops
        )
        expert_bytes_per_elem = (
            self._expert_bytes_per_elem
            if use_fp4_experts
            else self._bytes_per_elem
        )
        # Grouped-GEMM byte accounting: an expert's weight matrix is read once
        # per layer and reused across every token routed to that expert in the
        # batch, so weight bytes must NOT be multiplied by tokens_per_expert
        # (the old per-token weight streaming model overestimates prefill MoE
        # time by 1-2 orders of magnitude once a batch has >1 token per expert).
        weight_bytes_per_expert = (
            3 * moe_intermediate * expert_input_dim
        ) * expert_bytes_per_elem
        activation_bytes_per_routed_token = (
            expert_input_dim + 3 * moe_intermediate
        ) * expert_bytes_per_elem

        # Gating linear (BF16, router replicated): h -> num_experts.
        gating_linear = (
            self._op_ms(
                2 * tokens * hidden * num_experts,
                (tokens * hidden + tokens * num_experts) * 2.0,
                tflops=self._fp16_tflops,
            )
            if tokens > 0
            else 0.0
        )
        gating_topk = (
            self._op_ms(0, tokens * num_experts * 2.0, tflops=self._fp16_tflops)
            if tokens > 0
            else 0.0
        )

        # Grouped GEMM (FP8): local experts x routed tokens.
        if per_expert_tokens:
            expert_tokens = {
                int(expert_id): int(count)
                for expert_id, count in per_expert_tokens.items()
            }
            grouped_flops = sum(
                count * 3 * 2 * moe_intermediate * expert_input_dim
                for count in expert_tokens.values()
            )
            grouped_bytes = sum(
                count
                * activation_bytes_per_routed_token
                for count in expert_tokens.values()
            ) + len(expert_tokens) * weight_bytes_per_expert
        else:
            routed_tokens = tokens * topk
            tokens_per_expert = routed_tokens / num_experts
            grouped_flops = (
                local_experts
                * tokens_per_expert
                * 3
                * 2
                * moe_intermediate
                * expert_input_dim
            )
            # Small decode batches (tokens_per_expert < 1) keep the expected
            # per-expert hit accounting; larger batches read each local
            # expert's weights exactly once (weight reuse inside the batch).
            weight_read_fraction = min(1.0, tokens_per_expert)
            routed_tokens_local = local_experts * tokens_per_expert
            grouped_bytes = (
                local_experts
                * weight_read_fraction
                * weight_bytes_per_expert
                + routed_tokens_local * activation_bytes_per_routed_token
            )
        # Latent MoE down/up projections (folded into grouped GEMM time for
        # the numerical model; they are non-expert FP8/BF16 linears).
        if latent > 0 and tokens > 0:
            latent_down = self._op_ms(
                2 * tokens * hidden * latent,
                (tokens * hidden + tokens * latent) * self._bytes_per_elem,
            )
            latent_up = self._op_ms(
                2 * tokens * latent * hidden,
                (tokens * latent + tokens * hidden) * self._bytes_per_elem,
            )
            grouped_flops += (
                2 * tokens * hidden * latent + 2 * tokens * latent * hidden
            )
            grouped_bytes += (
                tokens * (hidden + latent) * self._bytes_per_elem * 2
            )
            latent_proj_time = latent_down + latent_up
        else:
            latent_proj_time = 0.0
        grouped_gemm = self._op_ms(
            grouped_flops, grouped_bytes, tflops=expert_tflops
        )
        grouped_gemm += latent_proj_time

        shuffle_width = expert_input_dim if expert_input_dim > 0 else hidden
        shuffling = (
            self._memory_ms(tokens * shuffle_width * 2.0 * 2)
            if tokens > 0
            else 0.0
        )
        norm = self._memory_ms(2 * tokens * hidden * 2.0) if tokens > 0 else 0.0

        # Shared expert (replicated per rank, BF16): gate+up and down.
        share_dim = int(getattr(model, "share_expert_dim", 0) or 0)
        if tokens > 0 and share_dim > 0:
            share_up = self._op_ms(
                2 * 2 * tokens * hidden * share_dim,
                (2 * tokens * hidden + 2 * tokens * share_dim) * 2.0,
                tflops=self._fp16_tflops,
            )
            share_down = self._op_ms(
                2 * tokens * share_dim * hidden,
                (tokens * share_dim + tokens * hidden) * 2.0,
                tflops=self._fp16_tflops,
            )
            share_act = self._op_ms(
                0, tokens * share_dim * 2.0, tflops=self._fp16_tflops
            )
        else:
            share_up = share_down = share_act = 0.0

        return MoETime(
            moe_grouped_gemm_time=grouped_gemm,
            moe_gating_linear_time=gating_linear,
            moe_gating_routing_topk_time=gating_topk,
            moe_shuffling_time=shuffling,
            mlp_norm_time=norm,
            share_expert_up_proj_time=share_up,
            share_expert_down_proj_time=share_down,
            share_expert_act_time=share_act,
        )

    # ------------------------------------------------------------------
    # Stage composition
    # ------------------------------------------------------------------

    def predict_stage_execution_time(
        self,
        batch: Batch,
        stage_id: int,
        cluster_type: ClusterType,
        num_layers: int = 1,
        layer_id: int = 0,
    ) -> ExecutionTime:
        num_layers = max(1, int(num_layers))
        model = self._model_config
        is_moe_model = bool(getattr(model, "is_moe", False))
        hidden = int(model.embedding_dim)
        tokens = self._tokens(batch)
        prefill, _ = self._prefill_decode_tokens(batch)

        attn_tp = max(1, int(self._replica_config.attn_tensor_parallel_size))
        moe_tp = max(1, int(self._replica_config.moe_tensor_parallel_size))
        dp_size = max(1, int(self._replica_config.attn_data_parallel_size))

        fields: dict[str, float] = {name: 0.0 for name in self._EXECUTION_TIME_FIELD_NAMES}
        layer_is_moe: list[bool] = []
        for layer_offset in range(num_layers):
            current_layer_id = layer_id + layer_offset
            include_moe = (
                model.is_moe_layer(current_layer_id) if is_moe_model else False
            )
            layer_is_moe.append(include_moe)

            attention_time = self.predict_attention_layer_time(
                batch, current_layer_id, cluster_type
            )
            fields["attn_norm_time"] += attention_time.attn_norm_time
            fields["attention_rope_execution_time"] += (
                attention_time.attention_rope_execution_time
            )
            fields["attention_kv_cache_save_execution_time"] += (
                attention_time.attention_kv_cache_save_execution_time
            )
            fields["attention_prefill_execution_time"] += (
                attention_time.attention_prefill_execution_time
            )
            fields["attention_decode_execution_time"] += (
                attention_time.attention_decode_execution_time
            )
            fields["attention_layer_pre_proj_execution_time"] += (
                attention_time.attention_layer_pre_proj_execution_time
            )
            fields["attention_layer_post_proj_execution_time"] += (
                attention_time.attention_layer_post_proj_execution_time
            )
            fields["attn_mla_kv_cache_save_time"] += (
                attention_time.attn_mla_kv_cache_save_time
            )
            fields["attn_mla_prefill_kv_up_proj_time"] += (
                attention_time.attn_mla_prefill_kv_up_proj_time
            )
            fields["attn_mla_prefill_time"] += attention_time.attn_mla_prefill_time
            fields["attn_mla_decode_q_latent_proj_time"] += (
                attention_time.attn_mla_decode_q_latent_proj_time
            )
            fields["attn_mla_decode_time"] += attention_time.attn_mla_decode_time
            fields["attn_mla_v_up_proj_time"] += attention_time.attn_mla_v_up_proj_time
            fields["attn_v4_mhc_time"] += attention_time.attn_v4_mhc_time
            fields["attn_v4_indexer_time"] += attention_time.attn_v4_indexer_time
            fields["attn_v4_compressor_time"] += (
                attention_time.attn_v4_compressor_time
            )
            fields["attn_v4_swa_kv_cache_save_time"] += (
                attention_time.attn_v4_swa_kv_cache_save_time
            )
            fields["attn_v4_compressed_kv_cache_save_time"] += (
                attention_time.attn_v4_compressed_kv_cache_save_time
            )
            fields["attn_v4_prefill_time"] += attention_time.attn_v4_prefill_time
            fields["attn_v4_decode_time"] += attention_time.attn_v4_decode_time
            fields["attn_v4_o_proj_time"] += attention_time.attn_v4_o_proj_time
            fields["attn_kda_proj_time"] += attention_time.attn_kda_proj_time
            fields["attn_kda_conv_time"] += attention_time.attn_kda_conv_time
            fields["attn_kda_gate_time"] += attention_time.attn_kda_gate_time
            fields["attn_kda_prefill_time"] += attention_time.attn_kda_prefill_time
            fields["attn_kda_decode_time"] += attention_time.attn_kda_decode_time
            fields["attn_kda_state_save_time"] += (
                attention_time.attn_kda_state_save_time
            )
            fields["attn_kda_o_proj_time"] += attention_time.attn_kda_o_proj_time

            if include_moe:
                moe_time = self.predict_moe_layer_time(
                    batch, current_layer_id, cluster_type
                )
                fields["mlp_norm_time"] += moe_time.mlp_norm_time
                fields["moe_grouped_gemm_time"] += moe_time.moe_grouped_gemm_time
                fields["moe_gating_linear_time"] += moe_time.moe_gating_linear_time
                fields["moe_gating_routing_topk_time"] += (
                    moe_time.moe_gating_routing_topk_time
                )
                fields["moe_shuffling_time"] += moe_time.moe_shuffling_time
                fields["share_expert_up_proj_time"] += moe_time.share_expert_up_proj_time
                fields["share_expert_down_proj_time"] += (
                    moe_time.share_expert_down_proj_time
                )
                fields["share_expert_act_time"] += moe_time.share_expert_act_time
            else:
                mlp_time = self.predict_mlp_layer_time(
                    batch, current_layer_id, cluster_type
                )
                fields["mlp_norm_time"] += mlp_time.mlp_norm_time
                fields["mlp_layer_up_proj_execution_time"] += (
                    mlp_time.mlp_layer_up_proj_execution_time
                )
                fields["mlp_layer_down_proj_execution_time"] += (
                    mlp_time.mlp_layer_down_proj_execution_time
                )
                fields["mlp_layer_act_execution_time"] += mlp_time.mlp_layer_act_execution_time

            # Per-layer communication.
            tp_payload = tokens * hidden * self._bytes_per_elem
            if attn_tp > 1:
                attn_tp_allreduce = self.predict_allreduce_time(
                    tp_payload, attn_tp, cluster_type, comm_domain="ATTN_TP"
                )
                fields["attn_tensor_parallel_allreduce_time"] += attn_tp_allreduce
                fields["tensor_parallel_communication_time"] += attn_tp_allreduce
            if moe_tp > 1:
                moe_tp_allreduce = self.predict_allreduce_time(
                    tp_payload, moe_tp, cluster_type, comm_domain="MOE_TP"
                )
                fields["moe_tensor_parallel_allreduce_time"] += moe_tp_allreduce
                fields["tensor_parallel_communication_time"] += moe_tp_allreduce
            if (
                include_moe
                and dp_size > 1
                and prefill > 0
                and cluster_type in (ClusterType.MONOLITHIC, ClusterType.PREFILL)
            ):
                total_all = tokens * dp_size
                fields["dp_input_allreduce_time"] += self.predict_allreduce_time(
                    total_all * (hidden + int(model.num_experts)) * 2,
                    dp_size,
                    cluster_type,
                    comm_domain="DP",
                )
                fields["dp_output_allreduce_time"] += self.predict_allreduce_time(
                    total_all * hidden * 2,
                    dp_size,
                    cluster_type,
                    comm_domain="DP",
                )

        # Stage-level overheads (once per stage, not per layer).
        overhead = self._cpu_overhead_ms
        for field_name in (
            "schedule_time",
            "sampler_e2e_time",
            "prepare_inputs_e2e_time",
            "process_model_outputs_time",
            "ray_comm_time",
        ):
            fields[field_name] += overhead

        # PP send/recv is skipped on the last pipeline stage (PP=1 here).
        fields["pipeline_parallel_communication_time"] = 0.0
        fields["moe_gating_time"] = (
            fields["moe_gating_linear_time"] + fields["moe_gating_routing_topk_time"]
        )

        # Mixed-layer aggregation: ExecutionTime._get_block_execution_time() uses
        # either the MoE or the MLP component based on the model-level flag. For
        # a stage spanning both dense and MoE layers (e.g. DSV3 first 3 layers
        # dense), fold dense FFN time into the MoE component so model_time stays
        # correct; per-layer calls keep semantically clean is_moe flags and the
        # metrics layer separately augments dense trace spans.
        dense_mlp_time = (
            fields["mlp_layer_up_proj_execution_time"]
            + fields["mlp_layer_down_proj_execution_time"]
            + fields["mlp_layer_act_execution_time"]
        )
        if num_layers > 1 and is_moe_model and dense_mlp_time > 0.0:
            fields["moe_grouped_gemm_time"] += dense_mlp_time

        effective_is_moe = layer_is_moe[0] if num_layers == 1 else is_moe_model
        return ExecutionTime(
            num_layers_per_pipeline_stage=1,
            is_moe=effective_is_moe,
            **fields,
        )

    # ------------------------------------------------------------------
    # Communication primitives
    # ------------------------------------------------------------------

    def _fallback_comm_ms(self, data_size_bytes: int, num_devices: int) -> float:
        bandwidth = self._fallback_network_bandwidth_gbps
        latency_ms = self._fallback_network_latency_us / 1000.0
        if bandwidth <= 0 or data_size_bytes <= 0:
            return latency_ms
        return latency_ms + data_size_bytes / (bandwidth * 1e9 / 8) * 1e3

    def predict_allreduce_time(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: ClusterType,
        comm_domain: Optional[str] = None,
    ) -> float:
        if self._cc_backend is not None:
            return float(
                self._cc_backend.predict_allreduce(
                    data_size_bytes=data_size_bytes,
                    num_devices=num_devices,
                    cluster_type=cluster_type,
                    comm_domain=comm_domain,
                )
            )
        return self._fallback_comm_ms(data_size_bytes, num_devices)

    def predict_allgather_time(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: ClusterType,
        comm_domain: Optional[str] = None,
    ) -> float:
        if self._cc_backend is not None:
            return float(
                self._cc_backend.predict_allgather(
                    data_size_bytes=data_size_bytes,
                    num_devices=num_devices,
                    cluster_type=cluster_type,
                    comm_domain=comm_domain,
                )
            )
        return self._fallback_comm_ms(data_size_bytes, num_devices)

    def predict_alltoall_time(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: ClusterType,
        comm_domain: Optional[str] = None,
    ) -> float:
        if self._cc_backend is not None:
            return float(
                self._cc_backend.predict_all_to_all(
                    data_size_bytes=data_size_bytes,
                    num_devices=num_devices,
                    cluster_type=cluster_type,
                    comm_domain=comm_domain,
                )
            )
        return self._fallback_comm_ms(data_size_bytes, num_devices)

    def predict_p2p_time(
        self,
        data_size_bytes: int,
        cluster_type: ClusterType,
        comm_domain: Optional[str] = None,
    ) -> float:
        if self._cc_backend is not None:
            return float(
                self._cc_backend.predict_send_recv(
                    data_size_bytes=data_size_bytes,
                    cluster_type=cluster_type,
                    comm_domain=comm_domain,
                )
            )
        return self._fallback_comm_ms(data_size_bytes, 2)

    def predict_monolithic_decode_shared_domain_lane_moe_times_ms(
        self,
        batch: Batch,
        layer_id: int,
    ) -> Dict[int, float]:
        """Per-EP-lane post-attention MoE compute time for monolithic decode.

        Uses the balanced routing assumption: every EP lane pays the same
        per-lane MoE compute (norm + gating + shuffling + grouped GEMM +
        shared expert), which the decode shared-domain sync uses to model
        readiness skew.
        """
        lane_count = max(1, int(self._replica_config.moe_expert_parallel_size))
        moe_time = self.predict_moe_layer_time(
            batch, layer_id, ClusterType.MONOLITHIC
        )
        lane_time_ms = (
            moe_time.mlp_norm_time
            + moe_time.moe_gating_linear_time
            + moe_time.moe_gating_routing_topk_time
            + moe_time.moe_shuffling_time
            + moe_time.moe_grouped_gemm_time
            + moe_time.share_expert_up_proj_time
            + moe_time.share_expert_act_time
            + moe_time.share_expert_down_proj_time
        )
        return {lane_id: lane_time_ms for lane_id in range(lane_count)}

    # ------------------------------------------------------------------
    # Unused legacy abstract methods (kept for BaseExecutionTimePredictor).
    # ------------------------------------------------------------------

    def _get_attention_layer_pre_proj_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_attention_layer_post_proj_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_attention_rope_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_attention_kv_cache_save_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_attention_decode_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_attention_prefill_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_mlp_layer_up_proj_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_mlp_layer_down_proj_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_mlp_layer_act_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_tensor_parallel_communication_time(self, batch: Batch) -> float:
        return 0.0

    def _get_pipeline_parallel_communication_time(self, batch: Batch) -> float:
        return 0.0

    def _get_schedule_time(self, batch: Batch) -> float:
        return self._cpu_overhead_ms

    def _get_sampler_e2e_time(self, batch: Batch) -> float:
        return self._cpu_overhead_ms

    def _get_prepare_inputs_e2e_time(self, batch: Batch) -> float:
        return self._cpu_overhead_ms

    def _get_process_model_outputs_time(self, batch: Batch) -> float:
        return self._cpu_overhead_ms

    def _get_ray_comm_time(self, batch: Batch) -> float:
        return self._cpu_overhead_ms

    def _get_mlp_norm_layer_act_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_attn_norm_layer_act_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _get_add_layer_act_execution_time(self, batch: Batch) -> float:
        return 0.0

    def _initialize_normal_mode(self) -> None:
        """Theoretical mode needs no training/cache initialization."""

    def _initialize_dummy_mode(self) -> None:
        """Theoretical mode ignores dummy mode; roofline is always computed."""
