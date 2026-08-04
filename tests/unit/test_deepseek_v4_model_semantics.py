"""DeepSeek-V4-Pro / Kimi-K3 config semantics and roofline smoke tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.attention.ops import AttentionMemoryLayout
from frontier.config import (
    MetricsConfig,
    ReplicaConfig,
    SarathiSchedulerConfig,
)
from frontier.config.config import TheoreticalExecutionTimePredictorConfig
from frontier.config.device_sku_config import Ascend950PRDeviceSKUConfig
from frontier.config.model_config import BaseModelConfig
from frontier.execution_time_predictor.execution_time_predictor_registry import (
    ExecutionTimePredictorRegistry,
)
from frontier.scheduler.utils.memory_planner import MemoryPlanner
from frontier.types import ClusterType


def _v4_replica_config() -> ReplicaConfig:
    return ReplicaConfig(
        model_name="deepseek-ai/DeepSeek-V4-Pro",
        device="ascend_950pr",
        network_device="ascend_950pr_lingqu",
        num_pipeline_stages=1,
        attn_tensor_parallel_size=8,
        attn_data_parallel_size=1,
        moe_tensor_parallel_size=1,
        moe_expert_parallel_size=64,
    )


def _k3_replica_config() -> ReplicaConfig:
    return ReplicaConfig(
        model_name="moonshotai/Kimi-K3",
        device="ascend_950pr",
        network_device="ascend_950pr_lingqu",
        num_pipeline_stages=1,
        attn_tensor_parallel_size=8,
        attn_data_parallel_size=16,
        moe_tensor_parallel_size=1,
        moe_expert_parallel_size=128,
    )


def _batch(total_tokens: int = 128, prefill: int = 128, decode: int = 0):
    return SimpleNamespace(
        id=0,
        size=4,
        num_tokens=total_tokens,
        total_num_tokens=total_tokens,
        num_prefill_tokens=prefill,
        num_decode_tokens=decode,
        is_moe=True,
    )


def _predictor():
    return ExecutionTimePredictorRegistry.get(
        "theoretical",
        TheoreticalExecutionTimePredictorConfig(),
        _v4_replica_config(),
        SarathiSchedulerConfig(),
        MetricsConfig(),
    )


def _load_v4() -> BaseModelConfig:
    return BaseModelConfig.create_from_name("deepseek-ai/DeepSeek-V4-Pro")


def test_ascend_950pr_has_fp4_peak() -> None:
    sku = Ascend950PRDeviceSKUConfig()
    assert sku.fp16_tflops == 500
    assert sku.fp8_tflops == 1000
    assert sku.fp4_tflops == 2000
    assert sku.hbm_bandwidth_gbps == 1600.0


def test_deepseek_v4_config_loads_from_official_json() -> None:
    model = _load_v4()
    assert model.model_type == "deepseek_v4"
    assert model.is_moe
    assert model.num_experts == 384
    assert model.num_experts_per_tok == 6
    assert model.embedding_dim == 7168
    assert model.num_q_heads == 128
    assert model.num_layers == 61
    assert model.get_head_dim() == 512
    assert model.q_lora_rank == 1536
    assert model.o_lora_rank == 1024
    assert model.o_groups == 16
    assert model.hc_mult == 4
    assert model.index_topk == 1024
    assert model.sliding_window == 128
    assert model.expert_dtype == "fp4"


def test_deepseek_v4_compress_ratios_layer_table() -> None:
    model = _load_v4()
    assert len(model.compress_ratios) == 61
    assert model.compress_ratios[:3] == [128, 128, 4]
    assert model.compress_ratios[-1] == 4
    counts = model.get_v4_layer_type_counts()
    assert counts == {"swa_only": 0, "c4": 30, "c128": 31}
    assert model.get_v4_layer_type(0) == "c128"
    assert model.get_v4_layer_type(2) == "c4"
    assert model.get_v4_layer_type(60) == "c4"


def test_deepseek_v4_kv_cache_bytes_per_block() -> None:
    model = _load_v4()
    block_size = 128
    assert model.get_v4_kv_cache_bytes_per_block(0, block_size) == 75_336.0
    assert model.get_v4_kv_cache_bytes_per_block(2, block_size) == 93_440.0
    assert model.get_v4_kv_cache_bytes_per_block(60, block_size) == 93_440.0
    total = sum(
        model.get_v4_kv_cache_bytes_per_block(layer_id, block_size)
        for layer_id in range(model.num_layers)
    )
    assert total == 5_138_616.0


def test_deepseek_v4_attention_binding_and_profile() -> None:
    model = _load_v4()
    family = model.get_attention_family()
    assert family.family_id == "sparse_mla_v4_attention"
    assert family.memory_layout is AttentionMemoryLayout.SPARSE_MLA_V4
    assert model.get_runtime_num_kv_heads() == 1
    assert model.get_runtime_head_size() == 512
    profile = model.get_model_architecture_profile()
    assert profile.profile_id == "deepseek_v4"


def test_deepseek_v4_theoretical_predictor_smoke() -> None:
    predictor = _predictor()
    batch = _batch(prefill=128)

    c4_attn = predictor.predict_attention_layer_time(
        batch, layer_id=2, cluster_type=ClusterType.MONOLITHIC
    )
    assert c4_attn.attn_v4_mhc_time > 0.0
    assert c4_attn.attn_v4_indexer_time > 0.0
    assert c4_attn.attn_v4_compressor_time > 0.0
    assert c4_attn.attn_v4_swa_kv_cache_save_time > 0.0
    assert c4_attn.attn_v4_compressed_kv_cache_save_time > 0.0
    assert c4_attn.attn_v4_prefill_time > 0.0
    assert c4_attn.attn_v4_o_proj_time > 0.0

    c128_attn = predictor.predict_attention_layer_time(
        batch, layer_id=0, cluster_type=ClusterType.MONOLITHIC
    )
    assert c128_attn.attn_v4_indexer_time == 0.0
    assert c128_attn.attn_v4_compressor_time > 0.0
    assert c128_attn.attn_v4_prefill_time > 0.0

    c4_tail_attn = predictor.predict_attention_layer_time(
        batch, layer_id=60, cluster_type=ClusterType.MONOLITHIC
    )
    assert c4_tail_attn.attn_v4_indexer_time > 0.0
    assert c4_tail_attn.attn_v4_compressor_time > 0.0
    assert c4_tail_attn.attn_v4_compressed_kv_cache_save_time > 0.0

    et = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=3
    )
    assert et.attention_time_component.attn_v4_prefill_time > 0.0
    assert et.moe_or_mlp_time_component.moe_grouped_gemm_time > 0.0
    assert et.model_time > 0.0


def test_deepseek_v4_memory_planner_heterogeneous_block_bytes() -> None:
    model = _load_v4()
    replica = SimpleNamespace(
        num_layers=model.num_layers,
        max_request_tokens=128,
        total_memory_gb=128,
        memory_margin_fraction=0.1,
        kv_heads_per_tensor_parallel_worker=1,
        attention_head_dim=512,
    )
    planner = MemoryPlanner(
        _v4_replica_config(), replica, ClusterType.MONOLITHIC
    )
    assert planner.get_kv_cache_bytes_per_block(128) == 5_138_616
    average_layer_bytes = planner._get_kv_cache_memory_per_layer_per_block(128)
    assert average_layer_bytes == 5_138_616 // 61
    assert abs(average_layer_bytes * 61 - 5_138_616) < 61


def test_kimi_k3_config_loads_from_official_json() -> None:
    model = BaseModelConfig.create_from_name("moonshotai/Kimi-K3")
    assert model.model_type == "kimi_k3"
    assert model.is_moe
    assert model.num_layers == 93
    assert model.embedding_dim == 7168
    assert model.num_q_heads == 96
    assert model.num_experts == 896
    assert model.num_experts_per_tok == 16
    assert model.routed_expert_hidden_size == 3584
    assert model.num_shared_experts == 2
    assert model.share_expert_dim == 3072 * 2
    assert model.attn_res_block_size == 12
    assert model.kv_lora_rank == 512
    assert model.qk_nope_head_dim == 128
    assert model.mla_use_nope
    assert model.mla_use_output_gate
    assert model.quantization_config is not None
    assert model.quantization_config.quant_method == "mxfp4"
    assert model.linear_attn_config is not None
    kda_layers = model.linear_attn_config["kda_layers"]
    full_attn_layers = model.linear_attn_config["full_attn_layers"]
    assert len(kda_layers) == 69
    assert len(full_attn_layers) == 24
    assert len(set(kda_layers).union(full_attn_layers)) == 93
    assert model.get_num_moe_layers() == 92  # first_k_dense_replace=1


def test_kimi_k3_attention_binding_and_profile() -> None:
    model = BaseModelConfig.create_from_name("moonshotai/Kimi-K3")
    family = model.get_attention_family()
    assert family.family_id == "kimi_k3_hybrid_attention"
    assert family.memory_layout is AttentionMemoryLayout.KDA_STATE
    profile = model.get_model_architecture_profile()
    assert profile.profile_id == "kimi_k3"


def test_kimi_k3_kda_state_bytes_formula() -> None:
    model = BaseModelConfig.create_from_name("moonshotai/Kimi-K3")
    heads = 96
    head_dim = 128
    conv_kernel = 4
    recurrent = heads * head_dim * head_dim * 2
    conv = 3 * heads * head_dim * (conv_kernel - 1) * 2
    assert recurrent == 3_145_728
    assert conv == 221_184
    assert recurrent + conv == 3_366_912
    per_rank = (
        (heads // 8) * head_dim * head_dim + (3 * heads * head_dim // 8) * 3
    ) * 2
    assert per_rank == 420_864


def test_kimi_k3_theoretical_predictor_smoke() -> None:
    predictor = ExecutionTimePredictorRegistry.get(
        "theoretical",
        TheoreticalExecutionTimePredictorConfig(),
        _k3_replica_config(),
        SarathiSchedulerConfig(),
        MetricsConfig(),
    )
    batch = _batch(prefill=128)

    kda_attn = predictor.predict_attention_layer_time(
        batch, layer_id=0, cluster_type=ClusterType.MONOLITHIC
    )
    assert kda_attn.attn_kda_proj_time > 0.0
    assert kda_attn.attn_kda_conv_time > 0.0
    assert kda_attn.attn_kda_gate_time > 0.0
    assert kda_attn.attn_kda_prefill_time > 0.0
    assert kda_attn.attn_kda_state_save_time > 0.0
    assert kda_attn.attn_kda_o_proj_time > 0.0
    assert kda_attn.attn_mla_prefill_time == 0.0

    mla_attn = predictor.predict_attention_layer_time(
        batch, layer_id=3, cluster_type=ClusterType.MONOLITHIC
    )
    assert mla_attn.attn_mla_prefill_time > 0.0
    assert mla_attn.attn_kda_prefill_time == 0.0
    # NoPE MLA: the latent cache excludes the RoPE dimension.
    assert mla_attn.attn_mla_kv_cache_save_time > 0.0

    et = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=0
    )
    assert et.attention_time_component.attn_kda_prefill_time > 0.0
    assert et.model_time > 0.0

    moe_et = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=1
    )
    assert moe_et.moe_or_mlp_time_component.moe_grouped_gemm_time > 0.0
    assert moe_et.model_time > 0.0


def test_kimi_k3_memory_planner_state_and_mla_block_bytes() -> None:
    model = BaseModelConfig.create_from_name("moonshotai/Kimi-K3")
    replica = SimpleNamespace(
        num_layers=model.num_layers,
        max_request_tokens=128,
        total_memory_gb=128,
        memory_margin_fraction=0.1,
        kv_heads_per_tensor_parallel_worker=1,
        attention_head_dim=128,
    )
    planner = MemoryPlanner(
        _k3_replica_config(), replica, ClusterType.MONOLITHIC
    )
    kda_state_bytes = planner._get_kimi_k3_kda_state_bytes()
    assert kda_state_bytes == 420_864 * 69
    mla_block_bytes = planner._get_kimi_k3_mla_bytes_per_block(128)
    assert mla_block_bytes == 2 * 512 * 128 * 24
    total = planner.get_kv_cache_bytes_per_block(128)
    assert total == mla_block_bytes + kda_state_bytes
    assert planner._get_kv_cache_memory_per_layer_per_block(128) == total // 93
