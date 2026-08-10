"""Theoretical (roofline) execution-time predictor tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.config import (
    BaseExecutionTimePredictorConfig,
    MetricsConfig,
    ReplicaConfig,
    SarathiSchedulerConfig,
)
from frontier.config.config import TheoreticalExecutionTimePredictorConfig
from frontier.execution_time_predictor.execution_time_predictor_registry import (
    ExecutionTimePredictorRegistry,
)
from frontier.execution_time_predictor.theoretical_execution_time_predictor import (
    TheoreticalExecutionTimePredictor,
)
from frontier.types import ClusterType, ExecutionTimePredictorType


def _replica_config() -> ReplicaConfig:
    return ReplicaConfig(
        model_name="deepseek-v3",
        device="ascend_950pr",
        network_device="ascend_950pr_lingqu",
        num_pipeline_stages=1,
        attn_tensor_parallel_size=8,
        attn_data_parallel_size=8,
        moe_tensor_parallel_size=1,
        moe_expert_parallel_size=64,
    )


def _batch(total_tokens: int = 64, prefill: int = 64, decode: int = 0):
    return SimpleNamespace(
        id=0,
        size=4,
        num_tokens=total_tokens,
        total_num_tokens=total_tokens,
        num_prefill_tokens=prefill,
        num_decode_tokens=decode,
        is_moe=True,
    )


def _predictor(config: TheoreticalExecutionTimePredictorConfig | None = None):
    return ExecutionTimePredictorRegistry.get(
        "theoretical",
        config or TheoreticalExecutionTimePredictorConfig(),
        _replica_config(),
        SarathiSchedulerConfig(),
        MetricsConfig(),
    )


def test_theoretical_predictor_type_registered() -> None:
    config = BaseExecutionTimePredictorConfig.create_from_type(
        ExecutionTimePredictorType.THEORETICAL
    )
    assert isinstance(config, TheoreticalExecutionTimePredictorConfig)
    assert config.compute_efficiency == 0.35
    assert config.bandwidth_efficiency == 0.7
    assert config.precision == "fp8"


def test_theoretical_predictor_requires_theoretical_device() -> None:
    replica = ReplicaConfig(
        model_name="deepseek-v3",
        device="a100",
        network_device="a100_pairwise_nvlink",
        num_pipeline_stages=1,
        attn_tensor_parallel_size=8,
        attn_data_parallel_size=8,
        moe_tensor_parallel_size=1,
        moe_expert_parallel_size=64,
    )
    with pytest.raises(ValueError, match="requires a device SKU with"):
        ExecutionTimePredictorRegistry.get(
            "theoretical",
            TheoreticalExecutionTimePredictorConfig(),
            replica,
            SarathiSchedulerConfig(),
            MetricsConfig(),
        )


def test_moe_layer_roofline_times() -> None:
    predictor = _predictor()
    batch = _batch()

    et = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=3
    )
    moe = et.moe_or_mlp_time_component
    attn = et.attention_time_component

    from frontier.entities.time_components import MoETime

    assert isinstance(moe, MoETime)
    assert moe.moe_grouped_gemm_time > 0.0
    assert moe.moe_gating_linear_time > 0.0
    assert moe.moe_gating_routing_topk_time > 0.0
    assert moe.moe_shuffling_time > 0.0
    assert moe.share_expert_up_proj_time > 0.0
    assert attn.attn_mla_prefill_time > 0.0
    assert attn.attn_mla_prefill_kv_up_proj_time > 0.0
    assert attn.attn_mla_kv_cache_save_time > 0.0
    assert et.model_time > 0.0


def test_fp8_vs_bf16_ratio_about_two() -> None:
    fp8 = _predictor(TheoreticalExecutionTimePredictorConfig(precision="fp8"))
    bf16 = _predictor(TheoreticalExecutionTimePredictorConfig(precision="bf16"))
    batch = _batch()

    et_fp8 = fp8.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=3
    )
    et_bf16 = bf16.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=3
    )
    ratio = et_bf16.model_time / max(et_fp8.model_time, 1e-9)
    assert 1.5 < ratio < 2.5


def test_dense_layer_uses_mlp_component() -> None:
    predictor = _predictor()
    batch = _batch()

    et = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=0
    )
    mlp = et.moe_or_mlp_time_component
    from frontier.entities.time_components import MLPTime

    assert isinstance(mlp, MLPTime)
    assert mlp.mlp_layer_up_proj_execution_time > 0.0
    assert mlp.mlp_layer_down_proj_execution_time > 0.0


def test_multi_layer_aggregate_counts_dense_and_moe() -> None:
    predictor = _predictor()
    batch = _batch()

    per_layer_total = 0.0
    for layer_id in (0, 1, 2, 3):
        et = predictor.predict_stage_execution_time(
            batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=layer_id
        )
        per_layer_total += et.model_time

    aggregate = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=4, layer_id=0
    )
    # Aggregate model_time must include both dense and MoE FFN time.
    assert aggregate.model_time > 0.0
    assert abs(aggregate.model_time - per_layer_total) < 1e-9 * max(
        per_layer_total, 1.0
    )


def test_communication_fallback_without_cc_backend() -> None:
    predictor = _predictor()
    allreduce_ms = predictor.predict_allreduce_time(
        data_size_bytes=64 * 7168 * 2,
        num_devices=8,
        cluster_type=ClusterType.MONOLITHIC,
        comm_domain="TP",
    )
    alltoall_ms = predictor.predict_alltoall_time(
        data_size_bytes=64 * 7168 * 2,
        num_devices=64,
        cluster_type=ClusterType.MONOLITHIC,
        comm_domain="EP",
    )
    assert allreduce_ms > 0.0
    assert alltoall_ms > 0.0


def test_memory_planner_fp8_parameter_accounting() -> None:
    from types import SimpleNamespace as NS

    from frontier.scheduler.utils.memory_planner import MemoryPlanner

    replica_config = _replica_config()
    fake_replica = NS(
        memory_margin_fraction=0.1,
        total_memory_gb=128,
        max_request_tokens=4096,
        kv_heads_per_tensor_parallel_worker=16,
        attention_head_dim=576,
        num_layers=61,
    )
    planner = MemoryPlanner(
        replica_config=replica_config,
        replica=fake_replica,
        cluster_type=ClusterType.MONOLITHIC,
    )
    assert planner._get_param_bytes_per_element() == 1.0  # FP8 weights
    assert planner._get_kv_cache_dtype_size_bytes() == 2.0  # BF16 KV default

    dense_config = ReplicaConfig(model_name="meta-llama/Llama-2-tiny", device="a100")
    dense_planner = MemoryPlanner(
        replica_config=dense_config,
        replica=fake_replica,
        cluster_type=ClusterType.MONOLITHIC,
    )
    assert dense_planner._get_param_bytes_per_element() == 2.0


def test_v4_sparse_attention_prefill_scales_linearly_with_tokens() -> None:
    """V4 sparse-MLA prefill must be O(T) (SWA window + topk read set),
    not O(T^2): 4x tokens -> ~4x attention time."""
    model = SimpleNamespace(
        embedding_dim=7168,
        num_q_heads=16,
        sliding_window=128,
        index_topk=1024,
        index_n_heads=8,
        index_head_dim=128,
        q_lora_rank=1536,
        o_lora_rank=512,
        o_groups=8,
        hc_mult=4,
        get_head_dim=lambda: 128,
        get_compress_ratio=lambda layer_id: 4 if layer_id % 2 == 0 else 128,
        get_v4_layer_type=lambda layer_id: (
            "c4" if layer_id % 2 == 0 else "c128"
        ),
        get_attention_family=lambda: SimpleNamespace(
            family_id="sparse_mla_v4_attention"
        ),
    )
    predictor = object.__new__(TheoreticalExecutionTimePredictor)
    predictor._model_config = model
    predictor._replica_config = SimpleNamespace(
        attn_tensor_parallel_size=8
    )
    predictor._gemm_tflops = 1000.0
    predictor._attn_tflops = 500.0
    predictor._compute_efficiency = 0.35
    predictor._hbm_bandwidth_gbps = 1600.0
    predictor._bandwidth_efficiency = 0.7
    predictor._bytes_per_elem = 1.0
    predictor._attn_bytes_per_elem = 2.0
    predictor._kv_cache_dtype_bytes = 2.0

    def time_for(tokens: int) -> float:
        batch = SimpleNamespace(
            num_prefill_tokens=tokens,
            num_decode_tokens=0,
            num_tokens=tokens,
            total_num_tokens=tokens,
        )
        result = predictor.predict_attention_layer_time(
            batch, 0, ClusterType.MONOLITHIC
        )
        return float(result.attn_v4_prefill_time)

    t_small = time_for(4096)
    t_large = time_for(16384)
    assert t_small > 0
    assert 3.0 < t_large / t_small < 5.0
