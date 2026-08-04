"""DeepSeek-V3 single-engine 8x8 multi-node layout and EP semantics."""

from __future__ import annotations

from frontier.config import MetricsConfig, ReplicaConfig, SarathiSchedulerConfig
from frontier.config.config import TheoreticalExecutionTimePredictorConfig
from frontier.config.parallel_semantics import (
    build_collective_sim_physical_topology,
    resolve_frontier_parallelism_mapping,
    validate_frontier_shared_parallel_domains,
)
from frontier.execution_time_predictor.execution_time_predictor_registry import (
    ExecutionTimePredictorRegistry,
)
from frontier.types import ClusterType


def test_vllm_ep_size_equals_tp_times_dp_mapping() -> None:
    mapping = resolve_frontier_parallelism_mapping(
        model_profile="moe",
        tensor_parallel_size=8,
        data_parallel_size=8,
        enable_expert_parallel=True,
    )
    assert mapping.cluster_num_replicas == 1
    assert mapping.attn_tensor_parallel_size == 8
    assert mapping.attn_data_parallel_size == 8
    assert mapping.moe_tensor_parallel_size == 1
    assert mapping.moe_expert_parallel_size == 64
    validate_frontier_shared_parallel_domains(mapping)


def test_physical_topology_8_servers_x_8_gpus() -> None:
    topology = build_collective_sim_physical_topology(
        cluster_total_devices=64,
        num_devices_per_node=8,
    )
    assert topology.servers == 8
    assert topology.gpus_per_server == 8


def test_single_engine_64_npu_replica_world_size() -> None:
    replica_config = ReplicaConfig(
        model_name="deepseek-v3",
        device="ascend_950pr",
        network_device="ascend_950pr_lingqu",
        num_pipeline_stages=1,
        attn_tensor_parallel_size=8,
        attn_data_parallel_size=8,
        moe_tensor_parallel_size=1,
        moe_expert_parallel_size=64,
    )
    assert replica_config.world_size == 64
    assert replica_config.local_expert_num == 4


def test_monolithic_decode_shared_domain_lane_times() -> None:
    from types import SimpleNamespace

    predictor = ExecutionTimePredictorRegistry.get(
        "theoretical",
        TheoreticalExecutionTimePredictorConfig(),
        ReplicaConfig(
            model_name="deepseek-v3",
            device="ascend_950pr",
            network_device="ascend_950pr_lingqu",
            num_pipeline_stages=1,
            attn_tensor_parallel_size=8,
            attn_data_parallel_size=8,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=64,
        ),
        SarathiSchedulerConfig(),
        MetricsConfig(),
    )
    batch = SimpleNamespace(
        id=0,
        size=1,
        num_tokens=4,
        total_num_tokens=4,
        num_prefill_tokens=0,
        num_decode_tokens=4,
        is_moe=True,
    )
    lane_times = predictor.predict_monolithic_decode_shared_domain_lane_moe_times_ms(
        batch, layer_id=3
    )
    assert len(lane_times) == 64
    assert all(value > 0.0 for value in lane_times.values())
