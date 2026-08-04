"""Ascend 950PR device/node SKU registration and replica wiring."""

from __future__ import annotations

from frontier.config import ReplicaConfig
from frontier.config.device_sku_config import BaseDeviceSKUConfig
from frontier.config.node_sku_config import BaseNodeSKUConfig


def test_ascend_950pr_device_sku_registered() -> None:
    device = BaseDeviceSKUConfig.create_from_type_string("ascend_950pr")

    assert device.fp16_tflops == 500
    assert device.fp8_tflops == 1000
    assert device.total_memory_gb == 128
    assert device.hbm_bandwidth_gbps == 1600.0


def test_ascend_950pr_node_sku_registered() -> None:
    node = BaseNodeSKUConfig.create_from_type_string("ascend_950pr_lingqu")

    assert node.num_devices_per_node == 8


def test_replica_config_accepts_ascend_950pr() -> None:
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

    assert replica_config.device_config.fp8_tflops == 1000
    assert replica_config.device_config.hbm_bandwidth_gbps == 1600.0
    assert replica_config.node_config.num_devices_per_node == 8
    assert replica_config.world_size == 64
    assert replica_config.local_expert_num == 4
