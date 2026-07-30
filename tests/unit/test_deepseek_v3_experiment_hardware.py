from frontier.config.config import ReplicaConfig
from frontier.config.device_sku_config import BaseDeviceSKUConfig
from frontier.config.model_config import BaseModelConfig
from frontier.config.node_sku_config import BaseNodeSKUConfig
from frontier.config.multi_tier_storage_config import MultiTierStorageConfig
from frontier.kv_cache.multi_tier_storage import SSDTier
from frontier.kv_cache.multi_tier_storage.ssd_tier import StripedSSDTier
from scripts.deepseek_v3_ssd_gc_experiment import scenarios


def test_deepseek_v3_config_loads_as_fp8_mla_moe() -> None:
    model = BaseModelConfig.create_from_name("deepseek-v3")

    assert model.is_moe is True
    assert model.use_mla is True
    assert model.num_layers == 61
    assert model.num_experts == 256
    assert model.num_experts_per_tok == 8
    assert model.get_num_moe_layers() == 58
    assert model.share_expert_dim == 2048
    assert model.get_model_architecture_profile().profile_id == "deepseek_v3"
    assert model.quantization_config.quant_method == "fp8"
    assert model.quantization_config.is_checkpoint_fp8_serialized is True


def test_storage_scenarios_form_complete_three_factor_cube() -> None:
    profiles = scenarios()
    assert len(profiles) == 8
    combinations = {
        (
            "A" if profile.read_gbps_per_gpu == 20.0 else "B",
            profile.gds,
            (
                "A"
                if (
                    profile.gc_trigger_write_gb,
                    profile.gc_mu_ms,
                    profile.gc_sigma,
                )
                == (4.0, 1.0, 0.5)
                else "B"
            ),
        )
        for profile in profiles.values()
    }
    assert len(combinations) == 8


def test_theoretical_288g_device_and_node_metadata() -> None:
    device = BaseDeviceSKUConfig.create_from_type_string("theoretical_288g")
    node = BaseNodeSKUConfig.create_from_type_string("theoretical_8gpu")

    assert device.total_memory_gb == 288
    assert device.fp16_tflops == 945
    assert device.fp8_matmul_tflops == 1890
    assert device.hbm_bandwidth_gbps == 8000
    assert device.host_link_bandwidth_gbps == 56
    assert device.io_lane_rate_gbps == 112
    assert device.io_num_lanes == 60
    assert node.num_devices_per_node == 8
    assert node.gpu_peer_link_bandwidth_gbps == 56
    assert node.inter_node_injection_bandwidth_gbps == 56
    assert str(node.device_sku_type) == "theoretical_288g"


def test_deepseek_v3_shared_domain_uses_all_64_gpus() -> None:
    replica = ReplicaConfig(
        model_name="deepseek-v3",
        device="theoretical_288g",
        network_device="theoretical_8gpu",
        num_pipeline_stages=1,
        attn_tensor_parallel_size=8,
        attn_data_parallel_size=8,
        moe_tensor_parallel_size=1,
        moe_expert_parallel_size=64,
    )

    assert replica.world_size == 64
    assert replica.local_expert_num == 4


def test_deepseek_vllm_tp_dp_factorizations_derive_ep64() -> None:
    for tp, dp in (
        (1, 64),
        (2, 32),
        (4, 16),
        (8, 8),
    ):
        ep = tp * dp
        replica = ReplicaConfig(
            model_name="deepseek-v3",
            device="theoretical_288g",
            network_device="theoretical_8gpu",
            num_pipeline_stages=1,
            attn_tensor_parallel_size=tp,
            attn_data_parallel_size=dp,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=ep,
            total_expert_num=256,
            router_topk=8,
        )
        assert replica.world_size == 64
        assert replica.local_expert_num == 4


def test_multi_tier_kv_dtype_is_explicit_and_validated() -> None:
    assert MultiTierStorageConfig().kv_cache_dtype_size_bytes == 2
    assert (
        MultiTierStorageConfig(kv_cache_dtype_size_bytes=1)
        .kv_cache_dtype_size_bytes
        == 1
    )


def test_gc_absolute_write_interval_is_available_for_large_ssds() -> None:
    config = MultiTierStorageConfig(gc_trigger_write_gb=4.0)
    assert config.gc_trigger_write_gb == 4.0


def test_gc_recurs_per_write_interval_not_after_every_later_write() -> None:
    tier = SSDTier(
        capacity_blocks=100,
        bytes_per_block=1024,
        enable_gc=True,
        gc_trigger_write_bytes=4096,
        gc_lognormal_mu=0.0,
        gc_lognormal_sigma=0.0,
    )

    first_fire = tier.record_write(0.0, 4096)
    assert len(first_fire) == 2
    tier.on_gc_end(first_fire[1].time)

    assert tier.record_write(0.01, 1024) == []
    second_fire = tier.record_write(0.02, 3072)
    assert len(second_fire) == 2


def test_striped_ssd_waits_for_slowest_independent_drive() -> None:
    tier = StripedSSDTier(
        num_drives=2,
        shards_per_drive=2,
        capacity_blocks=100,
        bytes_per_block=1024,
        enable_gc=True,
        gc_trigger_write_bytes=4096,
        gc_lognormal_mu=0.0,
        gc_lognormal_sigma=0.0,
    )
    assert len(tier.drives) == 2
    assert tier.drives[0].bytes_per_block == 2048
    assert tier.drives[0].gc_write_counter != tier.drives[1].gc_write_counter
    # Put only drive 0 into a deterministic 1 ms GC window.
    gc_events = tier.drives[0].record_write(0.0, 4096)
    enqueued, end_time, _ = tier.plan_io(
        0.0, 1.0, lambda time: ("logical_end", time)
    )
    assert enqueued is True
    assert end_time is None

    released = tier.drives[0].on_gc_end(gc_events[1].time)
    assert released == [("logical_end", 1.001)]


def test_physical_ssd_media_queue_is_serialized_when_enabled() -> None:
    tier = SSDTier(
        capacity_blocks=100,
        bytes_per_block=1024,
        serialize_io=True,
    )
    assert tier.plan_io(0.0, 1.0, lambda _: None)[1] == 1.0
    assert tier.plan_io(0.2, 1.0, lambda _: None)[1] == 2.0


def test_dp_id_routes_to_node_local_ssd_group() -> None:
    tier = StripedSSDTier(
        num_drives=8,
        drives_per_group=4,
        shards_per_drive=2,
        capacity_blocks=100,
        bytes_per_block=1024,
        enable_gc=True,
        gc_trigger_write_bytes=1_000_000,
    )
    tier.store_blocks([123], dp_id=0)

    assert tier.contains(123, dp_id=0)
    assert not tier.contains(123, dp_id=1)
    assert all(d.contains(123) for d in tier.drives[:4])
    assert all(not d.contains(123) for d in tier.drives[4:])

    # A GC-busy disk on node/DP 0 must not delay node/DP 1.
    tier.drives[0]._gc_busy = True
    enqueued_0, _, _ = tier.plan_io(0.0, 1.0, lambda _: None, dp_id=0)
    enqueued_1, end_1, _ = tier.plan_io(
        0.0, 1.0, lambda _: None, dp_id=1
    )
    assert enqueued_0 is True
    assert enqueued_1 is False
    assert end_1 == 1.0
