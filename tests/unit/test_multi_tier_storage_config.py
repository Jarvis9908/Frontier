#!/usr/bin/env python3
"""Phase 0 tests: MultiTierStorageConfig schema & validation.

Covers the configuration layer only (no simulation runtime). These are the I1
"deterministic correctness" layer checks for phase 0:
  - default instance keeps the deterministic baseline (enable_gc=False).
  - validators reject illegal topology <-> capacity / GC-prereq combinations.
  - non-negative / range checks on capacity, bandwidth, GC params.
  - GC service policy membership.

Runtime/integration regression (byte-level equivalence with single-tier GPU KV cache
when enable_gc=False) lives in test_multi_tier_storage_release_regression.py.
"""
from __future__ import annotations

import pytest

from frontier.config.multi_tier_storage_config import (
    MultiTierStorageConfig,
    MultiTierTopology,
)


def test_default_instance_is_deterministic_baseline() -> None:
    c = MultiTierStorageConfig()
    assert c.topology == MultiTierTopology.HBM_DRAM_SSD
    assert c.enable_gc is False
    assert c.gds_enabled is False
    assert c.offload_prompt_only is True
    assert c.blocks_per_chunk == 1
    assert c.dram_capacity_gb == 0.0
    assert c.ssd_capacity_gb == 0.0
    # All phase 3/5 mitigation toggles default off (phase 0-2 baseline).
    assert not (c.enable_async_load
                or c.enable_store_deferred or c.enable_layerwise_load)


def test_default_instances_are_equal() -> None:
    """Default instances compare equal — prerequisite for future release-guard checks."""
    assert MultiTierStorageConfig() == MultiTierStorageConfig()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"topology": "xyz"}, "topology"),
        ({"topology": MultiTierTopology.HBM_SSD, "dram_capacity_gb": 1.0}, "hbm_ssd"),
        ({"enable_gc": True, "ssd_capacity_gb": 0.0}, "enable_gc"),
        ({"dram_capacity_gb": -1.0}, "dram_capacity_gb"),
        ({"ssd_capacity_gb": -2.0}, "ssd_capacity_gb"),
        ({"dram_to_ssd_write_bandwidth_gbps": -1.0}, "dram_to_ssd_write_bandwidth_gbps"),
        ({"dram_to_ssd_read_bandwidth_gbps": -1.0}, "dram_to_ssd_read_bandwidth_gbps"),
        ({"ssd_direct_bandwidth_gbps": -1.0}, "ssd_direct_bandwidth_gbps"),
        ({"blocks_per_chunk": -1}, "blocks_per_chunk"),
        ({"disk_io_parallelism": 0}, "disk_io_parallelism"),
        ({"gc_op_factor": -0.5}, "gc_op_factor"),
        ({"gc_lognormal_sigma": -1.0}, "gc_lognormal_sigma"),
        ({"gc_degraded_bandwidth_ratio": 1.5}, "gc_degraded_bandwidth_ratio"),
        ({"gc_service_policy_type": "nope"}, "gc_service_policy_type"),
    ],
)
def test_invalid_config_raises(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MultiTierStorageConfig(**kwargs)


def test_gc_random_seed_optional_non_negative() -> None:
    MultiTierStorageConfig(gc_random_seed=None)      # ok: None
    MultiTierStorageConfig(gc_random_seed=42)        # ok: positive seed
    with pytest.raises(ValueError, match="gc_random_seed"):
        MultiTierStorageConfig(gc_random_seed=-1)    # negative rejected


@pytest.mark.parametrize("topology", MultiTierTopology.ALL)
def test_valid_topologies(topology: str) -> None:
    # hbm_ssd requires dram_capacity_gb == 0; hbm_dram_ssd allows any.
    c = MultiTierStorageConfig(topology=topology)
    assert c.topology == topology


@pytest.mark.parametrize("policy", MultiTierTopology.GC_SERVICE_ALL)
def test_valid_gc_service_policies(policy: str) -> None:
    c = MultiTierStorageConfig(gc_service_policy_type=policy)
    assert c.gc_service_policy_type == policy


def test_enable_gc_with_ssd_capacity_ok() -> None:
    # enable_gc only requires ssd_capacity_gb > 0 (phase 3 turns GC on).
    c = MultiTierStorageConfig(enable_gc=True, ssd_capacity_gb=10.0, gc_random_seed=7)
    assert c.enable_gc is True


def test_degraded_bandwidth_ratio_bounds_inclusive() -> None:
    # r in [0, 1] inclusive; 0 == full_block equivalent.
    MultiTierStorageConfig(gc_degraded_bandwidth_ratio=0.0)
    MultiTierStorageConfig(gc_degraded_bandwidth_ratio=1.0)
    MultiTierStorageConfig(gc_degraded_bandwidth_ratio=0.3)


def test_device_sku_has_host_link_field() -> None:
    """H1.1: device SKU exposes host_link_bandwidth_gbps (placeholder until calibrated)."""
    from frontier.config.device_sku_config import (
        A100DeviceSKUConfig,
        H200DeviceSKUConfig,
        H20DeviceSKUConfig,
        RtxPro6000DeviceSKUConfig,
    )
    for cls in (A100DeviceSKUConfig, H200DeviceSKUConfig, H20DeviceSKUConfig, RtxPro6000DeviceSKUConfig):
        assert hasattr(cls(), "host_link_bandwidth_gbps")


def test_mounted_on_vllm_v1_scheduler_config() -> None:
    """H1: MultiTierStorageConfig is a field of VllmV1SchedulerConfig (KVCacheManager config source)."""
    from frontier.config.config import VllmV1SchedulerConfig
    c = VllmV1SchedulerConfig()
    assert isinstance(c.multi_tier_storage_config, MultiTierStorageConfig)


def test_cli_flat_flags_generated() -> None:
    """flat_dataclass exposes the multi_tier_storage_config_* CLI flags."""
    from dataclasses import fields

    from frontier.config.config import SimulationConfig
    from frontier.config.flat_dataclass import create_flat_dataclass

    names = [f.name for f in fields(create_flat_dataclass(SimulationConfig))]
    mts = [n for n in names if n.startswith("multi_tier_storage_config_")]
    # topology, blocks_per_chunk, dram/ssd capacity, 3 host_link/2 ssd bw + gds+direct bw,
    # offload_prompt_only, enable_gc, gc_op_factor, gc_lognormal_mu, gc_lognormal_sigma,
    # gc_random_seed, gc_service_policy_type, gc_degraded_bandwidth_ratio, 4 mitigation
    # toggles, physical-device topology, serialization, and disk parallelism.
    assert len(mts) == 30
    for required in (
        "multi_tier_storage_config_topology",
        "multi_tier_storage_config_enable_gc",
        "multi_tier_storage_config_gds_enabled",
        "multi_tier_storage_config_gc_lognormal_sigma",
        "multi_tier_storage_config_gc_random_seed",
    ):
        assert required in mts, f"missing CLI flag {required}"
