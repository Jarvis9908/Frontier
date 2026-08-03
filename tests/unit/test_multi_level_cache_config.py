#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from frontier.config.config import SimulationConfig
from frontier.config.flat_dataclass import create_flat_dataclass
from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
    BaseMultiLevelCacheConfig,
    NoneMultiLevelCacheConfig,
)
from frontier.types import MultiLevelCacheType
from frontier.types.replica_scheduler_type import ReplicaSchedulerType


class _DummySchedulerConfig:
    def __init__(self, scheduler_type, enable_prefix_caching=False):
        self._scheduler_type = scheduler_type
        self.enable_prefix_caching = enable_prefix_caching

    def get_type(self):
        return self._scheduler_type


def _make_simulation_config(
    multi_level_cache_config,
    *,
    sys_arch="co-location",
    replica_scheduler_config=None,
) -> SimulationConfig:
    config = object.__new__(SimulationConfig)
    config.sys_arch = sys_arch
    config.cluster_config = SimpleNamespace(
        replica_scheduler_config=replica_scheduler_config
    )
    config.multi_level_cache_config = multi_level_cache_config
    return config


def test_multi_level_cache_type_values() -> None:
    assert MultiLevelCacheType.NONE == 0
    assert MultiLevelCacheType.ANALYTICAL == 1
    assert NoneMultiLevelCacheConfig().get_type() == MultiLevelCacheType.NONE
    assert AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=16.0
    ).get_type() == MultiLevelCacheType.ANALYTICAL


def test_analytical_config_defaults_are_constructible() -> None:
    # flat_dataclass eagerly instantiates every poly subclass, so the default
    # (all tiers disabled) must construct without raising.
    config = AnalyticalMultiLevelCacheConfig()
    assert config.cpu_capacity_gb == 0.0
    assert config.ssd_capacity_gb == 0.0


def test_analytical_config_validates_parameters() -> None:
    with pytest.raises(ValueError, match="cpu_capacity_gb"):
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=-1.0, ssd_capacity_gb=8.0)
    with pytest.raises(ValueError, match="eviction_policy"):
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0, eviction_policy="arc"
        )
    with pytest.raises(ValueError, match="store_threshold"):
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0, store_threshold=0)
    with pytest.raises(ValueError, match="gpu_to_cpu_bandwidth_gbps"):
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0, gpu_to_cpu_bandwidth_gbps=0.0)
    with pytest.raises(ValueError, match="compression_ratio"):
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0, compression_ratio=0.5)
    with pytest.raises(ValueError, match="bandwidth_efficiency"):
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0, bandwidth_efficiency=0.0)
    with pytest.raises(ValueError, match="bandwidth_efficiency"):
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0, bandwidth_efficiency=1.5)


def test_bandwidth_contention_defaults_on() -> None:
    config = AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0)
    assert config.enable_bandwidth_contention is True
    assert config.bandwidth_efficiency == 0.8
    assert config.cache_domains_per_replica == 1
    assert config.cache_domain_assignment == "replica"


def test_cache_domain_config_validation() -> None:
    with pytest.raises(ValueError, match="cache_domains_per_replica"):
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0, cache_domains_per_replica=0
        )
    with pytest.raises(ValueError, match="cache_domain_assignment"):
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0, cache_domain_assignment="random"
        )
    with pytest.raises(ValueError, match="requires"):
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0,
            cache_domains_per_replica=4,
            cache_domain_assignment="replica",
        )
    config = AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=8.0,
        cache_domains_per_replica=4,
        cache_domain_assignment="session_hash",
    )
    assert config.cache_domains_per_replica == 4


def test_disabled_config_skips_all_guards() -> None:
    config = _make_simulation_config(
        NoneMultiLevelCacheConfig(),
        sys_arch="pd-disaggregation",
        replica_scheduler_config=None,
    )
    # Must not raise regardless of other settings.
    config._validate_multi_level_cache_config()


def test_enabled_config_requires_co_location() -> None:
    config = _make_simulation_config(
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=16.0),
        sys_arch="pd-disaggregation",
        replica_scheduler_config=_DummySchedulerConfig(
            ReplicaSchedulerType.VLLM_V1, enable_prefix_caching=True
        ),
    )
    with pytest.raises(ValueError, match="co-location"):
        config._validate_multi_level_cache_config()


def test_enabled_config_requires_vllm_v1_scheduler() -> None:
    config = _make_simulation_config(
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=16.0),
        replica_scheduler_config=_DummySchedulerConfig(
            ReplicaSchedulerType.SARATHI, enable_prefix_caching=True
        ),
    )
    with pytest.raises(ValueError, match="vllm_v1"):
        config._validate_multi_level_cache_config()


def test_enabled_config_requires_prefix_caching() -> None:
    config = _make_simulation_config(
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=16.0),
        replica_scheduler_config=_DummySchedulerConfig(
            ReplicaSchedulerType.VLLM_V1, enable_prefix_caching=False
        ),
    )
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        config._validate_multi_level_cache_config()


def test_enabled_config_requires_at_least_one_capacity() -> None:
    config = _make_simulation_config(
        AnalyticalMultiLevelCacheConfig(),
        replica_scheduler_config=_DummySchedulerConfig(
            ReplicaSchedulerType.VLLM_V1, enable_prefix_caching=True
        ),
    )
    with pytest.raises(ValueError, match="at least one"):
        config._validate_multi_level_cache_config()


def test_enabled_config_valid_combination_passes() -> None:
    config = _make_simulation_config(
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=16.0, ssd_capacity_gb=64.0),
        replica_scheduler_config=_DummySchedulerConfig(
            ReplicaSchedulerType.VLLM_V1, enable_prefix_caching=True
        ),
    )
    config._validate_multi_level_cache_config()


@dataclass
class _MultiLevelCacheConfigWrapper:
    multi_level_cache_config: BaseMultiLevelCacheConfig = field(
        default_factory=NoneMultiLevelCacheConfig
    )


def test_flat_cli_surface_generates_type_and_analytical_flags() -> None:
    FlatClass = create_flat_dataclass(_MultiLevelCacheConfigWrapper)
    flat = FlatClass()
    assert flat.multi_level_cache_config_type == "none"

    flat = FlatClass(
        multi_level_cache_config_type="analytical",
        analytical_multi_level_cache_config_cpu_capacity_gb=16.0,
        analytical_multi_level_cache_config_ssd_capacity_gb=64.0,
        analytical_multi_level_cache_config_eviction_policy="lru",
    )
    reconstructed = flat.reconstruct_original_dataclass()
    assert isinstance(
        reconstructed.multi_level_cache_config, AnalyticalMultiLevelCacheConfig
    )
    assert reconstructed.multi_level_cache_config.cpu_capacity_gb == 16.0
    assert reconstructed.multi_level_cache_config.ssd_capacity_gb == 64.0


def test_ssd_tier_requires_cpu_gateway() -> None:
    """SSD-only (cpu_capacity_gb=0, ssd_capacity_gb>0) must fail fast.

    Regression: the two-stage SSD -> CPU -> GPU promotion path fails when the
    CPU tier has zero capacity, and the load-failure path emits no re-schedule
    event, leaving requests permanently pending (deadlock).
    """
    with pytest.raises(ValueError, match="cpu_capacity_gb"):
        AnalyticalMultiLevelCacheConfig(
            ssd_capacity_gb=8.0,
            cpu_capacity_gb=0.0,
        )
    # Both tiers disabled stays valid (feature off).
    AnalyticalMultiLevelCacheConfig(
        ssd_capacity_gb=0.0,
        cpu_capacity_gb=0.0,
    )
