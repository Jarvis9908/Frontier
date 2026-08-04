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
from frontier.events.kv_cache_store_end_event import KVCacheStoreEndEvent
from frontier.events.ssd_gc_events import SSDGcEndEvent, SSDGcStartEvent
from frontier.kv_cache.base_kv_cache_manager import KVCacheManager
from frontier.kv_cache.rps_pool import RpsPoolState
from frontier.kv_cache.tiered_cache_manager import (
    KVCacheTier,
    TierBlockState,
    TierLookupResult,
    TieredCacheManager,
)
from frontier.kv_cache_transfer.analytical_tier_transfer_predictor import (
    AnalyticalTierTransferPredictor,
)
from frontier.kv_cache_transfer.rps_io_budget import RpsIoBudget
from frontier.kv_cache_transfer.bandwidth_ledger import TransferBandwidthLedger
from frontier.scheduler.replica_scheduler.layerwise_load_plan import (
    LayerwiseLoadPlan,
)
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.types import ClusterType
from frontier.types.replica_scheduler_type import ReplicaSchedulerType


def _rps_config(**overrides) -> AnalyticalMultiLevelCacheConfig:
    defaults = dict(rps_ssds_per_server=92)
    defaults.update(overrides)
    return AnalyticalMultiLevelCacheConfig(**defaults)


def _make_manager(
    num_cpu_blocks: int = 0,
    num_ssd_blocks: int = 0,
    num_rps_blocks: int = 4,
    bytes_per_block: int = 100,
) -> TieredCacheManager:
    return TieredCacheManager(
        config=_rps_config(),
        num_cpu_blocks=num_cpu_blocks,
        bytes_per_block=bytes_per_block,
        num_ssd_blocks=num_ssd_blocks,
        num_rps_blocks=num_rps_blocks,
    )


# ----------------------------------------------------------------------
# Configuration and guards
# ----------------------------------------------------------------------


def test_rps_config_defaults_constructible_and_disabled() -> None:
    config = AnalyticalMultiLevelCacheConfig()
    assert config.rps_ssds_per_server == 0
    assert config.rps_num_servers == 1
    assert config.rps_io_mode == "staged"
    assert config.rps_server_assignment == "domain"
    assert config.rps_per_ssd_read_bandwidth_gbps == 320.0
    assert config.rps_per_ssd_write_bandwidth_gbps == 160.0
    assert config.rps_per_ssd_capacity_gb == 65536.0
    assert config.l1_switch_bandwidth_gbps == 30000.0
    assert config.l1_switch_efficiency == 0.8
    assert config.enable_rps_gc is False


def test_rps_config_validates_parameters() -> None:
    with pytest.raises(ValueError, match="rps_pooling_efficiency"):
        _rps_config(rps_pooling_efficiency=1.5)
    with pytest.raises(ValueError, match="l1_switch_bandwidth_gbps"):
        _rps_config(l1_switch_bandwidth_gbps=0.0)
    with pytest.raises(ValueError, match="l1_switch_efficiency"):
        _rps_config(l1_switch_efficiency=0.0)
    with pytest.raises(ValueError, match="rps_io_mode"):
        _rps_config(rps_io_mode="tcp")
    with pytest.raises(ValueError, match="rps_server_assignment"):
        _rps_config(rps_server_assignment="random")
    with pytest.raises(ValueError, match="rps_alignment_bytes"):
        _rps_config(rps_alignment_bytes=1000)
    with pytest.raises(ValueError, match="rps_buffer_pool_mb"):
        _rps_config(rps_buffer_pool_mb=0.0)


def test_rps_rdma_requires_enabled_and_async() -> None:
    with pytest.raises(ValueError, match="rps_io_mode='rdma'"):
        AnalyticalMultiLevelCacheConfig(rps_io_mode="rdma")
    with pytest.raises(ValueError, match="enable_async_load"):
        _rps_config(rps_io_mode="rdma", enable_async_load=False)
    config = _rps_config(rps_io_mode="rdma")
    assert config.rps_io_mode == "rdma"


def test_rps_gc_requires_enabled_and_async() -> None:
    with pytest.raises(ValueError, match="rps_ssds_per_server"):
        AnalyticalMultiLevelCacheConfig(enable_rps_gc=True)
    with pytest.raises(ValueError, match="enable_async_load"):
        _rps_config(enable_rps_gc=True, enable_async_load=False)
    assert _rps_config(enable_rps_gc=True).enable_rps_gc is True


class _DummySchedulerConfig:
    def __init__(self, scheduler_type, enable_prefix_caching=False):
        self._scheduler_type = scheduler_type
        self.enable_prefix_caching = enable_prefix_caching

    def get_type(self):
        return self._scheduler_type


def _make_simulation_config(multi_level_cache_config) -> SimulationConfig:
    config = object.__new__(SimulationConfig)
    config.sys_arch = "co-location"
    config.cluster_config = SimpleNamespace(
        replica_scheduler_config=_DummySchedulerConfig(
            ReplicaSchedulerType.VLLM_V1, enable_prefix_caching=True
        )
    )
    config.multi_level_cache_config = multi_level_cache_config
    return config


def test_rps_only_passes_guard() -> None:
    config = _make_simulation_config(
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=0.0,
            ssd_capacity_gb=0.0,
            rps_ssds_per_server=92,
        )
    )
    config._validate_multi_level_cache_config()


def test_guard_requires_at_least_one_lower_tier() -> None:
    config = _make_simulation_config(AnalyticalMultiLevelCacheConfig())
    with pytest.raises(ValueError, match="at least one"):
        config._validate_multi_level_cache_config()


@dataclass
class _MultiLevelCacheConfigWrapper:
    multi_level_cache_config: BaseMultiLevelCacheConfig = field(
        default_factory=NoneMultiLevelCacheConfig
    )


def test_flat_cli_surface_exposes_rps_flags() -> None:
    FlatClass = create_flat_dataclass(_MultiLevelCacheConfigWrapper)
    flat = FlatClass(
        multi_level_cache_config_type="analytical",
        analytical_multi_level_cache_config_rps_ssds_per_server=92,
        analytical_multi_level_cache_config_rps_io_mode="rdma",
        analytical_multi_level_cache_config_l1_switch_bandwidth_gbps=40000.0,
    )
    reconstructed = flat.reconstruct_original_dataclass()
    multi = reconstructed.multi_level_cache_config
    assert multi.rps_ssds_per_server == 92
    assert multi.rps_io_mode == "rdma"
    assert multi.l1_switch_bandwidth_gbps == 40000.0


# ----------------------------------------------------------------------
# TieredCacheManager RPS tier
# ----------------------------------------------------------------------


def test_rps_store_then_lookup_hit() -> None:
    manager = _make_manager()
    assert manager.is_tier_enabled(KVCacheTier.RPS)
    storing = manager.begin_store(["h1"], KVCacheTier.RPS)
    assert storing == ["h1"]
    assert manager.lookup("h1") == TierLookupResult.HIT_PENDING
    manager.complete_store(["h1"], KVCacheTier.RPS)
    assert manager.lookup("h1") == TierLookupResult.HIT
    assert manager.rps_hit_count == 1
    assert manager.rps_lookup_count >= 2
    assert manager.store_count == 1


def test_rps_lru_eviction_is_independent() -> None:
    manager = _make_manager(num_cpu_blocks=2, num_rps_blocks=1)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.CPU), KVCacheTier.CPU
    )
    manager.complete_store(
        manager.begin_store(["h2"], KVCacheTier.CPU), KVCacheTier.CPU
    )
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    # RPS full: storing h2 evicts h1 from RPS only; CPU copies remain.
    manager.complete_store(
        manager.begin_store(["h2"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert manager.rps_evict_count == 1
    assert manager.lookup_tier("h1", KVCacheTier.RPS) == TierLookupResult.MISS
    assert manager.lookup_tier("h2", KVCacheTier.RPS) == TierLookupResult.HIT
    assert manager.lookup_tier("h1", KVCacheTier.CPU) == TierLookupResult.HIT


def test_lookup_order_cpu_beats_rps() -> None:
    manager = _make_manager(num_cpu_blocks=4, num_rps_blocks=4)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.CPU), KVCacheTier.CPU
    )
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert manager.lookup("h1") == TierLookupResult.HIT
    assert manager.cpu_hit_count == 1
    assert manager.rps_lookup_count == 0  # RPS never probed after CPU hit


def test_rps_staged_load_promotes_cpu_copy() -> None:
    manager = _make_manager(num_cpu_blocks=4, num_rps_blocks=4)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert manager.begin_rps_load(["h1"]) == ["h1"]
    ok, failed = manager.on_rps_to_cpu_complete(["h1"])
    assert ok == ["h1"]
    assert failed == []
    # RPS copy returned to READY; CPU promotion copy was created.
    assert manager.lookup_tier("h1", KVCacheTier.RPS) == TierLookupResult.HIT
    assert manager.lookup_tier("h1", KVCacheTier.CPU) == TierLookupResult.HIT
    assert manager.num_cpu_used_blocks == 1


def test_rps_rdma_load_creates_no_cpu_copy() -> None:
    manager = _make_manager(num_cpu_blocks=4, num_rps_blocks=4)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert manager.begin_rps_load(["h1"]) == ["h1"]
    manager.on_rps_load_complete(["h1"])
    assert manager.lookup_tier("h1", KVCacheTier.RPS) == TierLookupResult.HIT
    assert manager.lookup_tier("h1", KVCacheTier.CPU) == TierLookupResult.MISS
    assert manager.num_cpu_used_blocks == 0


def test_rps_only_staged_uses_transient_host_staging() -> None:
    manager = _make_manager(num_cpu_blocks=0, num_rps_blocks=4)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert manager.begin_rps_load(["h1"]) == ["h1"]
    ok, failed = manager.on_rps_to_cpu_complete(["h1"])
    assert ok == ["h1"]
    assert failed == []
    assert manager.num_cpu_used_blocks == 0


def test_rps_layerwise_load_stays_pinned_until_last_layer() -> None:
    manager = _make_manager(num_rps_blocks=4)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert manager.begin_rps_load(["h1"], num_layers=2) == ["h1"]
    manager.on_rps_load_complete(["h1"], layer_id=0, num_layers=2)
    record = manager._records["h1"][KVCacheTier.RPS]
    assert record.state == TierBlockState.LOADING
    manager.on_rps_load_complete(["h1"], layer_id=1, num_layers=2)
    assert manager.lookup_tier("h1", KVCacheTier.RPS) == TierLookupResult.HIT


def test_rps_loading_records_are_not_evictable() -> None:
    manager = _make_manager(num_rps_blocks=1)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert manager.begin_rps_load(["h1"]) == ["h1"]
    assert manager.begin_store(["h2"], KVCacheTier.RPS) == []
    assert manager.store_failure_count == 1
    assert manager.rps_evict_count == 0


def test_rps_load_failure_rolls_back_to_ready() -> None:
    manager = _make_manager(num_rps_blocks=4)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert manager.begin_rps_load(["h1"]) == ["h1"]
    manager.on_rps_load_failed(["h1"])
    assert manager.lookup_tier("h1", KVCacheTier.RPS) == TierLookupResult.HIT


def test_rps_stats_exposed() -> None:
    manager = _make_manager(num_rps_blocks=4)
    manager.complete_store(
        manager.begin_store(["h1", "h2"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    stats = manager.make_stats()
    assert stats["rps_capacity_blocks"] == 4
    assert stats["rps_used_blocks"] == 2
    assert stats["rps_write_pending"] == 0
    assert stats["rps_hit_count"] == 0
    assert stats["rps_lookup_count"] == 0


# ----------------------------------------------------------------------
# Predictor
# ----------------------------------------------------------------------


def test_rps_predictor_pool_and_switch_are_serial() -> None:
    config = _rps_config(
        rps_ssds_per_server=92,
        rps_per_ssd_read_bandwidth_gbps=320.0,
        rps_per_ssd_write_bandwidth_gbps=160.0,
        rps_per_ssd_read_latency_ms=0.2,
        rps_per_ssd_write_latency_ms=0.2,
        rps_pooling_efficiency=1.0,
        l1_switch_bandwidth_gbps=30000.0,
        l1_switch_efficiency=0.8,
        rps_network_latency_ms=0.05,
        bandwidth_efficiency=0.8,
    )
    predictor = AnalyticalTierTransferPredictor(config)
    assert predictor.rps_enabled()
    size = 1_000_000
    pool_bw_effective = 320.0 * 92 * 1.0 * 0.8
    switch_bw_effective = 30000.0 * 0.8 * 0.8
    expected_pool = 0.2 + size / (pool_bw_effective * 1e9 / (8.0 * 1e3))
    expected_switch = 0.05 + size / (switch_bw_effective * 1e9 / (8.0 * 1e3))
    assert predictor.get_rps_pool_time_ms(size, False) == pytest.approx(
        expected_pool, rel=1e-9
    )
    assert predictor.get_rps_switch_time_ms(size, False) == pytest.approx(
        expected_switch, rel=1e-9
    )
    assert predictor.get_rps_net_time_ms(size, False) == pytest.approx(
        expected_pool + expected_switch, rel=1e-9
    )


def test_rps_predictor_contention_scales_pool_only() -> None:
    config = _rps_config(rps_ssds_per_server=92)
    predictor = AnalyticalTierTransferPredictor(config)
    size = 1_000_000
    net = predictor.get_rps_net_time_ms(
        size, False, pool_concurrency=2, switch_concurrency=1
    )
    pool_bw_effective = 320.0 * 92 * 1.0 * 0.8 / 2.0
    switch_bw_effective = 30000.0 * 0.8 * 0.8
    expected = 0.2 + size / (pool_bw_effective * 1e9 / (8.0 * 1e3))
    expected += 0.05 + size / (switch_bw_effective * 1e9 / (8.0 * 1e3))
    assert net == pytest.approx(expected, rel=1e-9)


def test_rps_predictor_layer_variants_divide_bytes() -> None:
    config = _rps_config(rps_ssds_per_server=92)
    predictor = AnalyticalTierTransferPredictor(config)
    whole = predictor.get_rps_to_cpu_load_time_ms(4, 1024)
    per_layer = predictor.get_rps_to_cpu_layer_load_time_ms(4, 1024, num_layers=4)
    # Per-layer transfer is strictly smaller than the whole-block transfer.
    assert per_layer < whole
    assert predictor.get_rps_layer_load_time_ms(4, 1024, 4) == pytest.approx(
        per_layer, rel=1e-12
    )


def test_rps_predictor_disabled_raises() -> None:
    predictor = AnalyticalTierTransferPredictor(
        AnalyticalMultiLevelCacheConfig()
    )
    assert not predictor.rps_enabled()
    with pytest.raises(ValueError, match="disabled"):
        predictor.get_rps_net_time_ms(1000, False)


def test_rps_io_budget_reserve_release_and_queue() -> None:
    budget = RpsIoBudget(pool_bytes=1000)
    assert budget.try_reserve(600) is True
    assert budget.try_reserve(500) is False
    assert budget.queued_attempts == 1
    assert budget.in_flight_bytes == 600
    budget.release(600)
    assert budget.try_reserve(500) is True
    stats = budget.make_stats()
    assert stats["rps_pool_bytes"] == 1000
    assert stats["rps_queued_attempts"] == 1
    assert stats["rps_admitted_transfers"] == 2
    assert stats["rps_peak_usage_bytes"] == 600


def test_rps_io_budget_caps_large_transfers_at_pool_size() -> None:
    budget = RpsIoBudget(pool_bytes=1000)
    assert budget.try_reserve(100000) is True
    assert budget.in_flight_bytes == 1000
    assert budget.try_reserve(1) is False
    budget.release(100000)
    assert budget.in_flight_bytes == 0


# ----------------------------------------------------------------------
# RpsPoolState routing and isolation
# ----------------------------------------------------------------------


def _rps_request(request_id=1, domain_id=0, session_id="s"):
    return SimpleNamespace(
        id=request_id,
        cache_domain_id=domain_id,
        session_id=session_id,
    )


def test_rps_pool_domain_routing_and_server_isolation() -> None:
    config = _rps_config(rps_num_servers=2)
    pool = RpsPoolState(
        config=config,
        num_rps_blocks=4,
        bytes_per_block=100,
        num_servers=2,
    )
    assert pool.num_servers == 2
    assert pool.resolve_server_id(_rps_request(request_id=7, domain_id=1)) == 1
    server0 = pool.server(0)
    server1 = pool.server(1)
    assert server0 is not None and server1 is not None
    server0.complete_store(
        server0.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    assert server0.lookup_tier("h1", KVCacheTier.RPS) == TierLookupResult.HIT
    assert server1.lookup_tier("h1", KVCacheTier.RPS) == TierLookupResult.MISS


def test_rps_pool_session_hash_and_round_robin_routing() -> None:
    session_config = _rps_config(
        rps_num_servers=3, rps_server_assignment="session_hash"
    )
    session_pool = RpsPoolState(
        config=session_config,
        num_rps_blocks=4,
        bytes_per_block=100,
        num_servers=3,
    )
    assert (
        session_pool.resolve_server_id(
            _rps_request(request_id=1, domain_id=0, session_id=7)
        )
        == 7 % 3
    )
    rr_config = _rps_config(
        rps_num_servers=3, rps_server_assignment="round_robin"
    )
    rr_pool = RpsPoolState(
        config=rr_config,
        num_rps_blocks=4,
        bytes_per_block=100,
        num_servers=3,
    )
    assert (
        rr_pool.resolve_server_id(_rps_request(request_id=10))
        == 10 % 3
    )


def test_rps_pool_stats() -> None:
    pool = RpsPoolState(
        config=_rps_config(rps_num_servers=2),
        num_rps_blocks=4,
        bytes_per_block=100,
        num_servers=2,
    )
    pool.switch_ledger.begin("rps_switch_read")
    stats = pool.make_stats()
    assert stats["num_servers"] == 2
    assert stats["switch_bandwidth_contention_peak"] == {
        "rps_switch_read": 1
    }
    assert len(stats["servers"]) == 2
    assert stats["servers"][0]["rps_capacity_blocks"] == 4


# ----------------------------------------------------------------------
# Multi-tier lookup order (GPU -> CPU -> SSD -> RPS)
# ----------------------------------------------------------------------


def _lookup_manager():
    tiered = TieredCacheManager(
        config=_rps_config(),
        num_cpu_blocks=8,
        num_ssd_blocks=8,
        num_rps_blocks=8,
        bytes_per_block=100,
    )
    return KVCacheManager(
        block_size=16,
        num_gpu_blocks=16,
        enable_caching=True,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
        multi_level_cache=tiered,
    )


def _lookup_request(block_hash_ids, num_prefill_tokens=64):
    return SimpleNamespace(
        id=1,
        block_hash_ids=list(block_hash_ids),
        num_prefill_tokens=num_prefill_tokens,
        num_processed_tokens=0,
    )


def test_lookup_order_cpu_then_ssd_then_rps() -> None:
    manager = _lookup_manager()
    tiered = manager.multi_level_cache
    assert tiered is not None
    tiered.complete_store(
        tiered.begin_store([11], KVCacheTier.CPU), KVCacheTier.CPU
    )
    tiered.complete_store(
        tiered.begin_store([22], KVCacheTier.SSD), KVCacheTier.SSD
    )
    pool = RpsPoolState(
        config=_rps_config(),
        num_rps_blocks=8,
        bytes_per_block=100,
        num_servers=1,
    )
    server0 = pool.server(0)
    assert server0 is not None
    server0.complete_store(
        server0.begin_store([33], KVCacheTier.RPS), KVCacheTier.RPS
    )
    manager._rps_pool = pool
    result = manager.lookup_prefix_blocks(_lookup_request([11, 22, 33, 44]))
    assert result.cpu_hashes == [11]
    assert result.ssd_hashes == [22]
    assert result.rps_hashes == [33]
    assert result.rps_tokens == 16
    assert result.pending_tokens == 0


def test_lookup_cpu_hit_beats_rps() -> None:
    manager = _lookup_manager()
    tiered = manager.multi_level_cache
    assert tiered is not None
    for tier in (KVCacheTier.CPU, KVCacheTier.RPS):
        tiered.complete_store(
            tiered.begin_store([11], tier), tier
        )
    result = manager.lookup_prefix_blocks(_lookup_request([11, 22]))
    assert result.cpu_hashes == [11]
    assert result.rps_hashes == []


def test_lookup_uses_pool_servers_for_rps_tier() -> None:
    """Real scheduler wiring: RPS copies live in the per-server managers."""
    config = _rps_config(rps_num_servers=2)
    pool = RpsPoolState(
        config=config,
        num_rps_blocks=8,
        bytes_per_block=100,
        num_servers=2,
    )
    server0 = pool.server(0)
    assert server0 is not None
    server0.complete_store(
        server0.begin_store([33], KVCacheTier.RPS), KVCacheTier.RPS
    )
    domain = TieredCacheManager(
        config=config,
        num_cpu_blocks=8,
        num_ssd_blocks=8,
        num_rps_blocks=0,
        bytes_per_block=100,
    )
    manager = KVCacheManager(
        block_size=16,
        num_gpu_blocks=16,
        enable_caching=True,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
        multi_level_cache=domain,
        rps_pool=pool,
    )
    request = _lookup_request([33, 44])
    request.cache_domain_id = 1  # domain 1 -> server 1 (no copy)
    assert manager.lookup_prefix_blocks(request).rps_hashes == []
    request.cache_domain_id = 0  # domain 0 -> server 0 (copy present)
    result = manager.lookup_prefix_blocks(request)
    assert result.rps_hashes == [33]
    assert result.rps_tokens == 16


# ----------------------------------------------------------------------
# M3: layerwise RPS chains
# ----------------------------------------------------------------------


def _make_rps_layerwise_scheduler(
    num_layers: int = 2, rps_io_mode: str = "staged"
):
    config = AnalyticalMultiLevelCacheConfig(
        rps_ssds_per_server=92,
        rps_io_mode=rps_io_mode,
        enable_async_load=True,
        enable_layerwise_load=True,
        bandwidth_efficiency=1.0,
    )
    pool = RpsPoolState(
        config=config,
        num_rps_blocks=64,
        bytes_per_block=1024,
        num_servers=1,
    )
    domain_manager = TieredCacheManager(
        config=config,
        num_cpu_blocks=0,
        num_ssd_blocks=0,
        num_rps_blocks=0,
        bytes_per_block=1024,
    )
    scheduler = object.__new__(VLLMv1EngineReplicaScheduler)
    scheduler._multi_level_cache_domains = {0: domain_manager}
    scheduler._tier_bandwidth_ledgers = {0: TransferBandwidthLedger()}
    scheduler._tier_transfer_predictor = AnalyticalTierTransferPredictor(
        config
    )
    scheduler._rps_pool = pool
    scheduler._rps_io_mode = rps_io_mode
    scheduler._rps_ranks_per_node = 8
    scheduler._rps_attn_tp = 8
    scheduler._rps_io_budgets = {0: RpsIoBudget(pool_bytes=64 * 1024 * 1024)}
    scheduler._layerwise_load_plans = {}
    scheduler._layerwise_waiting_batches = {}
    scheduler._layerwise_interference_factor = 0.0
    scheduler._layerwise_load_count = 0
    scheduler._layerwise_layers_loaded = 0
    scheduler._layerwise_max_overlap_ms = 0.0
    scheduler._replica_id = 0
    scheduler._dp_id = 0
    scheduler._cluster_type = ClusterType.MONOLITHIC
    scheduler._kv_cache_manager = SimpleNamespace(
        on_load_complete=lambda hashes, success=True: None
    )
    scheduler._find_request_by_id = lambda request_id: SimpleNamespace(
        id=request_id,
        on_multi_level_cache_load=lambda *a, **k: None,
        on_multi_level_cache_gc_wait=lambda *a, **k: None,
        set_layerwise_load_metrics=lambda **k: None,
    )
    return scheduler, pool


def _make_rps_layerwise_plan(
    rps_io_mode: str,
    num_layers: int = 2,
    server_id: int = 0,
) -> LayerwiseLoadPlan:
    return LayerwiseLoadPlan(
        request_id=1,
        cpu_hashes=[],
        ssd_hashes=[],
        rps_hashes=["r1"],
        domain_id=0,
        server_id=server_id,
        num_layers=num_layers,
        num_new_tokens=16,
        pipeline_depth=2,
        transport="rps_rdma" if rps_io_mode == "rdma" else "rps_staged",
        rps_io_mode=rps_io_mode,
        next_ssd_load_layer=num_layers,
        ssd_loaded_upto=num_layers - 1,
        next_rps_load_layer=0,
        rps_loaded_upto=-1,
    )


def test_layerwise_rps_staged_dual_chain_and_a_bytes() -> None:
    scheduler, pool = _make_rps_layerwise_scheduler(rps_io_mode="staged")
    rps_manager = pool.server(0)
    assert rps_manager is not None
    rps_manager.complete_store(
        rps_manager.begin_store(["r1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    plan = _make_rps_layerwise_plan("staged")
    scheduler._layerwise_load_plans[1] = plan

    issued = scheduler.take_pending_layerwise_load_events(
        1.0, 0, 0, ClusterType.MONOLITHIC
    )
    assert len(issued) == 1
    assert issued[0]._segment == "rps_to_cpu"
    assert issued[0]._layer_id == 0
    assert issued[0]._server_id == 0

    scheduler.on_multi_level_cache_load_segment_start(
        ["r1"], KVCacheTier.RPS, "rps_to_cpu", 0,
        layer_id=0, num_layers=2, server_id=0,
    )
    events = scheduler._on_layerwise_load_segment_end(
        hashes=["r1"],
        tier=KVCacheTier.RPS,
        segment="rps_to_cpu",
        end_time=2.0,
        start_time=1.0,
        duration_ms=1.0,
        request_ids=[1],
        domain_id=0,
        layer_id=0,
        num_layers=2,
        multi_level_cache=None,
        ledger=None,
        bytes_per_block=1024,
        server_id=0,
    )
    segments = {event._segment for event in events}
    assert "cpu_to_gpu" in segments
    assert "rps_to_cpu" in segments
    assert plan.rps_loaded_upto == 0
    assert plan.next_cpu_load_layer == 1
    # A' node-side bytes for the CPU segment: per-layer 512 B x 8 ranks.
    cpu_event = next(e for e in events if e._segment == "cpu_to_gpu")
    assert cpu_event._size_bytes == 512 * 8

    # Finish the second RPS layer and both CPU layers to complete the plan.
    scheduler.on_multi_level_cache_load_segment_start(
        ["r1"], KVCacheTier.RPS, "rps_to_cpu", 0,
        layer_id=1, num_layers=2, server_id=0,
    )
    scheduler._on_layerwise_load_segment_end(
        hashes=["r1"],
        tier=KVCacheTier.RPS,
        segment="rps_to_cpu",
        end_time=3.0,
        start_time=2.0,
        duration_ms=1.0,
        request_ids=[1],
        domain_id=0,
        layer_id=1,
        num_layers=2,
        multi_level_cache=None,
        ledger=None,
        bytes_per_block=1024,
        server_id=0,
    )
    scheduler.on_multi_level_cache_load_segment_start(
        ["r1"], KVCacheTier.CPU, "cpu_to_gpu", 0,
        layer_id=0, num_layers=2,
    )
    scheduler._on_layerwise_load_segment_end(
        hashes=["r1"],
        tier=KVCacheTier.CPU,
        segment="cpu_to_gpu",
        end_time=4.0,
        start_time=3.0,
        duration_ms=1.0,
        request_ids=[1],
        domain_id=0,
        layer_id=0,
        num_layers=2,
        multi_level_cache=scheduler._multi_level_cache_domains[0],
        ledger=None,
        bytes_per_block=1024,
    )
    scheduler.on_multi_level_cache_load_segment_start(
        ["r1"], KVCacheTier.CPU, "cpu_to_gpu", 0,
        layer_id=1, num_layers=2,
    )
    scheduler._on_layerwise_load_segment_end(
        hashes=["r1"],
        tier=KVCacheTier.CPU,
        segment="cpu_to_gpu",
        end_time=5.0,
        start_time=4.0,
        duration_ms=1.0,
        request_ids=[1],
        domain_id=0,
        layer_id=1,
        num_layers=2,
        multi_level_cache=scheduler._multi_level_cache_domains[0],
        ledger=None,
        bytes_per_block=1024,
    )
    assert 1 not in scheduler._layerwise_load_plans
    assert scheduler._layerwise_load_count == 1


def test_layerwise_rps_rdma_single_chain_completes_plan() -> None:
    scheduler, pool = _make_rps_layerwise_scheduler(rps_io_mode="rdma")
    rps_manager = pool.server(0)
    assert rps_manager is not None
    rps_manager.complete_store(
        rps_manager.begin_store(["r1"], KVCacheTier.RPS), KVCacheTier.RPS
    )
    plan = _make_rps_layerwise_plan("rdma")
    scheduler._layerwise_load_plans[1] = plan

    issued = scheduler.take_pending_layerwise_load_events(
        1.0, 0, 0, ClusterType.MONOLITHIC
    )
    assert len(issued) == 1
    assert issued[0]._segment == "rps_to_gpu"

    for layer_id in (0, 1):
        scheduler.on_multi_level_cache_load_segment_start(
            ["r1"], KVCacheTier.RPS, "rps_to_gpu", 0,
            layer_id=layer_id, num_layers=2, server_id=0,
        )
        scheduler._on_layerwise_load_segment_end(
            hashes=["r1"],
            tier=KVCacheTier.RPS,
            segment="rps_to_gpu",
            end_time=float(layer_id + 2),
            start_time=float(layer_id + 1),
            duration_ms=1.0,
            request_ids=[1],
            domain_id=0,
            layer_id=layer_id,
            num_layers=2,
            multi_level_cache=None,
            ledger=None,
            bytes_per_block=1024,
            server_id=0,
        )
    assert 1 not in scheduler._layerwise_load_plans
    assert scheduler._layerwise_load_count == 1
    # rdma direct chain never creates a CPU copy.
    assert rps_manager.num_cpu_used_blocks == 0


# ----------------------------------------------------------------------
# M4: per-server RPS GC
# ----------------------------------------------------------------------


class _FakeReplicaScheduler:
    def __init__(self, gc_state):
        self._gc_state = gc_state

    def get_rps_gc_state(self, server_id):
        return self._gc_state

    def on_multi_level_cache_store_complete(
        self, hashes, tier, domain_id, time=0.0, server_id=-1
    ):
        return []


class _FakeClusterScheduler:
    def __init__(self, replica):
        self._replica = replica

    def get_dp_replica_scheduler(self, replica_id, dp_id):
        return self._replica


class _FakeGlobalScheduler:
    def __init__(self, replica):
        self._cluster = _FakeClusterScheduler(replica)

    def get_cluster_scheduler(self, cluster_type):
        return self._cluster


def test_rps_pool_builds_per_server_gc_states() -> None:
    config = _rps_config(enable_rps_gc=True, gc_trigger_write_gb=0.000000001)
    pool = RpsPoolState(
        config=config,
        num_rps_blocks=8,
        bytes_per_block=100,
        num_servers=2,
    )
    assert pool.gc_state(0) is not None
    assert pool.gc_state(1) is not None
    stats = pool.make_stats()
    assert "rps_gc" in stats["servers"][0]
    assert "rps_gc" in stats["servers"][1]


def test_rps_store_end_triggers_per_server_gc_pass() -> None:
    config = _rps_config(enable_rps_gc=True, gc_trigger_write_gb=0.000000001)
    pool = RpsPoolState(
        config=config,
        num_rps_blocks=8,
        bytes_per_block=100,
        num_servers=1,
    )
    gc_state = pool.gc_state(0)
    assert gc_state is not None and gc_state.enable_gc
    manager = pool.server(0)
    assert manager is not None
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.RPS), KVCacheTier.RPS
    )

    replica = _FakeReplicaScheduler(gc_state)
    event = KVCacheStoreEndEvent(
        time=1.0,
        replica_id=0,
        dp_id=0,
        cluster_type=ClusterType.MONOLITHIC,
        tier=KVCacheTier.RPS,
        hashes=["h1"],
        domain_id=0,
        size_bytes=100,
        start_time=0.9,
        transfer_time_ms=100.0,
        request_ids=[1],
        transport="rps_staged",
        server_id=0,
    )
    events = event.handle_event(_FakeGlobalScheduler(replica), None)
    assert any(isinstance(e, SSDGcStartEvent) for e in events)
    assert any(isinstance(e, SSDGcEndEvent) for e in events)
    assert gc_state.make_stats().get("ssd_gc_count", 0) >= 1
