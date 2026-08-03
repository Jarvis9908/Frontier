#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
    BaseMultiLevelCacheConfig,
    NoneMultiLevelCacheConfig,
)
from frontier.kv_cache.tiered_cache_manager import (
    KVCacheTier,
    TierBlockState,
    TierLookupResult,
    TieredCacheManager,
)
from frontier.kv_cache_transfer.analytical_tier_transfer_predictor import (
    AnalyticalTierTransferPredictor,
)
from frontier.kv_cache_transfer.gds_io_budget import GdsIoBudget


@dataclass
class _GdsMultiLevelCacheConfigWrapper:
    multi_level_cache_config: BaseMultiLevelCacheConfig = field(
        default_factory=NoneMultiLevelCacheConfig
    )


def _gds_config(**overrides) -> AnalyticalMultiLevelCacheConfig:
    params = dict(
        ssd_capacity_gb=8.0,
        ssd_io_mode="gds",
        enable_async_load=True,
    )
    params.update(overrides)
    return AnalyticalMultiLevelCacheConfig(**params)


def _make_manager(
    num_cpu_blocks: int = 0,
    num_ssd_blocks: int = 4,
    bytes_per_block: int = 4096,
) -> TieredCacheManager:
    return TieredCacheManager(
        config=_gds_config(),
        num_cpu_blocks=num_cpu_blocks,
        num_ssd_blocks=num_ssd_blocks,
        bytes_per_block=bytes_per_block,
    )


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_default_ssd_io_mode_is_staged() -> None:
    config = AnalyticalMultiLevelCacheConfig()
    assert config.ssd_io_mode == "staged"
    assert config.gds_buffer_pool_mb == 128.0
    assert config.gds_alignment_bytes == 4096
    assert config.gds_fallback_to_staged is True
    assert config.gds_supported is True


def test_gds_mode_requires_ssd_capacity() -> None:
    with pytest.raises(ValueError, match="ssd_capacity_gb"):
        AnalyticalMultiLevelCacheConfig(
            ssd_io_mode="gds", ssd_capacity_gb=0.0
        )


def test_gds_mode_requires_async_load() -> None:
    with pytest.raises(ValueError, match="enable_async_load"):
        AnalyticalMultiLevelCacheConfig(
            ssd_capacity_gb=8.0,
            ssd_io_mode="gds",
            enable_async_load=False,
        )


def test_gds_mode_rejects_unsupported_without_fallback() -> None:
    with pytest.raises(ValueError, match="fallback"):
        AnalyticalMultiLevelCacheConfig(
            ssd_capacity_gb=8.0,
            ssd_io_mode="gds",
            gds_supported=False,
            gds_fallback_to_staged=False,
        )


def test_gds_alignment_must_be_power_of_two_at_least_512() -> None:
    for bad in (0, 511, 1000, 8191):
        with pytest.raises(ValueError, match="gds_alignment_bytes"):
            _gds_config(gds_alignment_bytes=bad)


def test_gds_parameter_validation() -> None:
    with pytest.raises(ValueError, match="gds_read_bandwidth_gbps"):
        _gds_config(gds_read_bandwidth_gbps=0.0)
    with pytest.raises(ValueError, match="gds_write_bandwidth_gbps"):
        _gds_config(gds_write_bandwidth_gbps=-1.0)
    with pytest.raises(ValueError, match="gds_read_latency_ms"):
        _gds_config(gds_read_latency_ms=-0.1)
    with pytest.raises(ValueError, match="gds_buffer_pool_mb"):
        _gds_config(gds_buffer_pool_mb=0.0)
    with pytest.raises(ValueError, match="gds_chunk_size_mb"):
        _gds_config(gds_chunk_size_mb=-1.0)


def test_valid_gds_config_passes() -> None:
    config = _gds_config()
    assert config.ssd_io_mode == "gds"
    assert config.gds_read_bandwidth_gbps == 56.0
    assert config.gds_write_bandwidth_gbps == 28.0


# ---------------------------------------------------------------------------
# AnalyticalTierTransferPredictor: alignment quantization + chunking
# ---------------------------------------------------------------------------


def _predictor(**config_overrides) -> AnalyticalTierTransferPredictor:
    return AnalyticalTierTransferPredictor(_gds_config(**config_overrides))


def test_gds_load_time_quantizes_to_alignment() -> None:
    predictor = _predictor(
        gds_read_bandwidth_gbps=56.0,
        gds_read_latency_ms=0.0,
        gds_alignment_bytes=4096,
        bandwidth_efficiency=1.0,
    )
    # 100 bytes quantized to 4096 bytes: 4096 bytes at 56 Gbps.
    bandwidth_bytes_per_ms = (56.0 * 1e9) / (8.0 * 1e3)
    expected = 4096 / bandwidth_bytes_per_ms
    actual = predictor.get_gds_load_time_ms(num_blocks=1, bytes_per_block=100)
    assert actual == pytest.approx(expected, rel=1e-9)


def test_gds_store_time_uses_write_parameters() -> None:
    predictor = _predictor(
        gds_write_bandwidth_gbps=28.0,
        gds_write_latency_ms=0.05,
        bandwidth_efficiency=1.0,
    )
    size_bytes = 4096
    bandwidth_bytes_per_ms = (28.0 * 1e9) / (8.0 * 1e3)
    expected = 0.05 + size_bytes / bandwidth_bytes_per_ms
    assert predictor.get_gds_store_time_ms(
        num_blocks=1, bytes_per_block=size_bytes
    ) == pytest.approx(expected, rel=1e-9)


def test_gds_transfer_larger_than_pool_is_chunked_serially() -> None:
    predictor = _predictor(
        gds_read_bandwidth_gbps=56.0,
        gds_read_latency_ms=1.0,
        gds_buffer_pool_mb=1.0,  # 1 MiB chunks
        bandwidth_efficiency=1.0,
    )
    # 3 MiB transfer -> 3 serial chunks, each paying fixed latency.
    size_bytes = 3 * 1024 * 1024
    single = predictor.get_gds_load_time_ms(
        num_blocks=1, bytes_per_block=size_bytes
    )
    # Manually: 3 chunks of 1 MiB.
    bandwidth_bytes_per_ms = (56.0 * 1e9) / (8.0 * 1e3)
    per_chunk = 1.0 + (1024 * 1024) / bandwidth_bytes_per_ms
    assert single == pytest.approx(3 * per_chunk, rel=1e-9)


def test_gds_concurrency_divides_bandwidth() -> None:
    predictor = _predictor(
        gds_read_bandwidth_gbps=56.0,
        gds_read_latency_ms=0.0,
        bandwidth_efficiency=1.0,
    )
    size_bytes = 4096
    bandwidth_bytes_per_ms = (56.0 * 1e9) / (8.0 * 1e3)
    serial = size_bytes / bandwidth_bytes_per_ms
    concurrent = predictor.get_gds_load_time_ms(
        num_blocks=1, bytes_per_block=size_bytes, concurrency=2
    )
    assert concurrent == pytest.approx(serial * 2, rel=1e-9)


def test_gds_layer_load_time_divides_by_layers() -> None:
    predictor = _predictor(
        gds_read_bandwidth_gbps=56.0,
        gds_read_latency_ms=0.0,
        bandwidth_efficiency=1.0,
    )
    bytes_per_block = 8 * 4096
    bandwidth_bytes_per_ms = (56.0 * 1e9) / (8.0 * 1e3)
    per_layer = 4096 / bandwidth_bytes_per_ms
    actual = predictor.get_gds_layer_load_time_ms(
        num_blocks=1, bytes_per_block=bytes_per_block, num_layers=8
    )
    assert actual == pytest.approx(per_layer, rel=1e-9)


# ---------------------------------------------------------------------------
# TieredCacheManager: GDS single-segment state machine
# ---------------------------------------------------------------------------


def _store_ssd_ready(manager: TieredCacheManager, hashes) -> None:
    storing = manager.begin_store(hashes, KVCacheTier.SSD)
    manager.complete_store(storing, KVCacheTier.SSD)


def test_gds_load_complete_keeps_ssd_copy_and_creates_no_cpu_copy() -> None:
    manager = _make_manager(num_cpu_blocks=2, num_ssd_blocks=2)
    _store_ssd_ready(manager, ["h1"])
    loaded = manager.begin_ssd_load(["h1"])
    assert loaded == ["h1"]
    assert manager.lookup_tier("h1", KVCacheTier.SSD) == TierLookupResult.HIT_PENDING
    assert manager.num_cpu_used_blocks == 0
    manager.on_gds_load_complete(["h1"])
    assert manager.lookup_tier("h1", KVCacheTier.SSD) == TierLookupResult.HIT
    # GDS never promotes a CPU copy.
    assert manager.num_cpu_used_blocks == 0
    record = manager._records["h1"][KVCacheTier.SSD]
    assert record.state == TierBlockState.READY
    assert record.ref_cnt == 0


def test_gds_load_layerwise_pins_until_final_layer() -> None:
    manager = _make_manager(num_cpu_blocks=0, num_ssd_blocks=2)
    _store_ssd_ready(manager, ["h1"])
    loaded = manager.begin_ssd_load(["h1"], num_layers=4)
    assert loaded == ["h1"]
    manager.on_gds_load_complete(["h1"], layer_id=0, num_layers=4)
    assert manager.lookup_tier("h1", KVCacheTier.SSD) == TierLookupResult.HIT_PENDING
    manager.on_gds_load_complete(["h1"], layer_id=1, num_layers=4)
    manager.on_gds_load_complete(["h1"], layer_id=2, num_layers=4)
    assert manager.lookup_tier("h1", KVCacheTier.SSD) == TierLookupResult.HIT_PENDING
    manager.on_gds_load_complete(["h1"], layer_id=3, num_layers=4)
    assert manager.lookup_tier("h1", KVCacheTier.SSD) == TierLookupResult.HIT
    record = manager._records["h1"][KVCacheTier.SSD]
    assert record.ref_cnt == 0


def test_gds_load_failure_rolls_back_to_ready() -> None:
    manager = _make_manager(num_cpu_blocks=0, num_ssd_blocks=2)
    _store_ssd_ready(manager, ["h1"])
    manager.begin_ssd_load(["h1"])
    manager.on_ssd_load_failed(["h1"])
    assert manager.lookup_tier("h1", KVCacheTier.SSD) == TierLookupResult.HIT


# ---------------------------------------------------------------------------
# GdsIoBudget: registered GPU pool
# ---------------------------------------------------------------------------


def test_budget_reserves_and_releases() -> None:
    budget = GdsIoBudget(pool_bytes=1024 * 1024)
    assert budget.try_reserve(512 * 1024)
    assert budget.try_reserve(512 * 1024)
    assert not budget.try_reserve(1)
    assert budget.queued_attempts == 1
    budget.release(512 * 1024)
    assert budget.try_reserve(1)
    budget.release(512 * 1024)
    budget.release(1)
    assert budget.in_flight_bytes == 0
    assert budget.peak_usage_bytes == 1024 * 1024


def test_budget_transfer_larger_than_pool_reserves_pool() -> None:
    budget = GdsIoBudget(pool_bytes=1024 * 1024)
    # Chunked serially: only the pool-sized piece is in flight at once.
    assert budget.try_reserve(5 * 1024 * 1024)
    assert budget.in_flight_bytes == 1024 * 1024
    assert not budget.try_reserve(1)
    budget.release(5 * 1024 * 1024)
    assert budget.in_flight_bytes == 0


def test_budget_stats() -> None:
    budget = GdsIoBudget(pool_bytes=1024 * 1024)
    budget.try_reserve(1024 * 1024)
    stats = budget.make_stats()
    assert stats["pool_bytes"] == 1024 * 1024
    assert stats["peak_usage_mb"] == pytest.approx(1.0, rel=1e-9)
    assert stats["admitted_transfers"] == 1


# ---------------------------------------------------------------------------
# Flat CLI surface
# ---------------------------------------------------------------------------


def test_flat_cli_surface_generates_gds_flags() -> None:
    from frontier.config.flat_dataclass import create_flat_dataclass

    FlatClass = create_flat_dataclass(_GdsMultiLevelCacheConfigWrapper)
    flat = FlatClass(
        multi_level_cache_config_type="analytical",
        analytical_multi_level_cache_config_ssd_capacity_gb=8.0,
        analytical_multi_level_cache_config_ssd_io_mode="gds",
        analytical_multi_level_cache_config_gds_read_bandwidth_gbps=56.0,
        analytical_multi_level_cache_config_gds_buffer_pool_mb=256.0,
    )
    reconstructed = flat.reconstruct_original_dataclass()
    config = reconstructed.multi_level_cache_config
    assert isinstance(config, AnalyticalMultiLevelCacheConfig)
    assert config.ssd_io_mode == "gds"
    assert config.gds_read_bandwidth_gbps == 56.0
    assert config.gds_buffer_pool_mb == 256.0
