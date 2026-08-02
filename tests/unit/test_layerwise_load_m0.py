#!/usr/bin/env python3
"""M0 unit tests: layerwise config, per-layer transfer time, tier progress."""
from __future__ import annotations

import pytest

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
)
from frontier.kv_cache.tiered_cache_manager import (
    KVCacheTier,
    TierBlockState,
    TieredCacheManager,
)
from frontier.kv_cache_transfer.analytical_tier_transfer_predictor import (
    AnalyticalTierTransferPredictor,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_layerwise_config_defaults_off_and_backward_compatible() -> None:
    config = AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0)
    assert config.enable_layerwise_load is False
    assert config.load_pipeline_depth == 2
    assert config.load_compute_interference_factor == 0.0


def test_layerwise_config_requires_async_load() -> None:
    with pytest.raises(ValueError, match="enable_layerwise_load"):
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0,
            enable_layerwise_load=True,
            enable_async_load=False,
        )


def test_layerwise_config_validates_depth_and_interference() -> None:
    with pytest.raises(ValueError, match="load_pipeline_depth"):
        AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0, load_pipeline_depth=0)
    with pytest.raises(ValueError, match="load_compute_interference_factor"):
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0, load_compute_interference_factor=-0.1
        )
    with pytest.raises(ValueError, match="load_compute_interference_factor"):
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0, load_compute_interference_factor=1.5
        )
    assert (
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0,
            enable_layerwise_load=True,
            load_pipeline_depth=1,
            load_compute_interference_factor=0.3,
        ).enable_layerwise_load
        is True
    )


# ---------------------------------------------------------------------------
# Per-layer transfer time
# ---------------------------------------------------------------------------


def _predictor(**overrides) -> AnalyticalTierTransferPredictor:
    return AnalyticalTierTransferPredictor(
        AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=8.0, bandwidth_efficiency=1.0, **overrides
        )
    )


def test_layer_load_time_uses_per_layer_bytes() -> None:
    predictor = _predictor()
    # 64 Gbps = 8e6 bytes/ms; 4 blocks * 1024 B/block / 8 layers = 512 B.
    expected = 0.05 + 512.0 / 8e6
    got = predictor.get_layer_load_time_ms(4, 1024, 8)
    assert got == pytest.approx(expected, rel=1e-12)


def test_layer_load_time_legacy_equals_whole_block_when_one_layer() -> None:
    predictor = _predictor()
    assert predictor.get_layer_load_time_ms(4, 1024, 1) == pytest.approx(
        predictor.get_load_time_ms(4, 1024), rel=1e-12
    )


def test_layer_load_time_scales_with_concurrency() -> None:
    predictor = _predictor()
    single = predictor.get_layer_load_time_ms(4, 1024, 8, concurrency=1)
    contended = predictor.get_layer_load_time_ms(4, 1024, 8, concurrency=2)
    assert (contended - 0.05) == pytest.approx((single - 0.05) * 2.0, rel=1e-12)


def test_ssd_layer_load_time_uses_ssd_link() -> None:
    predictor = _predictor()
    expected = 0.1 + 512.0 / (7.0 * 1e9 / 8.0 / 1e3)
    assert predictor.get_ssd_to_cpu_layer_load_time_ms(
        4, 1024, 8
    ) == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# TieredCacheManager layer progress
# ---------------------------------------------------------------------------


def _make_manager(
    num_cpu_blocks: int = 8, num_ssd_blocks: int = 8
) -> TieredCacheManager:
    return TieredCacheManager(
        config=AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=8.0),
        num_cpu_blocks=num_cpu_blocks,
        num_ssd_blocks=num_ssd_blocks,
        bytes_per_block=1024,
    )


def _seed_cpu_full(manager: TieredCacheManager, block_hash) -> None:
    storing = manager.begin_store([block_hash], KVCacheTier.CPU)
    manager.complete_store(storing, KVCacheTier.CPU)


def _seed_ssd_full(manager: TieredCacheManager, block_hash) -> None:
    storing = manager.begin_store([block_hash], KVCacheTier.SSD)
    manager.complete_store(storing, KVCacheTier.SSD)


def test_cpu_load_stays_loading_until_last_layer() -> None:
    manager = _make_manager()
    _seed_cpu_full(manager, "h1")
    loaded = manager.begin_cpu_load(["h1"], num_layers=3)
    assert loaded == ["h1"]

    record = manager._record("h1", KVCacheTier.CPU)
    assert record is not None
    assert record.state == TierBlockState.LOADING
    assert record.layer_progress == 0
    assert record.num_layers == 3

    manager.on_cpu_load_complete(["h1"], layer_id=0, num_layers=3)
    assert record.state == TierBlockState.LOADING
    assert record.layer_progress == 1

    manager.on_cpu_load_complete(["h1"], layer_id=1, num_layers=3)
    assert record.state == TierBlockState.LOADING
    assert record.layer_progress == 2

    manager.on_cpu_load_complete(["h1"], layer_id=2, num_layers=3)
    assert record.state == TierBlockState.READY
    assert record.ref_cnt == 0
    assert record.layer_progress == 3
    assert manager.lookup_tier("h1", KVCacheTier.CPU).name == "HIT"


def test_cpu_load_legacy_single_call_completes() -> None:
    manager = _make_manager()
    _seed_cpu_full(manager, "h1")
    manager.begin_cpu_load(["h1"])  # num_layers defaults to 1
    manager.on_cpu_load_complete(["h1"])
    record = manager._record("h1", KVCacheTier.CPU)
    assert record is not None
    assert record.state == TierBlockState.READY
    assert record.layer_progress == 1


def test_partial_load_is_hit_pending() -> None:
    manager = _make_manager()
    _seed_cpu_full(manager, "h1")
    manager.begin_cpu_load(["h1"], num_layers=4)
    manager.on_cpu_load_complete(["h1"], layer_id=0, num_layers=4)
    assert manager.lookup_tier("h1", KVCacheTier.CPU).name == "HIT_PENDING"


def test_ssd_to_cpu_layerwise_promotes_partial_cpu_copy() -> None:
    manager = _make_manager()
    _seed_ssd_full(manager, "h1")
    manager.begin_ssd_load(["h1"], num_layers=3)

    ok, failed = manager.on_ssd_to_cpu_complete(["h1"], layer_id=0, num_layers=3)
    assert ok == ["h1"]
    assert failed == []
    ssd = manager._record("h1", KVCacheTier.SSD)
    cpu = manager._record("h1", KVCacheTier.CPU)
    assert ssd is not None and ssd.state == TierBlockState.LOADING
    assert cpu is not None and cpu.state == TierBlockState.LOADING
    assert cpu.layer_progress == 1
    assert cpu.num_layers == 3
    # SSD+CPU partial -> HIT_PENDING (no duplicate load can be issued)
    assert manager.lookup_tier("h1", KVCacheTier.SSD).name == "HIT_PENDING"
    assert manager.lookup_tier("h1", KVCacheTier.CPU).name == "HIT_PENDING"

    manager.on_ssd_to_cpu_complete(["h1"], layer_id=1, num_layers=3)
    assert cpu.layer_progress == 2
    assert manager.lookup_tier("h1", KVCacheTier.CPU).name == "HIT_PENDING"

    ok, failed = manager.on_ssd_to_cpu_complete(["h1"], layer_id=2, num_layers=3)
    assert ok == ["h1"]
    assert ssd.state == TierBlockState.READY
    assert cpu.state == TierBlockState.READY
    assert cpu.layer_progress == 3
    assert manager.lookup_tier("h1", KVCacheTier.CPU).name == "HIT"


def test_eviction_skips_partial_loading_blocks() -> None:
    manager = _make_manager(num_cpu_blocks=2, num_ssd_blocks=0)
    _seed_cpu_full(manager, "h1")
    _seed_cpu_full(manager, "h2")
    # Pin h1 with an in-flight layerwise load.
    manager.begin_cpu_load(["h1"], num_layers=8)
    manager.on_cpu_load_complete(["h1"], layer_id=0, num_layers=8)

    # A new promotion must evict a full READY block (h2), never the partial h1.
    ok, failed = manager.on_ssd_to_cpu_complete(["h3"], layer_id=0, num_layers=1)
    assert ok == ["h3"]
    assert manager._record("h2", KVCacheTier.CPU) is None
    assert manager._record("h1", KVCacheTier.CPU) is not None
    assert manager._record("h1", KVCacheTier.CPU).state == TierBlockState.LOADING


def test_eviction_fails_when_all_blocks_partial() -> None:
    manager = _make_manager(num_cpu_blocks=1, num_ssd_blocks=1)
    _seed_cpu_full(manager, "h1")
    manager.begin_cpu_load(["h1"], num_layers=8)
    ok, failed = manager.on_ssd_to_cpu_complete(["h2"], layer_id=0, num_layers=1)
    assert ok == []
    assert failed == ["h2"]
