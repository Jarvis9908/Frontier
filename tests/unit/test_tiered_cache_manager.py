#!/usr/bin/env python3
from __future__ import annotations

import pytest

from frontier.config.multi_level_cache_config import AnalyticalMultiLevelCacheConfig
from frontier.kv_cache.tiered_cache_manager import (
    KVCacheTier,
    TierBlockState,
    TierLookupResult,
    TieredCacheManager,
)


def _make_manager(
    num_cpu_blocks: int = 4,
    bytes_per_block: int = 100,
    num_ssd_blocks: int = 0,
) -> TieredCacheManager:
    return TieredCacheManager(
        config=AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=1.0),
        num_cpu_blocks=num_cpu_blocks,
        bytes_per_block=bytes_per_block,
        num_ssd_blocks=num_ssd_blocks,
    )


def test_lookup_miss_when_empty() -> None:
    manager = _make_manager()
    assert manager.lookup("h1") == TierLookupResult.MISS
    assert manager.cpu_lookup_count == 1  # probe counted even on miss
    assert manager.cpu_hit_count == 0


def test_store_then_lookup_hit() -> None:
    manager = _make_manager()
    storing = manager.begin_store(["h1"])
    assert storing == ["h1"]
    # WRITING is pending, not ready
    assert manager.lookup("h1") == TierLookupResult.HIT_PENDING
    manager.complete_store(["h1"])
    assert manager.lookup("h1") == TierLookupResult.HIT
    assert manager.cpu_hit_count == 1
    assert manager.store_count == 1


def test_begin_store_dedupes_ready_and_writing() -> None:
    manager = _make_manager()
    assert manager.begin_store(["h1"]) == ["h1"]
    assert manager.begin_store(["h1", "h2"]) == ["h2"]
    assert manager.lookup("h1") == TierLookupResult.HIT_PENDING
    manager.complete_store(["h1", "h2"])
    assert manager.begin_store(["h1", "h2", "h3"]) == ["h3"]


def test_lru_eviction_when_capacity_full() -> None:
    manager = _make_manager(num_cpu_blocks=2)
    manager.complete_store(manager.begin_store(["h1"]))
    manager.complete_store(manager.begin_store(["h2"]))
    assert manager.num_cpu_used_blocks == 2

    # Touch h1 so h2 becomes the LRU victim.
    manager.touch(["h1"], KVCacheTier.CPU)
    assert manager.begin_store(["h3"]) == ["h3"]
    assert manager.evict_count == 1
    assert manager.lookup("h2") == TierLookupResult.MISS
    assert manager.lookup("h1") == TierLookupResult.HIT
    assert manager.lookup("h3") == TierLookupResult.HIT_PENDING


def test_writing_records_are_not_evictable() -> None:
    manager = _make_manager(num_cpu_blocks=1)
    assert manager.begin_store(["h1"]) == ["h1"]
    # CPU is full but the only record is WRITING -> store fails, no eviction.
    assert manager.begin_store(["h2"]) == []
    assert manager.store_failure_count == 1
    assert manager.evict_count == 0
    manager.complete_store(["h1"])
    assert manager.begin_store(["h2"]) == ["h2"]


def test_complete_store_failure_rolls_back() -> None:
    manager = _make_manager()
    storing = manager.begin_store(["h1"])
    manager.complete_store(storing, success=False)
    assert manager.lookup("h1") == TierLookupResult.MISS
    assert manager.num_cpu_used_blocks == 0
    assert manager.store_count == 0


def test_stats_and_usage() -> None:
    manager = _make_manager(num_cpu_blocks=4)
    manager.complete_store(manager.begin_store(["h1", "h2"]))
    stats = manager.make_stats()
    assert stats["cpu_used_blocks"] == 2
    assert stats["store_count"] == 2
    assert stats["cpu_capacity_blocks"] == 4
    assert manager.cpu_usage == 0.5
    record = manager._records["h1"][KVCacheTier.CPU]
    assert record.state == TierBlockState.READY
    assert record.size_bytes == 100


def test_ssd_store_and_lookup_hit() -> None:
    manager = _make_manager(num_ssd_blocks=4)
    storing = manager.begin_store(["h1"], KVCacheTier.SSD)
    assert storing == ["h1"]
    assert manager.lookup("h1") == TierLookupResult.HIT_PENDING
    manager.complete_store(["h1"], KVCacheTier.SSD)
    # No CPU copy -> SSD hit
    assert manager.lookup("h1") == TierLookupResult.HIT
    assert manager.ssd_hit_count == 1


def test_ssd_lru_eviction_is_independent_of_cpu() -> None:
    manager = _make_manager(num_cpu_blocks=2, num_ssd_blocks=1)
    manager.complete_store(manager.begin_store(["h1"]), KVCacheTier.CPU)
    manager.complete_store(manager.begin_store(["h2"]), KVCacheTier.CPU)
    manager.complete_store(manager.begin_store(["h1"]), KVCacheTier.SSD)
    # SSD full: storing h2 evicts h1 from SSD only; CPU copies remain.
    manager.begin_store(["h2"], KVCacheTier.SSD)
    manager.complete_store(["h2"], KVCacheTier.SSD)
    assert manager.lookup("h1") == TierLookupResult.HIT  # CPU hit
    assert manager.num_used_blocks(KVCacheTier.SSD) == 1


def test_two_stage_ssd_load_promotes_cpu_copy() -> None:
    manager = _make_manager(num_cpu_blocks=2, num_ssd_blocks=2)
    manager.complete_store(
        manager.begin_store(["h1"], KVCacheTier.SSD), KVCacheTier.SSD
    )

    assert manager.begin_ssd_load(["h1"]) == ["h1"]
    assert manager.lookup("h1") == TierLookupResult.HIT_PENDING

    ok, failed = manager.on_ssd_to_cpu_complete(["h1"])
    assert ok == ["h1"]
    assert failed == []
    # SSD copy retained, CPU promotion copy created
    assert manager.lookup("h1") == TierLookupResult.HIT
    assert manager.num_used_blocks(KVCacheTier.CPU) == 1
    assert manager.num_used_blocks(KVCacheTier.SSD) == 1

    assert manager.begin_cpu_load(["h1"]) == ["h1"]
    manager.on_cpu_load_complete(["h1"])
    cpu_record = manager._records["h1"][KVCacheTier.CPU]
    assert cpu_record.state == TierBlockState.READY
    assert cpu_record.ref_cnt == 0


def test_ssd_load_promotion_fails_when_cpu_full_of_writing() -> None:
    manager = _make_manager(num_cpu_blocks=1, num_ssd_blocks=1)
    manager.complete_store(
        manager.begin_store(["h2"], KVCacheTier.SSD), KVCacheTier.SSD
    )
    # Fill the single CPU slot with an in-flight write (not evictable).
    manager.begin_store(["h1"], KVCacheTier.CPU)
    manager.begin_ssd_load(["h2"])
    ok, failed = manager.on_ssd_to_cpu_complete(["h2"])
    assert ok == []
    assert failed == ["h2"]
    # SSD copy rolled back to READY for retry.
    assert manager.lookup("h2") == TierLookupResult.HIT


def test_store_threshold_filters_cold_blocks() -> None:
    manager = TieredCacheManager(
        config=AnalyticalMultiLevelCacheConfig(
            cpu_capacity_gb=1.0, store_threshold=2
        ),
        num_cpu_blocks=4,
        bytes_per_block=100,
    )
    # h1 looked up twice, h2 never looked up.
    manager.lookup("h1")
    manager.lookup("h1")
    assert manager.begin_store(["h1", "h2"]) == ["h1"]


def test_unique_blocks_count_once_across_tiers() -> None:
    manager = _make_manager(num_cpu_blocks=4, num_ssd_blocks=4)
    manager.complete_store(manager.begin_store(["h1"]), KVCacheTier.CPU)
    manager.complete_store(manager.begin_store(["h1"]), KVCacheTier.SSD)
    manager.complete_store(manager.begin_store(["h2"]), KVCacheTier.SSD)
    # Promotion copies must not add to unique count.
    manager.begin_ssd_load(["h2"])
    manager.on_ssd_to_cpu_complete(["h2"])

    assert manager.unique_blocks == 2
    assert manager.unique_bytes == 200
