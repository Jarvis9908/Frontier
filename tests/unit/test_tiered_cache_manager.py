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


def _make_manager(num_cpu_blocks: int = 4, bytes_per_block: int = 100) -> TieredCacheManager:
    return TieredCacheManager(
        config=AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=1.0),
        num_cpu_blocks=num_cpu_blocks,
        bytes_per_block=bytes_per_block,
    )


def test_lookup_miss_when_empty() -> None:
    manager = _make_manager()
    assert manager.lookup("h1") == TierLookupResult.MISS
    assert manager.cpu_lookup_count == 0  # miss before any record does not count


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
    manager.touch(["h1"])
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
