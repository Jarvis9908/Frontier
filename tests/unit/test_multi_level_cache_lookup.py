#!/usr/bin/env python3
from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.config.multi_level_cache_config import AnalyticalMultiLevelCacheConfig
from frontier.kv_cache.base_kv_cache_manager import KVCacheManager
from frontier.kv_cache.rps_pool import RpsPoolState
from frontier.kv_cache.tiered_cache_manager import KVCacheTier, TieredCacheManager


def _make_request(request_id: int, block_hash_ids, num_prefill_tokens: int):
    return SimpleNamespace(
        id=request_id,
        block_hash_ids=list(block_hash_ids),
        num_prefill_tokens=num_prefill_tokens,
        num_processed_tokens=0,
    )


def _make_manager(
    num_gpu_blocks: int = 16,
    num_cpu_blocks: int = 8,
    num_ssd_blocks: int = 0,
) -> KVCacheManager:
    tiered = TieredCacheManager(
        config=AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=1.0),
        num_cpu_blocks=num_cpu_blocks,
        bytes_per_block=100,
        num_ssd_blocks=num_ssd_blocks,
    )
    return KVCacheManager(
        block_size=16,
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
        multi_level_cache=tiered,
    )


def _seed_gpu_block(manager: KVCacheManager, block_hash: int) -> None:
    blocks = manager.block_pool.get_new_blocks(1)
    manager.block_pool.cache_full_blocks(
        blocks=blocks,
        block_hashes=[block_hash],
        num_cached_blocks=0,
        num_full_blocks=1,
    )


def _seed_cpu_block(manager: KVCacheManager, block_hash: int) -> None:
    assert manager.multi_level_cache is not None
    storing = manager.multi_level_cache.begin_store([block_hash])
    manager.multi_level_cache.complete_store(storing)


def test_lookup_without_tier_matches_legacy_gpu_only() -> None:
    manager = KVCacheManager(
        block_size=16,
        num_gpu_blocks=16,
        enable_caching=True,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
        multi_level_cache=None,
    )
    _seed_gpu_block(manager, 11)
    request = _make_request(1, [11, 22], num_prefill_tokens=48)

    result = manager.lookup_prefix_blocks(request)
    legacy_blocks, legacy_tokens = manager.get_computed_blocks(request)

    assert result.gpu_tokens == legacy_tokens
    assert len(result.gpu_blocks) == len(legacy_blocks)
    assert result.cpu_tokens == 0
    assert result.cpu_hashes == []


def test_gpu_then_cpu_contiguous_prefix() -> None:
    manager = _make_manager()
    _seed_gpu_block(manager, 11)
    _seed_cpu_block(manager, 22)
    request = _make_request(1, [11, 22, 33], num_prefill_tokens=48)

    result = manager.lookup_prefix_blocks(request)
    assert len(result.gpu_blocks) == 1
    assert result.gpu_tokens == 16
    assert result.cpu_hashes == [22]
    assert result.cpu_tokens == 16
    assert result.pending_tokens == 0


def test_force_rps_prefix_lookup_bypasses_gpu_and_lower_local_tiers() -> None:
    manager = _make_manager(num_cpu_blocks=8, num_ssd_blocks=8)
    _seed_gpu_block(manager, 11)
    _seed_gpu_block(manager, 22)

    config = AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=0.0,
        ssd_capacity_gb=0.0,
        rps_ssds_per_server=92,
    )
    pool = RpsPoolState(
        config=config,
        num_rps_blocks=8,
        bytes_per_block=100,
        num_servers=1,
    )
    server = pool.server(0)
    assert server is not None
    server.complete_store(
        server.begin_store([11, 22], KVCacheTier.RPS), KVCacheTier.RPS
    )
    manager._rps_pool = pool

    request = _make_request(1, [11, 22, 33], num_prefill_tokens=48)
    request.force_rps_prefix_lookup = True
    result = manager.lookup_prefix_blocks(request)

    assert result.gpu_blocks == []
    assert result.cpu_hashes == []
    assert result.ssd_hashes == []
    assert result.rps_hashes == [11, 22]
    assert result.rps_tokens == 32


def test_cpu_hit_after_gpu_miss_is_not_contiguous() -> None:
    manager = _make_manager()
    _seed_cpu_block(manager, 22)
    request = _make_request(1, [11, 22], num_prefill_tokens=32)

    result = manager.lookup_prefix_blocks(request)
    assert result.gpu_blocks == []
    assert result.cpu_hashes == []
    assert result.cpu_tokens == 0


def test_allocate_slots_with_external_tokens_assigns_hashes_in_order() -> None:
    manager = _make_manager()
    _seed_gpu_block(manager, 11)
    _seed_cpu_block(manager, 22)
    request = _make_request(1, [11, 22, 33], num_prefill_tokens=48)
    result = manager.lookup_prefix_blocks(request)

    allocated = manager.allocate_slots(
        request,
        num_tokens=16,
        new_computed_blocks=result.gpu_blocks,
        num_external_computed_tokens=result.cpu_tokens,
    )
    assert allocated is not None

    request_blocks = manager.req_to_blocks[request.id]
    assert len(request_blocks) == 3
    assert request_blocks[0].block_hash == 11
    assert request_blocks[1].block_hash == 22
    assert request_blocks[2].block_hash == 33

    newly = manager.take_newly_cached_block_hashes(request)
    assert newly == [22, 33]
    assert manager.take_newly_cached_block_hashes(request) == []


def test_can_allocate_slots_requires_external_blocks() -> None:
    manager = _make_manager(num_gpu_blocks=3)
    _seed_gpu_block(manager, 11)
    _seed_cpu_block(manager, 22)
    request = _make_request(1, [11, 22, 33], num_prefill_tokens=48)
    result = manager.lookup_prefix_blocks(request)
    # 3 GPU blocks total: one already holds hash 11, one for external 22,
    # one for new 33 -> exactly fits.
    assert manager.can_allocate_slots(
        request,
        num_tokens=16,
        new_computed_blocks=result.gpu_blocks,
        num_external_computed_tokens=result.cpu_tokens,
    )
    assert not manager.can_allocate_slots(
        request,
        num_tokens=32,
        new_computed_blocks=result.gpu_blocks,
        num_external_computed_tokens=result.cpu_tokens,
    )


def test_ssd_hit_returns_ssd_hashes() -> None:
    manager = _make_manager(num_cpu_blocks=0, num_ssd_blocks=8)
    assert manager.multi_level_cache is not None
    manager.multi_level_cache.complete_store(
        manager.multi_level_cache.begin_store([11], KVCacheTier.SSD),
        KVCacheTier.SSD,
    )
    request = _make_request(1, [11, 22], num_prefill_tokens=32)
    result = manager.lookup_prefix_blocks(request)
    assert result.cpu_hashes == []
    assert result.ssd_hashes == [11]
    assert result.ssd_tokens == 16


def test_pending_load_gate_hides_gpu_block() -> None:
    manager = _make_manager()
    _seed_gpu_block(manager, 11)
    _seed_cpu_block(manager, 22)
    request = _make_request(1, [11, 22, 33], num_prefill_tokens=48)
    result = manager.lookup_prefix_blocks(request)
    assert manager.allocate_slots(
        request,
        num_tokens=16,
        new_computed_blocks=result.gpu_blocks,
        num_external_computed_tokens=result.cpu_tokens,
        register_pending_load=True,
    ) is not None

    # A second request must not see the pending GPU block as a ready hit.
    other = _make_request(2, [11, 22, 33], num_prefill_tokens=48)
    pending_result = manager.lookup_prefix_blocks(other)
    assert len(pending_result.gpu_blocks) == 1  # block 11 is ready
    assert pending_result.pending_tokens == 16
    assert pending_result.cpu_hashes == []

    # After load completes the GPU block becomes visible.
    manager.on_load_complete([22], success=True)
    hit_result = manager.lookup_prefix_blocks(other)
    assert len(hit_result.gpu_blocks) == 3
    assert hit_result.gpu_tokens == 48
    assert hit_result.pending_tokens == 0


def test_domain_routing_isolates_lower_tiers() -> None:
    domain_a = TieredCacheManager(
        config=AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=1.0),
        num_cpu_blocks=8,
        bytes_per_block=100,
    )
    domain_b = TieredCacheManager(
        config=AnalyticalMultiLevelCacheConfig(cpu_capacity_gb=1.0),
        num_cpu_blocks=8,
        bytes_per_block=100,
    )
    domain_a.complete_store(domain_a.begin_store([11]), KVCacheTier.CPU)
    manager = KVCacheManager(
        block_size=16,
        num_gpu_blocks=16,
        enable_caching=True,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
        multi_level_cache_domains={0: domain_a, 1: domain_b},
    )

    request_a = _make_request(1, [11], num_prefill_tokens=16)
    request_a.cache_domain_id = 0
    request_b = _make_request(2, [11], num_prefill_tokens=16)
    request_b.cache_domain_id = 1

    result_a = manager.lookup_prefix_blocks(request_a)
    result_b = manager.lookup_prefix_blocks(request_b)
    assert result_a.cpu_hashes == [11]
    assert result_b.cpu_hashes == []


def test_ssd_only_promotion_uses_transient_staging() -> None:
    """SSD-only: SSD->CPU completion must not require a persistent CPU copy."""
    tiered = TieredCacheManager(
        config=AnalyticalMultiLevelCacheConfig(ssd_capacity_gb=1.0),
        num_cpu_blocks=0,
        num_ssd_blocks=16,
        bytes_per_block=100,
    )
    storing = tiered.begin_store(["h1"], KVCacheTier.SSD)
    assert storing == ["h1"]
    tiered.complete_store(storing, KVCacheTier.SSD)

    assert tiered.begin_ssd_load(["h1"]) == ["h1"]
    ok, failed = tiered.on_ssd_to_cpu_complete(["h1"])
    assert ok == ["h1"]
    assert failed == []
    # No persistent CPU copy is retained (transient host staging only).
    assert tiered._record("h1", KVCacheTier.CPU) is None
    assert tiered.num_used_blocks(KVCacheTier.CPU) == 0
    # The CPU->GPU segment still runs (no records -> no-op) and the SSD
    # copy returns to READY for future hits.
    assert tiered.begin_cpu_load(["h1"]) == []
    tiered.on_cpu_load_complete(["h1"])
    assert tiered._record("h1", KVCacheTier.SSD).state == "ready"
