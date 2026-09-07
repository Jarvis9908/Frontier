from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import ceil
from collections import defaultdict
from typing import Optional

from frontier.entities.request import Request
from frontier.kv_cache.kv_cache_block import KVCacheBlock
from frontier.kv_cache.kv_cache_block_pool import BlockPool
from frontier.kv_cache.tiered_cache_manager import (
    TierLookupResult,
    TieredCacheManager,
)
from frontier.kv_cache.types import PrefixLookupResult


@dataclass
class PrefixCacheStats:
    reset: bool = False
    requests: int = 0
    queries: int = 0
    hits: int = 0


class KVCacheManager:
    def __init__(
        self,
        block_size: int,
        num_gpu_blocks: int,
        enable_caching: bool,
        caching_hash_algo: str,
        num_preallocate_tokens: int,
        multi_level_cache: Optional[TieredCacheManager] = None,
        multi_level_cache_domains: Optional[dict] = None,
        rps_pool: Optional[object] = None,
    ) -> None:
        self.block_size = int(block_size)
        self.num_gpu_blocks = int(num_gpu_blocks)
        self.enable_caching = bool(enable_caching)
        self.caching_hash_algo = str(caching_hash_algo)
        self.num_preallocate_tokens = int(num_preallocate_tokens)
        self.num_preallocate_blocks = (
            ceil(self.num_preallocate_tokens / self.block_size)
            if self.num_preallocate_tokens > 0
            else 0
        )
        self.block_pool = BlockPool(self.num_gpu_blocks, self.enable_caching)
        self.multi_level_cache = multi_level_cache
        self.multi_level_cache_domains = dict(multi_level_cache_domains or {})
        self._rps_pool = rps_pool
        self.req_to_blocks: defaultdict[int, list[KVCacheBlock]] = defaultdict(list)
        self.num_cached_blocks: dict[int, int] = {}
        self._newly_cached_block_hashes: defaultdict[int, list] = defaultdict(list)
        self._pending_load_hashes: set = set()
        self._pending_load_blocks: dict = {}
        self.prefix_cache_stats = PrefixCacheStats()

    @property
    def usage(self) -> float:
        return self.block_pool.get_usage()

    @property
    def num_used_blocks(self) -> int:
        return self.block_pool.get_num_used_blocks()

    def get_num_blocks_for_request(self, request: Request) -> int:
        return len(self.req_to_blocks.get(request.id, []))

    def make_prefix_cache_stats(self) -> PrefixCacheStats:
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def _get_request_block_hashes(self, request: Request) -> list[int]:
        return list(request.block_hash_ids or [])

    def _get_multi_level_cache(
        self, request: Request
    ) -> Optional[TieredCacheManager]:
        if self.multi_level_cache_domains:
            return self.multi_level_cache_domains.get(
                getattr(request, "cache_domain_id", 0)
            )
        return self.multi_level_cache

    def get_computed_blocks(self, request: Request) -> tuple[list[KVCacheBlock], int]:
        if not self.enable_caching:
            return [], 0

        block_hashes = self._get_request_block_hashes(request)
        computed_blocks: list[KVCacheBlock] = []
        force_rps_prefix_lookup = bool(
            getattr(request, "force_rps_prefix_lookup", False)
        )
        for block_hash in block_hashes:
            cached_block = (
                None
                if force_rps_prefix_lookup
                else self.block_pool.get_cached_block(block_hash)
            )
            if cached_block is None:
                break
            computed_blocks.append(cached_block)

        self.prefix_cache_stats.requests += 1
        self.prefix_cache_stats.queries += len(block_hashes)
        self.prefix_cache_stats.hits += len(computed_blocks)
        return computed_blocks, len(computed_blocks) * self.block_size

    def lookup_prefix_blocks(self, request: Request) -> PrefixLookupResult:
        """Multi-tier prefix lookup: GPU pool first, then lower tiers.

        Returns contiguous GPU blocks followed by contiguous CPU hashes; the
        scan stops at the first hash that is missing in every tier.

        A request carrying ``force_rps_prefix_lookup`` is an experiment-only
        source-selection override: GPU lookup is skipped so an already
        populated lower-tier copy (normally RPS in the SSD study) is used.
        This does not change GPU capacity or eviction behavior.
        """
        if not self.enable_caching:
            return PrefixLookupResult()

        block_hashes = self._get_request_block_hashes(request)
        gpu_blocks: list[KVCacheBlock] = []
        cpu_hashes: list = []
        ssd_hashes: list = []
        rps_hashes: list = []
        pending_tokens = 0
        force_rps_prefix_lookup = bool(
            getattr(request, "force_rps_prefix_lookup", False)
        )

        for block_hash in block_hashes:
            cached_block = (
                None
                if force_rps_prefix_lookup
                else self.block_pool.get_cached_block(block_hash)
            )
            if cached_block is not None:
                if block_hash in self._pending_load_hashes:
                    pending_tokens += self.block_size
                    break
                gpu_blocks.append(cached_block)
                continue

            multi_level_cache = self._get_multi_level_cache(request)
            if multi_level_cache is not None:
                from frontier.kv_cache.tiered_cache_manager import KVCacheTier

                if not force_rps_prefix_lookup:
                    cpu_result = multi_level_cache.lookup_tier(
                        block_hash, KVCacheTier.CPU
                    )
                    if cpu_result == TierLookupResult.HIT:
                        cpu_hashes.append(block_hash)
                        continue
                    if cpu_result == TierLookupResult.HIT_PENDING:
                        pending_tokens += self.block_size
                        break
                    ssd_result = multi_level_cache.lookup_tier(
                        block_hash, KVCacheTier.SSD
                    )
                    if ssd_result == TierLookupResult.HIT:
                        ssd_hashes.append(block_hash)
                        continue
                    if ssd_result == TierLookupResult.HIT_PENDING:
                        pending_tokens += self.block_size
                        break
                rps_result = TierLookupResult.MISS
                if self._rps_pool is not None:
                    server_id = self._rps_pool.resolve_server_id(request)
                    rps_manager = self._rps_pool.server(server_id)
                    if rps_manager is not None:
                        rps_result = rps_manager.lookup_tier(
                            block_hash, KVCacheTier.RPS
                        )
                if rps_result == TierLookupResult.HIT:
                    rps_hashes.append(block_hash)
                    continue
                if rps_result == TierLookupResult.HIT_PENDING:
                    pending_tokens += self.block_size
                    break
            break

        self.prefix_cache_stats.requests += 1
        self.prefix_cache_stats.queries += len(block_hashes)
        self.prefix_cache_stats.hits += (
            len(gpu_blocks) + len(cpu_hashes) + len(ssd_hashes) + len(rps_hashes)
        )
        return PrefixLookupResult(
            gpu_blocks=gpu_blocks,
            gpu_tokens=len(gpu_blocks) * self.block_size,
            cpu_tokens=len(cpu_hashes) * self.block_size,
            ssd_tokens=len(ssd_hashes) * self.block_size,
            rps_tokens=len(rps_hashes) * self.block_size,
            pending_tokens=pending_tokens,
            cpu_hashes=cpu_hashes,
            ssd_hashes=ssd_hashes,
            rps_hashes=rps_hashes,
        )

    def on_load_complete(
        self, hashes: list, success: bool = True
    ) -> None:
        """Finalize lower-tier loads (async path).

        On success the GPU blocks keep their hashes (already assigned at
        allocation) and the pending gate is removed. On failure the pending
        GPU hashes are reset so the tokens are recomputed on re-admission.
        """
        for block_hash in hashes:
            self._pending_load_hashes.discard(block_hash)
            block = self._pending_load_blocks.pop(block_hash, None)
            if not success and block is not None:
                self.block_pool._maybe_evict_cached_block(block)

    def take_newly_cached_block_hashes(self, request: Request) -> list:
        """Drain hashes of blocks that became full/cacheable since the last
        drain for ``request`` (used to trigger write-through stores)."""
        return list(self._newly_cached_block_hashes.pop(request.id, []))

    def _get_num_new_blocks_required(
        self,
        request: Request,
        num_tokens: int,
        new_computed_blocks: Optional[list[KVCacheBlock]] = None,
        num_external_computed_tokens: int = 0,
    ) -> int:
        if num_tokens <= 0:
            raise ValueError("num_tokens must be > 0")

        computed_blocks = new_computed_blocks or []
        num_computed_tokens = int(request.num_processed_tokens) + len(
            computed_blocks
        ) * self.block_size
        num_required_blocks = ceil(
            (
                num_computed_tokens
                + num_external_computed_tokens
                + num_tokens
            )
            / self.block_size
        )
        current_blocks = self.req_to_blocks[request.id]
        return num_required_blocks - len(current_blocks) - len(computed_blocks)

    def can_allocate_slots(
        self,
        request: Request,
        num_tokens: int,
        new_computed_blocks: Optional[list[KVCacheBlock]] = None,
        num_external_computed_tokens: int = 0,
    ) -> bool:
        num_new_blocks = self._get_num_new_blocks_required(
            request,
            num_tokens,
            new_computed_blocks,
            num_external_computed_tokens,
        )
        evictable_computed_blocks = sum(
            1 for block in (new_computed_blocks or []) if block.ref_cnt == 0
        )
        return num_new_blocks <= (
            self.block_pool.get_num_free_blocks() - evictable_computed_blocks
        )

    def allocate_slots(
        self,
        request: Request,
        num_tokens: int,
        new_computed_blocks: Optional[list[KVCacheBlock]] = None,
        num_external_computed_tokens: int = 0,
        register_pending_load: bool = False,
    ) -> Optional[list[KVCacheBlock]]:
        computed_blocks = list(new_computed_blocks or [])
        if not self.can_allocate_slots(
            request,
            num_tokens,
            computed_blocks,
            num_external_computed_tokens,
        ):
            return None

        if self.enable_caching:
            self.block_pool.touch(computed_blocks)
        elif computed_blocks:
            raise ValueError(
                "Computed prefix blocks are not allowed when prefix caching is disabled."
            )

        num_new_blocks = self._get_num_new_blocks_required(
            request,
            num_tokens,
            computed_blocks,
            num_external_computed_tokens,
        )
        request_blocks = self.req_to_blocks[request.id]
        request_blocks.extend(computed_blocks)
        if num_new_blocks > 0:
            num_new_blocks = min(
                num_new_blocks + self.num_preallocate_blocks,
                self.block_pool.get_num_free_blocks(),
            )
            new_blocks = self.block_pool.get_new_blocks(num_new_blocks)
            request_blocks.extend(new_blocks)
        else:
            new_blocks = []

        if not self.enable_caching:
            return new_blocks

        num_computed_tokens = int(request.num_processed_tokens) + len(
            computed_blocks
        ) * self.block_size
        num_full_blocks = (
            num_computed_tokens + num_external_computed_tokens + num_tokens
        ) // self.block_size
        num_cached_blocks = self.num_cached_blocks.get(request.id, len(computed_blocks))
        self.block_pool.cache_full_blocks(
            blocks=request_blocks,
            block_hashes=self._get_request_block_hashes(request),
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=num_full_blocks,
        )
        newly_cached = [
            block.block_hash
            for block in request_blocks[num_cached_blocks:num_full_blocks]
            if block.block_hash is not None
        ]
        if newly_cached:
            self._newly_cached_block_hashes[request.id].extend(newly_cached)
        self.num_cached_blocks[request.id] = num_full_blocks

        if register_pending_load and num_external_computed_tokens > 0:
            block_hashes = self._get_request_block_hashes(request)
            num_external_blocks = ceil(
                num_external_computed_tokens / self.block_size
            )
            external_start = len(computed_blocks)
            for offset in range(num_external_blocks):
                block_index = external_start + offset
                if block_index >= len(request_blocks):
                    break
                block_hash = block_hashes[block_index]
                if block_hash is None:
                    continue
                self._pending_load_hashes.add(block_hash)
                self._pending_load_blocks[block_hash] = request_blocks[block_index]
        return new_blocks

    def free(self, request: Request) -> None:
        request_blocks = self.req_to_blocks.pop(request.id, [])
        if request_blocks:
            self.block_pool.free_blocks(reversed(request_blocks))
        self.num_cached_blocks.pop(request.id, None)

    def free_block_hashes(self, request: Request) -> None:
        self.num_cached_blocks.pop(request.id, None)
