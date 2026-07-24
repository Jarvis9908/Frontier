from __future__ import annotations

from typing import Optional

from frontier.entities.request import Request
from frontier.kv_cache.base_kv_cache_manager import KVCacheManager
from frontier.kv_cache.kv_cache_block import KVCacheBlock
from frontier.kv_cache.multi_tier_storage import SSDTier


class ReplicaKVCacheManager(KVCacheManager):
    """Replica-level KV cache manager with optional multi-tier (SSD) backing.

    Phase 1 scope (design §1–§5): when the SSD tier is enabled
    (``ssd_capacity_gb > 0``), this manager additionally:

    - **below-hit admission** (§4 / 修订点1): a request whose prefix hashes are
      not in HBM but are present on SSD is admitted with those hashes counted
      as "computed" (carried blocks), so the downstream admission path keeps
      ``num_new_tokens > 0`` and never trips the ``num_tokens must be > 0``
      guard in :meth:`KVCacheManager._get_num_new_blocks_required`.
    - **incremental store** (§3 / 修订点3): after each ``allocate_slots``
      finishes caching full HBM blocks, the newly completed prefill chunk is
      fanned out to SSD via ``next_stored_chunk_idx`` (monotonic, no re-store of
      already-stored hashes, deduped by ``SSDTier.contains``).
    - **LRU eviction** (§2) on the SSD tier using real ``bytes_per_gpu_block``.

    When the SSD tier is disabled (``_ssd_tier is None``), every multi-tier
    code path is short-circuited and behavior is byte-level identical to the
    base :class:`KVCacheManager` (the phase-0 regression exit criterion).

    The public surface (``get_computed_blocks`` / ``can_allocate_slots`` /
    ``allocate_slots`` / ``free`` / ``usage`` / ``num_used_blocks`` /
    ``make_prefix_cache_stats``) preserves the base signatures; multi-tier
    behavior is layered via private helpers and overrides of the same-named
    methods.
    """

    def __init__(
        self,
        block_size: int,
        num_gpu_blocks: int,
        enable_caching: bool,
        caching_hash_algo: str,
        num_preallocate_tokens: int,
        *,
        ssd_tier: Optional[SSDTier] = None,
        offload_prompt_only: bool = True,
        blocks_per_chunk: int = 1,
        enable_gc: bool = False,
    ) -> None:
        super().__init__(
            block_size=block_size,
            num_gpu_blocks=num_gpu_blocks,
            enable_caching=enable_caching,
            caching_hash_algo=caching_hash_algo,
            num_preallocate_tokens=num_preallocate_tokens,
        )
        self._ssd_tier: Optional[SSDTier] = ssd_tier
        self._offload_prompt_only = bool(offload_prompt_only)
        self._blocks_per_chunk = max(1, int(blocks_per_chunk))
        # Phase 1 keeps GC disabled; gate is recorded for the phase-3 wiring.
        self._enable_gc = bool(enable_gc)
        if self._enable_gc and self._ssd_tier is None:
            raise ValueError(
                "ReplicaKVCacheManager: enable_gc=True requires an SSD tier "
                "(ssd_capacity_gb > 0)."
            )
        # Per-request below-hit admission state: request_id -> carried SSD
        # block hashes to allocate as fresh HBM blocks during allocate_slots.
        self._pending_below_hit: dict[int, list[int]] = {}
        # Per-request store cursor: next chunk's first full-block index to store.
        # Monotonic; only advances forward. Popped on free() (SSD content kept).
        self._next_stored_chunk_idx: dict[int, int] = {}
        # Per-request running count of full blocks already cached in HBM, used
        # by _store_completed_chunks to know where the next chunk starts.
        self._stored_full_blocks: dict[int, int] = {}

    # ------------------------------------------------------------------
    # SSD toggle helpers
    # ------------------------------------------------------------------
    @property
    def ssd_tier(self) -> Optional[SSDTier]:
        return self._ssd_tier

    def _is_ssd_enabled(self) -> bool:
        return self._ssd_tier is not None

    # ------------------------------------------------------------------
    # Below-hit admission probe (修订点1)
    # ------------------------------------------------------------------
    def get_below_hit_blocks(self, request: Request) -> tuple[list[int], int]:
        """Probe SSD for prefix hashes not currently cached in HBM.

        Returns ``(below_hit_hashes, below_hit_tokens)`` where
        ``below_hit_hashes`` is the **contiguous prefix** of the request's
        block-hash list that is (a) absent from HBM and (b) present on SSD.
        The probe stops at the first hash that is in neither tier, matching the
        HBM :meth:`get_computed_blocks` early-break semantics so the two probes
        partition the contiguous prefix without overlap: HBM hits first (via
        get_computed_blocks), then SSD below-hits (via this method).

        The returned hash list is consumed both by the admission drop-one fixup
        (which trims one element) and by :meth:`allocate_slots` (which allocates
        fresh HBM blocks for every carried hash). The hashes are also stashed
        via :meth:`set_pending_below_hit` so ``allocate_slots`` can retrieve
        the (possibly trimmed) set.
        """
        if not self._is_ssd_enabled() or not self.enable_caching:
            return [], 0
        assert self._ssd_tier is not None
        block_hashes = self._get_request_block_hashes(request)
        below_hashes: list[int] = []
        for h in block_hashes:
            # Below-hit = not in HBM but in SSD. HBM check mirrors
            # BlockPool.get_cached_block (None means not cached).
            if self.block_pool.get_cached_block(h) is not None:
                # Already in HBM: a normal HBM hit, accounted by
                # get_computed_blocks. Stop to avoid double-counting the same
                # prefix region in both tiers (the prefix is contiguous).
                break
            if self._ssd_tier.contains(h):
                below_hashes.append(int(h))
                continue
            break
        below_tokens = len(below_hashes) * self.block_size
        self._pending_below_hit[request.id] = list(below_hashes)
        return below_hashes, below_tokens

    def set_pending_below_hit(
        self, request: Request, below_hit_hashes: list, below_hit_tokens: int
    ) -> None:
        """Record the (possibly trimmed) below-hit hashes for ``allocate_slots``.

        Called by the scheduler after the admission drop-one fixup, which may
        have trimmed one hash from the probed set. Tolerates either a list of
        ints (hashes) or a list of :class:`KVCacheBlock` (defensive); ints are
        the expected shape from the admission path.
        """
        if not self._is_ssd_enabled():
            self._pending_below_hit.pop(request.id, None)
            return
        hashes: list[int] = []
        for b in below_hit_hashes:
            if isinstance(b, int):
                hashes.append(b)
            elif isinstance(b, KVCacheBlock):
                if b.block_hash is not None:
                    hashes.append(int(b.block_hash))
        self._pending_below_hit[request.id] = hashes

    def _pop_pending_below_hit(self, request: Request) -> list[int]:
        return self._pending_below_hit.pop(request.id, [])

    # ------------------------------------------------------------------
    # Override: allocation with below-hit carry + incremental store
    # ------------------------------------------------------------------
    def can_allocate_slots(
        self,
        request: Request,
        num_tokens: int,
        new_computed_blocks: Optional[list[KVCacheBlock]] = None,
    ) -> bool:
        # When SSD is disabled, behave exactly like the base manager.
        if not self._is_ssd_enabled():
            return super().can_allocate_slots(request, num_tokens, new_computed_blocks)
        # SSD enabled: account for the pending below-hit carry blocks too.
        below_hashes = self._pending_below_hit.get(request.id, [])
        base_ok = super().can_allocate_slots(
            request, num_tokens, new_computed_blocks
        )
        if not base_ok:
            return False
        if below_hashes:
            # Carry blocks need fresh HBM blocks on top of the base reservation.
            num_new_blocks = self._get_num_new_blocks_required(
                request, num_tokens, new_computed_blocks
            )
            evictable = sum(
                1 for b in (new_computed_blocks or []) if b.ref_cnt == 0
            )
            free_after_new = (
                self.block_pool.get_num_free_blocks() - num_new_blocks - evictable
            )
            if len(below_hashes) > free_after_new:
                return False
        return True

    def allocate_slots(
        self,
        request: Request,
        num_tokens: int,
        new_computed_blocks: Optional[list[KVCacheBlock]] = None,
    ) -> Optional[list[KVCacheBlock]]:
        if not self._is_ssd_enabled():
            return super().allocate_slots(request, num_tokens, new_computed_blocks)

        computed_blocks = list(new_computed_blocks or [])
        if not self.can_allocate_slots(request, num_tokens, computed_blocks):
            return None

        if self.enable_caching:
            self.block_pool.touch(computed_blocks)
        elif computed_blocks:
            raise ValueError(
                "Computed prefix blocks are not allowed when prefix caching is disabled."
            )

        num_new_blocks = self._get_num_new_blocks_required(
            request, num_tokens, computed_blocks,
        )
        request_blocks = self.req_to_blocks[request.id]
        request_blocks.extend(computed_blocks)

        # --- Below-hit carry allocation (修订点1c / 修订点2) ---
        # get_new_blocks already calls incr_ref() once per block. Do NOT add a
        # second incr_ref loop here (that was the double-incr leak). ref_cnt
        # lifecycle: get_new_blocks sets 1 -> req_to_blocks holds -> free() ->
        # free_blocks decr back to 0.
        new_blocks: list[KVCacheBlock] = []
        below_hashes = self._pop_pending_below_hit(request)
        if below_hashes:
            carry_blocks = self.block_pool.get_new_blocks(len(below_hashes))
            request_blocks.extend(carry_blocks)
            new_blocks.extend(carry_blocks)

        if num_new_blocks > 0:
            num_new_blocks = min(
                num_new_blocks + self.num_preallocate_blocks,
                self.block_pool.get_num_free_blocks(),
            )
            fresh = self.block_pool.get_new_blocks(num_new_blocks)
            request_blocks.extend(fresh)
            new_blocks.extend(fresh)

        # --- cache_full_blocks: stamp hashes onto HBM blocks (incl. carry) ---
        if self.enable_caching:
            num_computed_tokens = int(request.num_processed_tokens) + len(
                computed_blocks
            ) * self.block_size
            num_full_blocks = (num_computed_tokens + num_tokens) // self.block_size
            num_cached_blocks = self.num_cached_blocks.get(
                request.id, len(computed_blocks)
            )
            self.block_pool.cache_full_blocks(
                blocks=request_blocks,
                block_hashes=self._get_request_block_hashes(request),
                num_cached_blocks=num_cached_blocks,
                num_full_blocks=num_full_blocks,
            )
            self.num_cached_blocks[request.id] = num_full_blocks
            # --- Incremental SSD store (修订点3) ---
            self._store_completed_chunks(request, request_blocks, num_full_blocks)

        return new_blocks

    # ------------------------------------------------------------------
    # Incremental SSD store (修订点3)
    # ------------------------------------------------------------------
    def _store_completed_chunks(
        self,
        request: Request,
        request_blocks: list[KVCacheBlock],
        num_full_blocks: int,
    ) -> None:
        """Fan out newly-completed full HBM blocks to SSD in chunk increments.

        ``next_stored_chunk_idx`` is the first full-block index not yet stored;
        it advances monotonically. Within one ``allocate_slots`` call, **all**
        newly-completed full blocks since the last call (the delta from the
        cursor to ``num_full_blocks``) are fanned out: phase 1 has zero
        transport latency, so ``blocks_per_chunk`` does not impose a per-call
        store cap; it is a phase-2 offload-scheduling granularity knob (design
        §3: "只扇出新完成的 chunk" = only fan out the newly-completed delta,
        never re-store old blocks). Already-present hashes are deduped by
        :meth:`SSDTier.store_blocks` (refreshes LRU, returns only
        newly-inserted hashes).

        The store runs after ``cache_full_blocks`` (design §3: "cache_full_blocks
        之后调用"). The drop-one admission fixup only affects HBM carry, not
        SSD-stored content.
        """
        assert self._ssd_tier is not None
        if not self.enable_caching:
            return
        prev_stored = self._stored_full_blocks.get(request.id, 0)
        cursor = self._next_stored_chunk_idx.get(request.id, prev_stored)
        # Only advance forward; never re-store older blocks.
        start = max(cursor, prev_stored)
        if start >= num_full_blocks:
            self._stored_full_blocks[request.id] = num_full_blocks
            return
        block_hashes = self._get_request_block_hashes(request)
        # Fan out the full delta of newly-completed full blocks in one call.
        upper = min(num_full_blocks, len(block_hashes))
        to_store = [block_hashes[idx] for idx in range(start, upper)]
        if to_store:
            # store_blocks dedupes against already-present hashes and applies
            # LRU eviction internally when SSD capacity is exceeded.
            self._ssd_tier.store_blocks(to_store)
        # Advance the cursor monotonically (never goes backward).
        self._next_stored_chunk_idx[request.id] = max(cursor, upper)
        self._stored_full_blocks[request.id] = num_full_blocks

    # ------------------------------------------------------------------
    # Override: free drops per-request multi-tier cursors (SSD content kept)
    # ------------------------------------------------------------------
    def free(self, request: Request) -> None:
        # Pop multi-tier per-request state. SSD-stored content is intentionally
        # retained as a future prefix source (design §3: "free(request) 时 pop
        # next_stored_chunk_idx cursor(SSD 已存内容保留作后续前缀源,不撤回)").
        self._pending_below_hit.pop(request.id, None)
        self._next_stored_chunk_idx.pop(request.id, None)
        self._stored_full_blocks.pop(request.id, None)
        super().free(request)
