from __future__ import annotations

from collections import OrderedDict
from typing import Optional

from frontier.entities.request import Request
from frontier.kv_cache.base_kv_cache_manager import KVCacheManager
from frontier.kv_cache.kv_cache_block import KVCacheBlock
from frontier.kv_cache.multi_tier_storage import SSDTier, TierLatencyCalculator


class ReplicaKVCacheManager(KVCacheManager):
    """Replica-level KV cache manager with optional multi-tier (SSD) backing.

    Phase 1 scope (design §1–§5): when the SSD tier is enabled
    (``ssd_capacity_gb > 0``), this manager additionally:

    - **below-hit admission** (§4 / 修订点1): a request whose prefix hashes are
      not in HBM but are present on SSD is admitted with those hashes counted
      as "computed" (carried blocks), so the downstream admission path keeps
      ``num_new_tokens > 0`` and never trips the ``num_tokens must be > 0``
      guard in :meth:`KVCacheManager._get_num_new_blocks_required`.
    - **incremental store** (§3 / 修订点3): the newly completed prefill chunk is
      fanned out to SSD via ``next_stored_chunk_idx`` (monotonic, no re-store of
      already-stored hashes, deduped by ``SSDTier.contains``). In phase 2 the
      store hook moved OFF ``allocate_slots`` (phase 1) to ``plan_store_for_batch``
      (batch-end), so the SSD write physically happens at a batch boundary
      while its transport latency is modeled by the Store event pair.
    - **LRU eviction** (§2) on the SSD tier using real ``bytes_per_gpu_block``.

    Phase 2 scope (design J2): transports carry **deterministic latency** via
    :class:`TierLatencyCalculator` (bandwidth-bound, no GC tail — K1). Load
    (SSD->GPU) defers a below-hit request's admission; store (GPU->SSD) blocks
    a batch boundary -> next batch. Latency does NOT enter the ExecutionTime
    Predictor; it is the interval between paired Start/End events plus the
    per-request ``_kv_tier_load_time`` / ``_kv_tier_store_time`` fields.

    When the SSD tier is disabled (``_ssd_tier is None``) or
    ``TierLatencyCalculator.is_active()`` is False, every multi-tier code path
    short-circuits and behavior is byte-level identical to the base
    :class:`KVCacheManager` (phase-0 regression exit criterion).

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
        tier_latency: Optional[TierLatencyCalculator] = None,
        enable_store_deferred: bool = False,
        enable_prefetch: bool = False,
        enable_async_load: bool = False,
        enable_layerwise_load: bool = False,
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
        # Phase 5 mitigation: store deferred (metrics-only store, no batch block).
        self._enable_store_deferred = bool(enable_store_deferred)
        # Phase 5 mitigation: prefetch (LRU cache of already-loaded SSD hashes).
        self._enable_prefetch = bool(enable_prefetch)
        self._prefetched_hashes: "OrderedDict[int, None]" = OrderedDict()
        self._prefetch_max_size: int = 0  # lazily initialised after SSD tier
        # Phase 5 mitigation: async (background) KV tier load.
        self._enable_async_load = bool(enable_async_load)
        # Phase 5 layerwise overlap (F1-c): analytical pipeline model.
        self._enable_layerwise_load = bool(enable_layerwise_load)
        if self._enable_gc and self._ssd_tier is None:
            raise ValueError(
                "ReplicaKVCacheManager: enable_gc=True requires an SSD tier "
                "(ssd_capacity_gb > 0)."
            )
        # Phase 2 deterministic transport-latency calculator (design J2).
        # Always constructed (defaults to inactive when SSD is None) so the
        # public plan_* methods can be invoked unconditionally; they return
        # zero latency / bytes when inactive (byte-level regression).
        self._tier_latency: TierLatencyCalculator = (
            tier_latency
            if tier_latency is not None
            else TierLatencyCalculator(
                host_link_bandwidth_gbps=0.0,
                dram_to_ssd_read_bandwidth_gbps=0.0,
                dram_to_ssd_write_bandwidth_gbps=0.0,
                ssd_direct_bandwidth_gbps=0.0,
                gds_enabled=False,
                ssd_active=self._is_ssd_enabled(),
            )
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
            # Phase 2 store-hook migration (修订点3): the incremental SSD store
            # is NO LONGER fired from allocate_slots. It is driven from
            # ``plan_store_for_batch`` at the batch boundary
            # (GlobalBatchEndEvent), so the physical SSD write and its
            # transport latency both model at a batch boundary (design F1.1).

        return new_blocks

    # ------------------------------------------------------------------
    # Phase 2 transport-latency planning (design J2)
    # ------------------------------------------------------------------
    @property
    def tier_latency(self) -> TierLatencyCalculator:
        return self._tier_latency

    def plan_load_for_admission(
        self, request: Request,
        per_layer_compute_sec: float = 0.0,
        layerwise_num_layers: int = 0,
    ) -> "tuple[float, int, list[int], dict]":
        """Plan the SSD->GPU load for a below-hit admit-defer (P2.2).

        Reads the pending below-hit hash set (populated by
        :meth:`set_pending_below_hit` during admission prep) WITHOUT consuming
        it. Returns ``(latency_sec, total_bytes, hashes, prefetch_info)``.
        ``latency_sec`` is 0 when the calculator is inactive (byte-level
        regression) or when the request has no below-hit block (non below-hit
        admit -> no load).  ``prefetch_info`` is a dict with ``hit_count``
        and ``miss_count`` keys (both 0 when prefetch is disabled).

        Phase 5 prefetch: when ``_enable_prefetch`` is True and the prefetch
        cache is non-empty, any hashes already in the prefetch cache are
        excluded from ``total_bytes`` (their load is cache-hit, zero latency)
        but are still returned in ``hashes`` so the downstream admit knows the
        full carried-block set.

        Phase 5 layerwise (F1-c): when ``_enable_layerwise_load`` is True and
        both ``per_layer_compute_sec > 0`` and ``layerwise_num_layers > 1``,
        the effective load latency is computed via the analytical pipeline
        overlap formula instead of the raw bandwidth latency.
        """
        hashes = list(self._pending_below_hit.get(request.id, []))
        if not hashes or self._ssd_tier is None:
            return 0.0, 0, [], {"hit_count": 0, "miss_count": 0}
        bytes_per_block = self._ssd_tier.bytes_per_block
        # Phase 5 prefetch: filter out hashes already in the in-memory
        # prefetch cache. These hashes carry zero load latency but are still
        # reported so the caller knows the full carried-block set.
        if self._enable_prefetch and self._prefetched_hashes:
            uncached_hashes = [h for h in hashes if h not in self._prefetched_hashes]
            num_uncached = len(uncached_hashes)
            prefetch_hits = len(hashes) - num_uncached
            prefetch_misses = num_uncached
        else:
            uncached_hashes = hashes
            num_uncached = len(hashes)
            prefetch_hits = 0
            prefetch_misses = 0
        total_bytes = num_uncached * int(bytes_per_block)
        if self._enable_layerwise_load and per_layer_compute_sec > 0.0 and layerwise_num_layers > 1:
            latency = self._tier_latency.layerwise_effective_load_latency(
                total_bytes, layerwise_num_layers, per_layer_compute_sec,
            )
        else:
            latency = self._tier_latency.load_latency(total_bytes)
        prefetch_info = {"hit_count": prefetch_hits, "miss_count": prefetch_misses}
        return latency, total_bytes, hashes, prefetch_info

    def on_load_complete(self, request: Request, load_hashes: list[int]) -> None:
        """SSD->GPU load completion: touch LRU for the loaded hashes (design).

        Phase 2: the SSD physical read is modeled purely as a latency interval
        (Start->End). The LRU refresh happens at completion so a just-loaded
        prefix is spared by subsequent eviction. No HBM mutation here: the
        carry blocks were already allocated during the admit (or are allocated
        by the re-admit path when the request was deferred).
        """
        if self._ssd_tier is None or not load_hashes:
            return
        self._ssd_tier.load_blocks(load_hashes)

    def plan_store_for_batch(
        self,
        requests: "list[Request]",
        *,
        is_decode_batch: bool = False,
        now: float = 0.0,
    ) -> "tuple[float, int, list[Request], list]":
        """Plan the GPU->SSD store for a completed batch boundary (F1.1).

        Performs the incremental SSD write for each request via
        :meth:`_store_completed_chunks_instant` (dedup + cursor advance),
        accrues the just-written bytes onto the SSD GC write counter (B2),
        fires GC if the counter crosses the threshold (P3.1), and returns
        ``(store_latency_sec, total_bytes, touched_requests, gc_events)``.

        Per decision point 1 the physical write is synchronous (already done
        by ``store_blocks`` inside ``_store_completed_chunks_instant``); GC fire
        happens AFTER the write completes and only stalls transport (the store
        End event time), never the write itself.

        - ``offload_prompt_only=True`` (default): only prefill-completing
          batches store (decode-step batches are skipped -> ``latency=0``).
        - ``offload_prompt_only=False``: decode batches also store (decode-step
          KV offload, design L1), modeled per-step.
        - ``now`` is the batch-end wall clock used as the GC fire time (the
          store Start event is emitted ``@now`` by GlobalBatchEndEvent).
        """
        if self._ssd_tier is None:
            return 0.0, 0, [], []
        if is_decode_batch and self._offload_prompt_only:
            return 0.0, 0, [], []
        touched: list[Request] = []
        total_bytes = 0
        write_bytes_for_gc = 0
        for request in requests:
            newly_bytes, gc_write_bytes = self._store_completed_chunks_instant(
                request
            )
            if newly_bytes > 0:
                total_bytes += newly_bytes
                touched.append(request)
            write_bytes_for_gc += gc_write_bytes
        # Phase 3: accrue completed-write bytes and fire GC if the threshold is
        # crossed (B2 / P3.1). record_write is a no-op when enable_gc=False.
        gc_events: list = []
        if write_bytes_for_gc > 0:
            gc_events = self._ssd_tier.record_write(now, write_bytes_for_gc)
        # Phase 5: num_chunks for parallel disk IO modelling.
        bytes_per_block = int(self._ssd_tier.bytes_per_block)
        num_chunks = max(1, total_bytes // bytes_per_block) if total_bytes > 0 else 1
        latency = self._tier_latency.store_latency(total_bytes, num_chunks=num_chunks)
        # Phase 5 prefetch: cache newly-stored hashes in the in-memory prefetch
        # LRU. Evict oldest entries if the cache exceeds capacity.
        if self._enable_prefetch and touched:
            if self._prefetch_max_size <= 0 and self._ssd_tier is not None:
                self._prefetch_max_size = max(
                    1, int(self._ssd_tier.capacity_blocks)
                )
            for request in touched:
                stored_hashes = self._get_request_block_hashes(request)
                cursor = self._next_stored_chunk_idx.get(request.id, 0)
                for h in stored_hashes[:cursor]:
                    if h not in self._prefetched_hashes:
                        while (
                            len(self._prefetched_hashes) >= self._prefetch_max_size
                        ):
                            self._prefetched_hashes.popitem(last=False)
                        self._prefetched_hashes[int(h)] = None
                    else:
                        self._prefetched_hashes.move_to_end(int(h))
        return latency, total_bytes, touched, gc_events

    # ------------------------------------------------------------------
    # Incremental SSD store (修订点3) — now batch-boundary driven
    # ------------------------------------------------------------------
    def _store_completed_chunks_instant(
        self, request: Request
    ) -> "tuple[int, int]":
        """Fan out newly-completed full HBM blocks to SSD, return bytes stored.

        Phase 2 rename of the phase-1 ``_store_completed_chunks``: the physical
        SSD write now happens at the batch boundary
        (:meth:`plan_store_for_batch`) rather than inside ``allocate_slots``.
        Returns ``(newly_inserted_bytes, gc_write_bytes)``:
        - ``newly_inserted_bytes``: bytes charged to the store latency (D2
          dedup: only newly-inserted hashes count; a re-store of an existing
          hash is a no-op write).
        - ``gc_write_bytes``: bytes accrued to the SSD GC write counter (B2).
          This is the sum of newly-inserted bytes PLUS LRU-eviction overwrite
          bytes, because both are real completed physical writes on the SSD.
          When ``enable_gc=False`` this is 0 (record_write short-circuits and
          never reads the counter), so phase-0/1/2 behavior is unaffected.

        ``next_stored_chunk_idx`` is the first full-block index not yet stored;
        it advances monotonically, so a re-call for the same request (e.g. next
        chunked-prefill step or next decode step) only stores the delta.
        """
        assert self._ssd_tier is not None
        if not self.enable_caching:
            return 0, 0
        block_hashes = self._get_request_block_hashes(request)
        if not block_hashes:
            return 0, 0
        # num_full_blocks is the number of fully-completed (cacheable) prefix
        # blocks the HBM layer has stamped for this request so far.
        num_full_blocks = int(self.num_cached_blocks.get(request.id, 0))
        if num_full_blocks <= 0:
            return 0, 0
        prev_stored = self._stored_full_blocks.get(request.id, 0)
        cursor = self._next_stored_chunk_idx.get(request.id, prev_stored)
        # Only advance forward; never re-store older blocks.
        start = max(cursor, prev_stored)
        upper = min(num_full_blocks, len(block_hashes))
        if start >= upper:
            self._stored_full_blocks[request.id] = num_full_blocks
            return 0, 0
        to_store = [block_hashes[idx] for idx in range(start, upper)]
        bytes_per_block = int(self._ssd_tier.bytes_per_block)
        # store_blocks dedupes against already-present hashes (refreshes LRU)
        # and returns (newly_inserted, evicted). Only newly-inserted hashes
        # carry a transport latency charge (D2); BOTH newly-inserted and
        # evicted are real physical writes that accrue to the GC counter (B2).
        if to_store:
            newly_inserted, evicted = self._ssd_tier.store_blocks(to_store)
        else:
            newly_inserted, evicted = [], []
        newly_bytes = len(newly_inserted) * bytes_per_block
        gc_write_bytes = (len(newly_inserted) + len(evicted)) * bytes_per_block
        # Advance the cursor monotonically (never goes backward).
        self._next_stored_chunk_idx[request.id] = max(cursor, upper)
        self._stored_full_blocks[request.id] = num_full_blocks
        return newly_bytes, gc_write_bytes

    def _store_completed_chunks(
        self,
        request: Request,
        request_blocks: list[KVCacheBlock],
        num_full_blocks: int,
    ) -> None:
        """Legacy phase-1 signature retained for back-compat (no callers in phase 2).

        Phase 1 called this from ``allocate_slots``. Phase 2 migrated the store
        to the batch boundary (:meth:`plan_store_for_batch`), so this entry
        point is kept only so external callers / tests referencing it do not
        break; it delegates to the instant-store path using the manager's
        cached ``num_cached_blocks`` state.
        """
        # Stamp the caller-provided num_full_blocks so the instant path sees it.
        self.num_cached_blocks[request.id] = num_full_blocks
        self._store_completed_chunks_instant(request)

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
