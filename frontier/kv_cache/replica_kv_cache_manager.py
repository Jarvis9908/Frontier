from __future__ import annotations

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
      as computed and backed by newly allocated HBM carry blocks, so the path keeps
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
        enable_async_load: bool = False,
        enable_layerwise_load: bool = False,
        layerwise_overlap_efficiency: float = 1.0,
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
        # Phase 5 mitigation: async (background) KV tier load.
        self._enable_async_load = bool(enable_async_load)
        # Phase 5 layerwise overlap (F1-c): analytical pipeline model.
        self._enable_layerwise_load = bool(enable_layerwise_load)
        self._layerwise_overlap_efficiency = float(layerwise_overlap_efficiency)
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
    def get_below_hit_blocks(
        self, request: Request, dp_id: Optional[int] = None
    ) -> tuple[list[int], int]:
        """Probe SSD for prefix hashes not currently cached in HBM.

        Returns ``(below_hit_hashes, below_hit_tokens)`` for the contiguous
        prefix of block hashes present on SSD but absent from HBM.
        Pure query -- no mutable state side effects.
        """
        if not self._is_ssd_enabled() or not self.enable_caching:
            return [], 0
        assert self._ssd_tier is not None
        block_hashes = self._get_request_block_hashes(request)
        below_hashes: list[int] = []
        for h in block_hashes:
            if self.block_pool.get_cached_block(h) is not None:
                break
            if self._ssd_tier.contains(h, dp_id=dp_id):
                below_hashes.append(int(h))
                continue
            break
        below_tokens = len(below_hashes) * self.block_size
        return below_hashes, below_tokens

    # ------------------------------------------------------------------
    # Override: allocation with incremental store
    # ------------------------------------------------------------------
    def can_allocate_slots(
        self,
        request: Request,
        num_tokens: int,
        new_computed_blocks: Optional[list[KVCacheBlock]] = None,
        below_hit_hashes: Optional[list[int]] = None,
    ) -> bool:
        computed_blocks = list(new_computed_blocks or [])
        num_below_hit_blocks = len(below_hit_hashes or [])
        num_computed_tokens = int(request.num_processed_tokens) + (
            len(computed_blocks) + num_below_hit_blocks
        ) * self.block_size
        num_required_blocks = (
            num_computed_tokens + int(num_tokens) + self.block_size - 1
        ) // self.block_size
        current_blocks = self.req_to_blocks[request.id]
        num_new_blocks = (
            num_required_blocks
            - len(current_blocks)
            - len(computed_blocks)
            - num_below_hit_blocks
        )
        evictable_computed_blocks = sum(
            1 for block in computed_blocks if block.ref_cnt == 0
        )
        required_free_blocks = max(0, num_new_blocks) + num_below_hit_blocks
        return required_free_blocks <= (
            self.block_pool.get_num_free_blocks() - evictable_computed_blocks
        )

    def allocate_slots(
        self,
        request: Request,
        num_tokens: int,
        new_computed_blocks: Optional[list[KVCacheBlock]] = None,
        below_hit_hashes: Optional[list[int]] = None,
    ) -> Optional[list[KVCacheBlock]]:
        if not self._is_ssd_enabled():
            return super().allocate_slots(request, num_tokens, new_computed_blocks)

        computed_blocks = list(new_computed_blocks or [])
        below_hashes = list(below_hit_hashes or [])
        if not self.can_allocate_slots(
            request,
            num_tokens,
            computed_blocks,
            below_hit_hashes=below_hashes,
        ):
            return None

        if self.enable_caching:
            self.block_pool.touch(computed_blocks)
        elif computed_blocks:
            raise ValueError(
                "Computed prefix blocks are not allowed when prefix caching is disabled."
            )

        request_blocks = self.req_to_blocks[request.id]
        carry_blocks: list[KVCacheBlock] = []
        if below_hashes:
            carry_blocks = self.block_pool.get_new_blocks(len(below_hashes))
            request_blocks.extend(carry_blocks)
        request_blocks.extend(computed_blocks)

        num_computed_tokens = int(request.num_processed_tokens) + (
            len(computed_blocks) + len(carry_blocks)
        ) * self.block_size
        num_required_blocks = (
            num_computed_tokens + int(num_tokens) + self.block_size - 1
        ) // self.block_size
        num_new_blocks = num_required_blocks - len(request_blocks)
        new_blocks: list[KVCacheBlock] = []
        if num_new_blocks > 0:
            num_new_blocks = min(
                num_new_blocks + self.num_preallocate_blocks,
                self.block_pool.get_num_free_blocks(),
            )
            fresh = self.block_pool.get_new_blocks(num_new_blocks)
            request_blocks.extend(fresh)
            new_blocks.extend(fresh)

        # --- cache_full_blocks: stamp hashes onto HBM blocks ---
        if self.enable_caching:
            num_full_blocks = (num_computed_tokens + num_tokens) // self.block_size
            num_cached_blocks = self.num_cached_blocks.get(
                request.id, 0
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

        return carry_blocks + new_blocks

    # ------------------------------------------------------------------
    # Phase 2 transport-latency planning (design J2)
    # ------------------------------------------------------------------
    @property
    def tier_latency(self) -> TierLatencyCalculator:
        return self._tier_latency

    def plan_load_for_admission(
        self, request: Request, below_hit_hashes: list[int],
        num_layers: int = 0,
        per_layer_compute_sec: float = 0.0,
        dp_id: Optional[int] = None,
    ) -> "tuple[float, int, list[int]]":
        """Plan the SSD->GPU load for a below-hit admission.

        Args:
            request: The request being admitted.
            below_hit_hashes: The below-hit block hashes (from get_below_hit_blocks).
            num_layers: Number of decoder layers for layerwise overlap (F1-c).
                0 = skip layerwise calculation.
            per_layer_compute_sec: Per-layer compute time in seconds for layerwise
                overlap (F1-c). 0 = skip layerwise calculation.

        Returns:
            (latency_sec, total_bytes, hashes) — latency is 0 when inactive or
            when there are no below-hit blocks.
        """
        latency, total_bytes, hashes, _raw_latency, _hidden_latency = (
            self.plan_load_for_admission_breakdown(
                request,
                below_hit_hashes,
                num_layers=num_layers,
                per_layer_compute_sec=per_layer_compute_sec,
                dp_id=dp_id,
            )
        )
        return latency, total_bytes, hashes

    def plan_load_for_admission_breakdown(
        self, request: Request, below_hit_hashes: list[int],
        num_layers: int = 0,
        per_layer_compute_sec: float = 0.0,
        dp_id: Optional[int] = None,
    ) -> "tuple[float, int, list[int], float, float]":
        """Return effective load plus raw/hidden layer-wise I/O components.

        The first three elements preserve :meth:`plan_load_for_admission`.
        ``raw_latency`` is the bandwidth/path time before compute overlap and
        ``hidden_latency`` is the portion hidden by the analytical layer-wise
        pipeline. GC/media queue delay is injected later by ``SSDTier.plan_io``
        and is therefore not included in either value.
        """
        del request, dp_id
        if not below_hit_hashes or self._ssd_tier is None:
            return 0.0, 0, [], 0.0, 0.0
        bytes_per_block = self._ssd_tier.bytes_per_block
        total_bytes = len(below_hit_hashes) * int(bytes_per_block)
        raw_latency = self._tier_latency.load_latency(total_bytes)
        if (
            self._enable_layerwise_load
            and num_layers > 1
            and per_layer_compute_sec > 0.0
            and total_bytes > 0
        ):
            latency = self._tier_latency.layerwise_effective_load_latency(
                total_bytes, num_layers, per_layer_compute_sec,
                efficiency=self._layerwise_overlap_efficiency,
            )
        else:
            latency = raw_latency
        hidden_latency = max(0.0, raw_latency - latency)
        return (
            latency,
            total_bytes,
            list(below_hit_hashes),
            raw_latency,
            hidden_latency,
        )

    def on_load_complete(
        self,
        request: Request,
        load_hashes: list[int],
        dp_id: Optional[int] = None,
    ) -> None:
        """SSD->GPU load completion: touch LRU for the loaded hashes (design).

        Phase 2: the SSD physical read is modeled purely as a latency interval
        (Start->End). The LRU refresh happens at completion so a just-loaded
        prefix is spared by subsequent eviction. No HBM mutation here: the
        carry blocks were already allocated during the admit (or are allocated
        by the re-admit path when the request was deferred).
        """
        if self._ssd_tier is None or not load_hashes:
            return
        self._ssd_tier.load_blocks(load_hashes, dp_id=dp_id)

    def plan_store_for_batch(
        self,
        requests: "list[Request]",
        *,
        is_decode_batch: bool = False,
        now: float = 0.0,
        dp_id: Optional[int] = None,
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
                request, dp_id=dp_id
            )
            if newly_bytes > 0:
                total_bytes += newly_bytes
                touched.append(request)
            write_bytes_for_gc += gc_write_bytes
        # Phase 3: accrue completed-write bytes and fire GC if the threshold is
        # crossed (B2 / P3.1). record_write is a no-op when enable_gc=False.
        gc_events: list = []
        if write_bytes_for_gc > 0:
            gc_events = self._ssd_tier.record_write(
                now, write_bytes_for_gc, dp_id=dp_id
            )
        # Phase 5: num_chunks for parallel disk IO modelling.
        bytes_per_block = int(self._ssd_tier.bytes_per_block)
        num_chunks = max(1, total_bytes // bytes_per_block) if total_bytes > 0 else 1
        latency = self._tier_latency.store_latency(total_bytes, num_chunks=num_chunks)
        return latency, total_bytes, touched, gc_events

    def plan_store_staged(
        self,
        requests: "list[Request]",
        *,
        is_decode_batch: bool = False,
        now: float = 0.0,
        dp_id: Optional[int] = None,
    ) -> "tuple[float, float, int, int, list[Request], list]":
        """Plan the GPU->SSD store with explicit two-stage latencies (Phase 6).

        Performs the same physical membership update as
        :meth:`plan_store_for_batch`, but defers GC accounting until the
        stage-2 End event and returns the stage-1
        (GPU->DRAM, host-link) and stage-2 (DRAM->SSD, or GDS direct)
        latencies separately so the caller can emit a two-stage event chain
        that unblocks the next batch after stage 1 while stage 2 completes
        asynchronously.

        Returns ``(stage1_latency_sec, stage2_latency_sec, total_bytes,
        gc_write_bytes, touched_requests, gc_events)`` where
        ``stage1_latency_sec + stage2_latency_sec`` equals the total
        ``store_latency()``. GC accounting is deferred to the stage-2 End
        event, so the compatibility ``gc_events`` slot is empty here.
        """
        if self._ssd_tier is None:
            return 0.0, 0.0, 0, 0, [], []
        if is_decode_batch and self._offload_prompt_only:
            return 0.0, 0.0, 0, 0, [], []
        touched: list[Request] = []
        total_bytes = 0
        write_bytes_for_gc = 0
        for request in requests:
            newly_bytes, gc_write_bytes = self._store_completed_chunks_instant(
                request, dp_id=dp_id
            )
            if newly_bytes > 0:
                total_bytes += newly_bytes
                touched.append(request)
            write_bytes_for_gc += gc_write_bytes
        stage1 = self._tier_latency.store_stage1_latency(total_bytes)
        stage2 = self._tier_latency.store_stage2_latency(total_bytes)
        return stage1, stage2, total_bytes, write_bytes_for_gc, touched, []

    # ------------------------------------------------------------------
    # Incremental SSD store (修订点3) — now batch-boundary driven
    # ------------------------------------------------------------------
    def _store_completed_chunks_instant(
        self, request: Request, dp_id: Optional[int] = None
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
            newly_inserted, evicted = self._ssd_tier.store_blocks(
                to_store, dp_id=dp_id
            )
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
        self._next_stored_chunk_idx.pop(request.id, None)
        self._stored_full_blocks.pop(request.id, None)
        super().free(request)
