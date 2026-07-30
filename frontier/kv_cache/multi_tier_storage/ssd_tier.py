from __future__ import annotations

import math
from collections import OrderedDict, deque
from typing import Callable, Deque, Hashable, Iterable, List, Optional, Tuple

from frontier.kv_cache.multi_tier_storage.gc_service_policy import (
    GcServicePolicy,
    _make_gc_policy,
)


class SSDTier:
    """Hash-keyed SSD KV store with LRU eviction.

    Phase 1 semantics (design §2 / §3):
    - Capacity is expressed in **GPU blocks**, derived from
      ``ssd_capacity_gb`` / ``bytes_per_gpu_block`` by the owning manager.
    - Keys are the same block hashes the HBM :class:`BlockPool` uses, so a
      below-hit is "hash present on SSD but not currently cached in HBM".
    - ``store_blocks`` / ``load_blocks`` are zero-latency placeholders; phase 2
      attaches transport-latency events to these operations.
    - Eviction is strict LRU on insertion order; ``store_blocks`` of an already
      present hash refreshes its LRU position without growing the store.

    The store never raises on capacity overflow: it evicts the least-recently
    used entries until the new entry fits. ``capacity_blocks == 0`` disables the
    tier (the owning manager gates on that instead of constructing this class).

    Phase 3 SSD GC state machine (design K1 / B1 / B2 / B4 / B5 / B6 / B7):
    - A write counter ``_gc_write_counter`` (cumulative, never reset) accrues the
      bytes of every *completed physical write*: the offload write performed by
      ``store_blocks`` (the increment for ``newly_inserted``) plus every LRU
      eviction overwrite that ``store_blocks`` performs internally (B2 two
      sources). The physical write stays synchronous (decision point 1); GC
      stall only acts on transport (the End event time), never on the write.
    - When the counter crosses ``capacity_bytes * gc_op_factor`` (threshold B3
      / mitigation knob a) AND the SSD is idle, ``maybe_fire_gc`` fires a single
      GC pass: it samples a lognormal stall (B4), marks the SSD busy, and returns
      ``[GCStartEvent(now), GCEndEvent(now + stall)]``. A single ``_gc_busy``
      boolean guarantees at most one in-flight GC instance (B7). Writes during
      the busy period keep accruing the counter (not reset), which powers the
      threshold-slide consecutive-fire semantics: at GC end, the policy releases
      the IO queue FIFO (each IO End scheduled at ``max(emit_at, gc_end) +
      bw_latency``) and then re-enters ``maybe_fire_gc``; if the counter still
      crosses, a second GC fires immediately (B7).
    - ``plan_io`` is the round-trip plan call every transport Start event makes.
      When the SSD is busy the IO is appended to a FIFO ``_io_queue`` (the call
      deposits an ``emit_at``/``bw_latency``/``build_end_event`` triple) and the
      caller emits NO End event — it waits for GCEnd to release it. When idle,
      ``plan_io`` returns the phase-2 end time directly (``emit_at +
      bw_latency``). ``_gc_free_at`` is ``-inf`` when no GC has ever run, so the
      idle path is bit-identical to phase 2 (C2-a regression).
    - ``enable_gc=False`` (the phase-0/1/2 default) short-circuits every GC
      method: ``plan_io`` always returns the phase-2 end time, ``record_write``
      returns no events, ``maybe_fire_gc`` returns none — byte-level identity
      with the pre-phase-3 simulator (the hard regression gate).
    - Reproducibility (G1): ``rng = numpy.default_rng(seed or 42)`` is seeded at
      construction; ``maybe_fire_gc`` samples the stall synchronously at fire
      time, so the RNG consumption order equals the (deterministic) DES write
      ordering equals the fire ordering. A different ``gc_random_seed`` only
      shifts the sampled stall sequence; the fire COUNT and TIMING are
      seed-independent.
    """

    def __init__(
        self,
        capacity_blocks: int,
        bytes_per_block: int,
        *,
        enable_gc: bool = False,
        gc_op_factor: float = 1.0,
        gc_trigger_write_bytes: int = 0,
        gc_lognormal_mu: float = math.log(5.0),
        gc_lognormal_sigma: float = 1.0,
        gc_random_seed: Optional[int] = None,
        gc_service_policy_type: str = "full_block",
        gc_degraded_bandwidth_ratio: float = 0.0,
        serialize_io: bool = False,
        drive_id: int = 0,
        gc_initial_phase: float = 0.0,
    ) -> None:
        if capacity_blocks <= 0:
            raise ValueError(
                f"SSDTier capacity_blocks must be > 0, got {capacity_blocks}"
            )
        if bytes_per_block <= 0:
            raise ValueError(
                f"SSDTier bytes_per_block must be > 0, got {bytes_per_block}"
            )
        self._capacity_blocks = int(capacity_blocks)
        self._bytes_per_block = int(bytes_per_block)
        self._serialize_io = bool(serialize_io)
        self._io_free_at = float("-inf")
        self._drive_id = int(drive_id)
        # OrderedDict preserves insertion / access order; front = LRU.
        # The value is unused; only ordering and membership matter.
        self._store: "OrderedDict[Hashable, None]" = OrderedDict()

        # --- Phase 3 GC state machine (K1 / B1 / B2 / B4 / B5 / B6 / B7) ---
        self._enable_gc: bool = bool(enable_gc)
        self._gc_op_factor: float = float(gc_op_factor)
        self._gc_trigger_write_bytes: int = int(gc_trigger_write_bytes)
        if self._gc_trigger_write_bytes < 0:
            raise ValueError(
                "gc_trigger_write_bytes must be >= 0, got "
                f"{gc_trigger_write_bytes}"
            )
        self._gc_lognormal_mu: float = float(gc_lognormal_mu)
        self._gc_lognormal_sigma: float = float(gc_lognormal_sigma)
        # gc_random_seed=None -> fixed default 42 so runs are reproducible even
        # when the caller leaves the seed unset (G1). A supplied seed varies the
        # sampled stall sequence but never the fire count/timing (deterministic
        # DES write ordering drives the fire ordering).
        self._gc_seed: int = int(gc_random_seed) if gc_random_seed is not None else 42
        # Cumulative write counter (B2): accrues both offload writes and LRU
        # eviction overwrites; never reset. Fires GC when it crosses threshold.
        self._gc_write_counter: int = 0
        # Counter value recorded at the most recent fire (never reset; only
        # updated on fire). The GCEnd consecutive-fire re-probe (B7) uses the
        # *delta* ``_gc_write_counter - _gc_counter_at_last_fire`` rather than
        # the raw counter vs threshold to decide a chained fire. This keeps a
        # GC-consuming-threshold semantics (B7 fires on writes accrued *during*
        # the just-finished GC pass) while avoiding an unbounded re-fire loop
        # once cumulative writes permanently exceed the threshold — which the
        # "never reset, raw threshold probe" rule otherwise produces as soon as
        # the store path actually writes in E2E (phase 4). Initialized to the
        # threshold floor so the first crossing (delta >= threshold) fires.
        self._gc_counter_at_last_fire: int = 0
        # Single in-flight instance guard (B7).
        self._gc_busy: bool = False
        # Timestamp at which the current (or most recent) GC pass frees the SSD.
        # -inf before any GC, so idle plan_io is bit-identical to phase 2.
        self._gc_free_at: float = float("-inf")
        # FIFO IO queue of transports blocked during a GC pass (B6). Each entry
        # is (emit_at, bw_latency, build_end_event) where build_end_event is a
        # callable(end_time) -> BaseEvent capturing the transport's payload.
        self._io_queue: "Deque[Tuple[float, float, Callable[[float], object]]]" = deque()
        # GC service policy (B6). FullBlockPolicy is the phase-3 default and the
        # only implementation; DegradedBandwidthPolicy is a NotImplementedError
        # stub (phase 5 optional). r=0 degraded == full_block.
        self._gc_policy: GcServicePolicy = _make_gc_policy(
            policy_type=str(gc_service_policy_type),
            degraded_bandwidth_ratio=float(gc_degraded_bandwidth_ratio),
        )
        # numpy RNG, seeded at construction. Lognormal is sampled in seconds from
        # the ms-parameterized distribution (mu/sigma are log-space ms, so scale
        # by 1e-3 after drawing). Seeding once at construction makes the full
        # fire sequence reproducible regardless of when fires occur.
        import numpy as np

        self._np = np
        self._rng = np.random.default_rng(self._gc_seed)
        if not 0.0 <= float(gc_initial_phase) < 1.0:
            raise ValueError("gc_initial_phase must be in [0, 1)")
        # Stagger otherwise-identical drives so periodic write-driven GC does
        # not unrealistically start on every SSD in the same DES instant.
        if self._enable_gc:
            self._gc_write_counter = int(
                self.gc_threshold_bytes * float(gc_initial_phase)
            )

    # ------------------------------------------------------------------
    # Basic properties
    # ------------------------------------------------------------------
    @property
    def capacity_blocks(self) -> int:
        return self._capacity_blocks

    @property
    def bytes_per_block(self) -> int:
        return self._bytes_per_block

    @property
    def capacity_bytes(self) -> int:
        return self._capacity_blocks * self._bytes_per_block

    @property
    def num_stored_blocks(self) -> int:
        return len(self._store)

    @property
    def enable_gc(self) -> bool:
        return self._enable_gc

    @property
    def drive_id(self) -> int:
        return self._drive_id

    @property
    def gc_write_counter(self) -> int:
        """Cumulative bytes-written counter (B2); never reset. Test/diagnostic."""
        return self._gc_write_counter

    @property
    def gc_threshold_bytes(self) -> int:
        """Configured host-write interval between GC passes."""
        if self._gc_trigger_write_bytes > 0:
            return self._gc_trigger_write_bytes
        return int(self.capacity_bytes * self._gc_op_factor)

    def contains(
        self, block_hash: Hashable, dp_id: Optional[int] = None
    ) -> bool:
        """Membership check **without** touching LRU order (read-only probe).

        Below-hit admission probes with :meth:`contains` so a failed admission
        (request not yet allocated) does not silently promote the probed hash
        to most-recently-used.
        """
        del dp_id
        return block_hash in self._store

    def store_blocks(
        self, block_hashes: Iterable[Hashable], dp_id: Optional[int] = None
    ) -> Tuple[List[Hashable], List[Hashable]]:
        """Insert hashes, evicting LRU entries as needed.

        Returns ``(newly_inserted, evicted)``:
        - ``newly_inserted``: hashes that were added on this call (already-
          present hashes are LRU-refreshed, not reported here).
        - ``evicted``: hashes that were LRU-evicted to make room (phase 3
          addition; ``enable_gc=False`` callers ignore this — the eviction list
          is only consumed by :meth:`record_write`'s counter).

        Phase-2 callers that ignore ``evicted`` see behavior identical to the
        previous ``List[Hashable]`` return: they read ``newly_inserted`` only.
        """
        newly_inserted: List[Hashable] = []
        evicted: List[Hashable] = []
        for h in block_hashes:
            if h in self._store:
                # Refresh LRU position; not a new insertion.
                self._store.move_to_end(h)
                continue
            while len(self._store) >= self._capacity_blocks:
                k, _ = self._store.popitem(last=False)  # evict LRU (front)
                evicted.append(k)
            self._store[h] = None
            newly_inserted.append(h)
        return newly_inserted, evicted

    def load_blocks(
        self, block_hashes: Iterable[Hashable], dp_id: Optional[int] = None
    ) -> List[Hashable]:
        """Lookup hashes, **refreshing** LRU order for hits.

        ``load`` models a real SSD read: a successful lookup promotes the entry
        so subsequent eviction spares it. This is distinct from the read-only
        :meth:`contains` probe used during admission.
        """
        found: List[Hashable] = []
        for h in block_hashes:
            if h in self._store:
                self._store.move_to_end(h)
                found.append(h)
        return found

    def reset(self) -> None:
        self._store.clear()
        # GC state is intentionally NOT reset here: it is owned by the DES event
        # stream, not by the store membership. Tests that want a pristine GC
        # machine construct a fresh SSDTier.

    # ------------------------------------------------------------------
    # Phase 3 GC state machine (K1 / B1 / B2 / B4 / B5 / B6 / B7)
    # ------------------------------------------------------------------
    # Type alias for the deferred-end-event factory deposited with an IO.
    # Callable(end_time_seconds: float) -> BaseEvent; closes over the transport
    # payload (request hashes, replica/dp ids, cluster type, raw latency, ...).
    EndEventFactory = Callable[[float], object]

    def query_stall(self, size_bytes: int) -> float:
        """GC-induced stall for a transfer of ``size_bytes`` (seconds).

        Phase 2 skeleton returned 0 (``enable_gc=False``). Phase 3 does NOT call
        this from TierLatencyCalculator; the lognormal stall is injected via
        :meth:`maybe_fire_gc` at GC initiation and folds into End event times
        through :meth:`plan_io` / :meth:`release_io_queue`. Kept for back-compat
        / diagnostic surface; always returns 0 — it MUST NOT consume the fire
        RNG (that would desync the deterministic fire order, breaking G1). Call
        :meth:`maybe_fire_gc` to drive a real fire + sample.
        """
        return 0.0

    def is_busy(self) -> bool:
        """Whether the SSD is currently servicing a GC pass (phase 3)."""
        return self._gc_busy

    @property
    def io_queue_depth(self) -> int:
        """Outstanding IO queue depth (phase 3 contention model)."""
        return len(self._io_queue)

    def _sample_stall_sec(self) -> float:
        """Draw one lognormal GC stall (seconds).

        ``mu`` / ``sigma`` are log-space **ms** parameters (B4). Drawing in the
        ms space then scaling by 1e-3 keeps the distribution's median at
        ``exp(mu)`` ms. Sampling happens at fire time (not arrival), so the RNG
        consumption order is the deterministic fire order (G1 reproducibility).
        """
        # default_rng.lognormal(mean, sigma) draws X = exp(N(mean, sigma**2)).
        # mean/sigma are in the SAME log-space units as the variate, so passing
        # the ms mu/sigma yields a variate in ms; scale to seconds.
        stall_ms = float(self._rng.lognormal(self._gc_lognormal_mu, self._gc_lognormal_sigma))
        return stall_ms * 1e-3

    def plan_io(
        self,
        emit_at: float,
        bw_latency: float,
        build_end_event: "SSDTier.EndEventFactory",
        dp_id: Optional[int] = None,
    ) -> Tuple[bool, Optional[float], List[object]]:
        """Plan a transport IO's End event time against the GC state (B5 / B6).

        Called by every KV tier transport Start event (load and store). Returns
        ``(enqueued, end_time, gc_events)``:

        - **idle path** (``enable_gc=False`` OR not ``_gc_busy``): ``enqueued``
          is ``False``, ``end_time = max(emit_at, _gc_free_at) + bw_latency``
          (with ``_gc_free_at == -inf`` while idle or GC-disabled this collapses
          to ``emit_at + bw_latency`` — the phase-2 contract), ``gc_events`` is
          ``[]``. The caller emits the End event itself.
        - **busy path**: the transport is appended to ``_io_queue`` behind its
          ``(emit_at, bw_latency, build_end_event)`` triple; ``enqueued`` is
          ``True``, ``end_time`` is ``None`` (caller emits NO End event — the
          deferred End is built & scheduled by :meth:`release_io_queue` at GC
          end), ``gc_events`` is ``[]``.

        ``build_end_event`` is only consumed on the busy path; the idle path
        never invokes it. A noop ``lambda t: None`` is acceptable on the idle
        path so callers that always know the end time may pass a cheap stub.
        """
        if not self._enable_gc or not self._gc_busy:
            # Idle (or GC disabled): direct phase-2 end time. _gc_free_at is
            # -inf unless a prior GC freed the SSD in the same instant, in which
            # case the release path already drained the queue.
            start_time = float(emit_at)
            if self._serialize_io:
                start_time = max(start_time, self._io_free_at)
            end_time = start_time + float(bw_latency)
            if self._serialize_io:
                self._io_free_at = end_time
            return False, end_time, []
        # Busy: delegate to the service policy (B6). full_block policy enqueues
        # (on_io_arrive_during_gc -> True); degraded_bandwidth (phase 5) stub
        # would admit with reduced bw — not released.
        if self._gc_policy.on_io_arrive_during_gc():
            self._io_queue.append(
                (float(emit_at), float(bw_latency), build_end_event)
            )
            return True, None, []
        # Phase 5 degraded-bandwidth path: IO is NOT queued. It is served
        # immediately at reduced effective bandwidth, possibly straddling
        # the GC end boundary. If the IO fits before GC frees the SSD, it
        # finishes at emit_at + eff_latency. Otherwise it pushes past the
        # GC end and finishes at gc_free_at + eff_latency.
        eff_latency = self._gc_policy.io_effective_latency(float(bw_latency))
        gc_remaining = max(0.0, self._gc_free_at - float(emit_at))
        if eff_latency <= gc_remaining:
            end_time = float(emit_at) + eff_latency
        else:
            end_time = self._gc_free_at + eff_latency
        return False, end_time, []

    def record_write(
        self, now: float, write_bytes: int, dp_id: Optional[int] = None
    ) -> List[object]:
        """Accrue completed-write bytes and fire GC if the threshold is crossed.

        Per decision point 1: the physical write is synchronous and HAS already
        happened (``store_blocks`` ran before this call). This method only (a)
        accrues the write bytes to the cumulative counter (B2) and (b) runs the
        fire check (P3.1). A fire that originates from THIS write must not stall
        the write itself: the fire check therefore skips when ``_gc_busy``
        (another GC is already handling a prior threshold crossing) so the
        in-progress write completes unimpeded; its bytes still accrue and will
        be re-checked at the next GC-end consecutive-fire probe (B7).

        Returns ``[GCStartEvent(now), GCEndEvent(now + stall)]`` when a GC
        fires, else ``[]``. ``enable_gc=False`` always returns ``[]`` and does
        NOT accrue the counter (phase-0/1/2 short-circuit; the counter stays 0
        so any future enable_gc flip starts from a clean baseline).
        """
        if not self._enable_gc:
            return []
        if write_bytes <= 0 and not self._gc_busy:
            # No bytes to accrue and no pending busy-phase re-check: nothing.
            return []
        if write_bytes > 0:
            self._gc_write_counter += int(write_bytes)
        # ``_gc_write_counter`` is cumulative for diagnostics, while threshold
        # crossing is measured from the previous fire. Without this gate, every
        # write after the first GC would fire another pass because the raw
        # cumulative counter remains permanently above the threshold.
        if (
            self._gc_write_counter - self._gc_counter_at_last_fire
        ) < self.gc_threshold_bytes:
            return []
        # P3.1 fire condition: threshold crossed AND idle. A write that crosses
        # while busy is left for the GCEnd consecutive-fire probe.
        return self.maybe_fire_gc(now)

    def maybe_fire_gc(self, now: float, chained: bool = False) -> List[object]:
        """Fire a single GC pass if the write counter crosses the threshold and
        the SSD is idle (B1 / B7 single-instance + consecutive-fire).

        Sampling is synchronous (G1): the lognormal stall is drawn here, so the
        RNG consumption order is exactly the (deterministic) call order. A busy
        SSD is never double-fired — the counter keeps accruing and is re-probed
        by :meth:`on_gc_end` after the current GC releases (B7 threshold slide).

        The raw ``counter >= threshold`` probe is retained for unit-level fire
        tests that manually set the counter past threshold and drive a single
        :meth:`on_gc_end`. Convergence of the B7 consecutive-fire probe in E2E
        (where cumulative writes permanently exceed the threshold and would
        otherwise re-fire at every GCEnd) is handled in :meth:`on_gc_end`, which
        gates its chained re-probe on writes that actually accrued during the
        just-finished GC window (B7 fires on new work, not on stale state).

        Parameters
        ----------
        now : float
            Current simulation time (seconds).
        chained : bool
            True when this fire is a chained (consecutive) GC triggered by
            ``on_gc_end`` (B7); False for a first fire from ``record_write``.

        Returns ``[GCStartEvent(now), GCEndEvent(now + stall)]`` on fire, else
        ``[]``. ``enable_gc=False`` always returns ``[]``.
        """
        if not self._enable_gc:
            return []
        if self._gc_busy:
            return []
        if self._gc_write_counter < self.gc_threshold_bytes:
            return []
        # Fire. Record the counter floor at fire so on_gc_end's chained re-probe
        # measures writes accrued during (not before) this GC window (B7 fix).
        self._gc_counter_at_last_fire = self._gc_write_counter
        # Sample the stall now (synchronous, deterministic in fire order).
        stall_sec = self._sample_stall_sec()
        stall_ms = stall_sec * 1000.0
        # Snapshot the IO queue depth and write counter at fire time.
        io_queue_depth_snapshot = len(self._io_queue)
        write_counter_snapshot = self._gc_write_counter
        self._gc_busy = True
        self._gc_free_at = float(now) + stall_sec
        # Import locally to avoid a circular import at module load time
        # (gc_events imports from frontier.types only, but keeping the lazy
        # import mirrors the existing event-emit pattern in the codebase).
        from frontier.events.gc_events import GCStartEvent, GCEndEvent

        return [
            GCStartEvent(
                float(now), self._gc_free_at, ssd_tier=self,
                io_queue_depth_at_start=io_queue_depth_snapshot,
                write_counter_at_fire=write_counter_snapshot,
            ),
            GCEndEvent(
                self._gc_free_at, ssd_tier=self,
                stall_ms=stall_ms,
                io_queue_depth_at_start=io_queue_depth_snapshot,
                write_counter_at_fire=write_counter_snapshot,
                chained=chained,
            ),
        ]

    def on_gc_end(self, gc_end_time: float) -> List[object]:
        """Release the FIFO IO queue, flip idle, probe consecutive fire.

        Called by :class:`GCEndEvent.handle_event`. Order matters for
        determinism (B7): (1) release the IO queue FIFO — each queued
        transport's End is built at ``max(emit_at, gc_end_time) + bw_latency``
        and added to the returned list (the SSD is still busy during release so
        any IO that happens to arrive concurrently would queue on the NEXT busy
        window, not this one), (2) flip ``_gc_busy`` False, (3) re-enter
        ``maybe_fire_gc(gc_end_time)`` so a counter still past the threshold
        (writes that accrued during the just-finished GC) fires a second
        consecutive GC pair immediately. The consecutive-fire RNG draw is
        therefore the next in the sequence after the first GC's — bit-stable.
        """
        if not self._enable_gc:
            return []
        # Capture the free-at BEFORE flipping busy, so release_io_queue sees the
        # correct floor for end times. (release_io_queue itself reads _gc_free_at.)
        release_events = self.release_io_queue(gc_end_time)
        # Now flip idle and probe for a chained GC (B7). Gate the chained
        # re-fire on writes that actually accrued DURING this GC window
        # (delta >= threshold vs ``_gc_counter_at_last_fire``, the counter floor
        # recorded at this GC's fire). The raw maybe_fire_gc probe is
        # counter>=threshold, which — since the cumulative counter never resets
        # (P3.2) — would unconditionally re-fire at every GCEnd once total
        # writes exceed one threshold, looping forever in E2E (phase 4).
        # Restricting B7's chained fire to fresh-work accumulation preserves the
        # "consecutive GC while writes keep stacking" semantics the unit
        # consecutive-fire test exercises, while converging on a steady counter.
        self._gc_busy = False
        chained: List[object] = []
        if (
            self._gc_write_counter - self._gc_counter_at_last_fire
        ) >= self.gc_threshold_bytes:
            chained = self.maybe_fire_gc(gc_end_time, chained=True)
        return release_events + chained

    def release_io_queue(self, gc_end_time: float) -> List[object]:
        """Drain ``_io_queue`` FIFO, building each deferred End at its GC-aware
        end time (B6-a / C2-a).

        Each queued IO's end time is ``max(emit_at, gc_end_time) + bw_latency``:
        a transport that arrived before GC ends waits until GC ends (plus its
        own bandwidth latency); a transport that arrived after would not have
        been queued (plan_io's idle path handled it). The IO queue is drained in
        arrival order (FIFO) to preserve determinism.
        """
        if not self._io_queue:
            return []
        released: List[object] = []
        floor = float(gc_end_time)
        if self._serialize_io:
            floor = max(floor, self._io_free_at)
        while self._io_queue:
            emit_at, bw_latency, build_end_event = self._io_queue.popleft()
            eff_bw = self._gc_policy.io_effective_latency(bw_latency)
            end_time = max(float(emit_at), floor) + eff_bw
            event = build_end_event(end_time)
            if event is not None:
                released.append(event)
            if self._serialize_io:
                floor = end_time
                self._io_free_at = end_time
        return released


class StripedSSDTier:
    """A logical KV tier striped across independent physical SSDs.

    Each logical hash has one shard on every accelerator. ``shards_per_drive``
    accelerator shards share a physical SSD, so one logical store contributes
    ``logical_bytes * shards_per_drive`` host-write bytes to every drive. I/O
    completes only after all drives finish; GC and media queues are independent
    per drive.
    """

    def __init__(
        self,
        *,
        num_drives: int,
        shards_per_drive: int,
        drives_per_group: Optional[int] = None,
        capacity_blocks: int,
        bytes_per_block: int,
        gc_random_seed: Optional[int] = None,
        **drive_kwargs,
    ) -> None:
        if num_drives < 1 or shards_per_drive < 1:
            raise ValueError("num_drives and shards_per_drive must be >= 1")
        self._shards_per_drive = int(shards_per_drive)
        self._drives_per_group = int(drives_per_group or num_drives)
        if int(num_drives) % self._drives_per_group != 0:
            raise ValueError("num_drives must be divisible by drives_per_group")
        seed = 42 if gc_random_seed is None else int(gc_random_seed)
        self._drives = [
            SSDTier(
                capacity_blocks,
                bytes_per_block * self._shards_per_drive,
                gc_random_seed=seed + drive_id,
                drive_id=drive_id,
                gc_initial_phase=(drive_id * 0.6180339887498949) % 1.0,
                **drive_kwargs,
            )
            for drive_id in range(int(num_drives))
        ]

    @property
    def drives(self) -> tuple[SSDTier, ...]:
        return tuple(self._drives)

    @property
    def capacity_blocks(self) -> int:
        return min(d.capacity_blocks for d in self._drives)

    @property
    def bytes_per_block(self) -> int:
        return self._drives[0].bytes_per_block // self._shards_per_drive

    @property
    def capacity_bytes(self) -> int:
        return sum(d.capacity_bytes for d in self._drives)

    @property
    def num_stored_blocks(self) -> int:
        return min(d.num_stored_blocks for d in self._drives)

    @property
    def enable_gc(self) -> bool:
        return any(d.enable_gc for d in self._drives)

    @property
    def io_queue_depth(self) -> int:
        return sum(d.io_queue_depth for d in self._drives)

    @property
    def gc_write_counter(self) -> int:
        return sum(d.gc_write_counter for d in self._drives)

    @property
    def gc_threshold_bytes(self) -> int:
        return self._drives[0].gc_threshold_bytes

    def _select_drives(self, dp_id: Optional[int]) -> list[SSDTier]:
        if dp_id is None:
            return self._drives
        num_groups = len(self._drives) // self._drives_per_group
        group = int(dp_id) % num_groups
        start = group * self._drives_per_group
        return self._drives[start : start + self._drives_per_group]

    def contains(self, block_hash: Hashable, dp_id: Optional[int] = None) -> bool:
        return all(d.contains(block_hash) for d in self._select_drives(dp_id))

    def store_blocks(self, block_hashes, dp_id: Optional[int] = None):
        hashes = list(block_hashes)
        results = [d.store_blocks(hashes) for d in self._select_drives(dp_id)]
        return results[0]

    def load_blocks(self, block_hashes, dp_id: Optional[int] = None):
        hashes = list(block_hashes)
        results = [d.load_blocks(hashes) for d in self._select_drives(dp_id)]
        return results[0]

    def reset(self) -> None:
        for drive in self._drives:
            drive.reset()

    def record_write(
        self, now: float, write_bytes: int, dp_id: Optional[int] = None
    ) -> List[object]:
        events: List[object] = []
        physical_bytes = int(write_bytes) * self._shards_per_drive
        for drive in self._select_drives(dp_id):
            events.extend(drive.record_write(now, physical_bytes))
        return events

    def plan_io(self, emit_at, bw_latency, build_end_event, dp_id=None):
        """Fan out one logical transfer and emit one End event at the barrier."""
        pending = {"count": 0, "max_end": float(emit_at)}

        def partial_factory(end_time):
            pending["count"] -= 1
            pending["max_end"] = max(pending["max_end"], float(end_time))
            if pending["count"] == 0:
                return build_end_event(pending["max_end"])
            return None

        queued_drives = []
        direct_ends = []
        gc_events: List[object] = []
        for drive in self._select_drives(dp_id):
            enqueued, end_time, events = drive.plan_io(
                emit_at, bw_latency, partial_factory
            )
            gc_events.extend(events)
            if enqueued:
                queued_drives.append(drive)
            else:
                direct_ends.append(float(end_time))
        if not queued_drives:
            return False, max(direct_ends), gc_events
        pending["count"] = len(queued_drives)
        pending["max_end"] = max(direct_ends, default=float(emit_at))
        return True, None, gc_events
