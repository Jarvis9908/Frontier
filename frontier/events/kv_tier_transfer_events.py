"""Phase 2 multi-tier KV transport event pairs (design §load/store) + Phase 6 two-stage store.

Two Start/End event pairs model the **synchronous-blocking** transport latency
of KV tier move:
- ``KVTierLoadStartEvent`` -> ``KVTierLoadEndEvent``: SSD -> GPU load that
  defers a below-hit request's admission until the load completes (P2.2). The
  End event re-admits the request (appends to running + emits a
  ReplicaScheduleEvent so the scheduler re-enters).
- ``KVTierStoreStartEvent`` -> ``KVTierStoreStage1EndEvent`` ->
  ``KVTierStoreEndEvent``: GPU -> SSD store that blocks a batch boundary
  only during stage 1 (GPU->DRAM host-link). Stage 2 (DRAM->SSD or GDS
  direct) runs asynchronously after the next batch is unblocked at
  Stage1End. The Start is emitted from ``GlobalBatchEndEvent`` INSTEAD of
  the usual ReplicaScheduleEvent; the Stage1End event emits the deferred
  ReplicaScheduleEvent.

Design J2: latency does NOT enter ExecutionTimePredictor. The latency IS the
time interval between the Start and End events; per-request time fields
(``_kv_tier_load_time`` / ``_kv_tier_store_time``) accrue it for TTFT/TPOT
breakdown. The actual SSD physical write (``_store_completed_chunks_instant``)
happens at batch_end during plan_store_for_batch, NOT in the End event, so the
state mutation is deterministic regardless of event ordering.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from frontier.events.base_event import BaseEvent
from frontier.types import ClusterType, EventType

if TYPE_CHECKING:
    from frontier.entities import Batch, Request
    from frontier.metrics import MetricsStore
    from frontier.scheduler import BaseGlobalScheduler


class KVTierLoadStartEvent(BaseEvent):
    """Emitted when a below-hit request's SSD->GPU load begins.

    The request is admitted with reserved HBM carry blocks before this event
    fires. The load runs in the background and sets
    ``_tier_load_ready_at`` on completion; ``GlobalBatchEndEvent`` gates the next
    ``ReplicaScheduleEvent`` until the load finishes.

    Phase 3 GC integration (B5 / B6): when the SSD tier is provided and a GC
    pass is in flight at ``self.time``, this handler asks ``ssd_tier.plan_io``
    whether the load must queue. If queued (``enqueued=True``), NO
    ``KVTierLoadEndEvent`` is emitted here — the End is built by
    :meth:`SSDTier.release_io_queue` at ``max(arrival, gc_end) + bw_latency``
    when GC releases. If not queued (idle, or GC disabled) the End is emitted at
    ``emit_at + bw_latency`` exactly as the phase 2 contract (bit-identical when
    GC is off).
    """

    def __init__(
        self,
        time: float,
        request: "Request",
        load_latency_sec: float,
        load_hashes: list,
        replica_id: int,
        dp_id: int,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        ssd_tier=None,
        background: bool = False,
        load_size_bytes: int = 0,
        raw_load_latency_sec: float = 0.0,
        layerwise_hidden_sec: float = 0.0,
        gds_enabled: bool = False,
    ) -> None:
        super().__init__(time, EventType.KV_TIER_LOAD_START)
        self._request = request
        self._load_latency_sec = float(load_latency_sec)
        self._load_hashes = list(load_hashes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._ssd_tier = ssd_tier
        self._background = bool(background)
        self._load_size_bytes = int(load_size_bytes)
        self._raw_load_latency_sec = float(
            raw_load_latency_sec or load_latency_sec
        )
        self._layerwise_hidden_sec = float(layerwise_hidden_sec)
        self._gds_enabled = bool(gds_enabled)
        self._batch_release_barrier = None

    def attach_batch_release_barrier(self, barrier: dict) -> None:
        """Release the deferred compute batch after every batch load finishes."""
        self._batch_release_barrier = barrier

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.kv_tier_transfer_events import KVTierLoadEndEvent

        # Record the request-level load window start (metrics field seeding).
        self._request.on_kv_tier_load_start(self.time)

        blocked_by_gc = {"value": False}

        def _build_end(end_time: float) -> "KVTierLoadEndEvent":
            return KVTierLoadEndEvent(
                end_time,
                self._request,
                self._load_latency_sec,
                self._load_hashes,
                self._replica_id,
                self._dp_id,
                self._cluster_type,
                start_time=self.time,
                background=self._background,
                load_size_bytes=self._load_size_bytes,
                raw_load_latency_sec=self._raw_load_latency_sec,
                layerwise_hidden_sec=self._layerwise_hidden_sec,
                blocked_by_gc=blocked_by_gc["value"],
                gds_enabled=self._gds_enabled,
                batch_release_barrier=self._batch_release_barrier,
            )

        # Phase 3 GC: ask the SSD whether this IO queues behind a GC pass.
        if self._ssd_tier is not None and self._ssd_tier.enable_gc:
            enqueued, end_time, _gc_events = self._ssd_tier.plan_io(
                self.time, self._load_latency_sec, _build_end,
                dp_id=self._dp_id,
            )
            if enqueued:
                blocked_by_gc["value"] = True
                # Queued: the End will be emitted by GCEnd.release_io_queue.
                return []
            assert end_time is not None
            return [_build_end(end_time)]
        # Idle path (GC disabled or no SSD tier): phase-2 contract.
        return [_build_end(self.time + self._load_latency_sec)]

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_chrome_trace(self) -> dict:
        """Chrome trace 'B' (begin) event for KV load span."""
        return {
            "name": f"KV_Load_req{self._request.id}",
            "ph": "B",
            "ts": self.time * 1e6,
            "pid": 3,
            "tid": self._request.id,
            "cat": "kv_load",
            "args": {
                "request_id": self._request.id,
                "num_hashes": len(self._load_hashes),
                "bw_latency_us": round(self._load_latency_sec * 1e6, 3),
                "background": getattr(self, "_background", False),
            },
        }


class KVTierLoadEndEvent(BaseEvent):
    """Emitted when a below-hit request's SSD->GPU load completes.

    Accrues the load time on the request, touches SSD LRU for the loaded hashes,
    sets ``_tier_load_ready_at`` so ``GlobalBatchEndEvent`` can gate decode progress,
    and returns no events. The ``ReplicaScheduleEvent`` gate is handled at the
    batch-end boundary, not here.

    Phase 3 GC (note #3): the accrual duration is the wall-clock interval
    ``end_time - start_time`` (NOT the bare bandwidth latency). When a GC pass
    delayed this load, the End time is ``max(arrival, gc_end) + bw_latency``,
    so the interval naturally folds the GC wait into ``_kv_tier_load_time``.
    With ``enable_gc=False`` (or no SSD stall), ``end - start == bw_latency``,
    so the accrual is bit-identical to phase 2.
    """

    def __init__(
        self,
        time: float,
        request: "Request",
        load_latency_sec: float,
        load_hashes: list,
        replica_id: int,
        dp_id: int,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        start_time: float = 0.0,
        background: bool = False,
        load_size_bytes: int = 0,
        raw_load_latency_sec: float = 0.0,
        layerwise_hidden_sec: float = 0.0,
        blocked_by_gc: bool = False,
        gds_enabled: bool = False,
        batch_release_barrier: Optional[dict] = None,
    ) -> None:
        super().__init__(time, EventType.KV_TIER_LOAD_END)
        self._request = request
        self._load_latency_sec = float(load_latency_sec)
        self._load_hashes = list(load_hashes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._start_time = float(start_time)
        self._background = bool(background)
        self._load_size_bytes = int(load_size_bytes)
        self._raw_load_latency_sec = float(
            raw_load_latency_sec or load_latency_sec
        )
        self._layerwise_hidden_sec = float(layerwise_hidden_sec)
        self._blocked_by_gc = bool(blocked_by_gc)
        self._gds_enabled = bool(gds_enabled)
        self._batch_release_barrier = batch_release_barrier

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        # Accrue the load window on the request (feeds TTFT_KV_TIER_LOAD). Use
        # the wall-clock interval so GC queueing wait is folded in (note #3).
        duration = max(0.0, self.time - self._start_time)
        extra_wait = max(0.0, duration - self._load_latency_sec)
        gc_blocked = extra_wait if self._blocked_by_gc else 0.0
        self._request.on_kv_tier_load_complete(
            self.time,
            duration,
            raw_load_time=self._raw_load_latency_sec,
            layerwise_hidden_time=self._layerwise_hidden_sec,
            queue_wait_time=extra_wait,
            gc_blocked_time=gc_blocked,
        )

        # Emit KV load trace event.
        gc_queue_wait_ms = gc_blocked * 1000.0
        bw_latency_ms = self._load_latency_sec * 1000.0
        metrics_store.emit_kv_load_trace(
            ts_start=self._start_time,
            duration_ms=duration * 1000.0,
            num_hashes=len(self._load_hashes),
            load_size_bytes=self._load_size_bytes,
            bw_latency_ms=bw_latency_ms,
            gc_queue_wait_ms=gc_queue_wait_ms,
            background=True,  # always background in token-skip model
            request_ids=[str(self._request.id)],
            replica_id=self._replica_id,
            dp_id=self._dp_id,
            cluster_type=self._cluster_type,
            gds_enabled=self._gds_enabled,
        )

        # The request was already admitted with reserved carry blocks; record
        # the ready timestamp so
        # GlobalBatchEndEvent can gate decode progress.
        if not self._request.is_prefill_complete:
            self._request._tier_load_ready_at = self.time

        # SSD LRU touch for loaded hashes.
        cluster_scheduler = scheduler.get_cluster_scheduler(self._cluster_type)
        replica_scheduler = cluster_scheduler.get_dp_replica_scheduler(
            self._replica_id, self._dp_id
        )
        kv_cache_manager = getattr(replica_scheduler, "_kv_cache_manager", None)
        if kv_cache_manager is not None:
            kv_cache_manager.on_load_complete(
                self._request, self._load_hashes, dp_id=self._dp_id
            )

        # The effective load latency already accounts for analytical layer-wise
        # compute overlap.  Do not run the whole batch concurrently a second
        # time: ReplicaScheduleEvent defers BatchStageArrivalEvent behind this
        # barrier, and the final load completion releases it.
        if self._batch_release_barrier is not None:
            self._batch_release_barrier["remaining"] -= 1
            if self._batch_release_barrier["remaining"] == 0:
                batch_event = self._batch_release_barrier["event"]
                # The event was constructed at schedule time but deliberately
                # withheld from the DES heap.  Stamp its actual release time;
                # otherwise reinserting it here would create a past-dated event
                # and erase the load delay from TTFT.
                batch_event._time = self.time
                batch_event._priority_number = (
                    batch_event._time,
                    batch_event._id,
                    batch_event.event_type,
                )
                return [batch_event]
        return []

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_chrome_trace(self) -> dict:
        """Chrome trace 'E' (end) event for KV load span."""
        duration_us = round(max(0.0, self.time - self._start_time) * 1e6, 3)
        return {
            "name": f"KV_Load_req{self._request.id}",
            "ph": "E",
            "ts": self.time * 1e6,
            "pid": 3,
            "tid": self._request.id,
            "cat": "kv_load",
            "args": {
                "request_id": self._request.id,
                "duration_us": duration_us,
                "background": getattr(self, "_background", False),
            },
        }


class KVTierStoreStartEvent(BaseEvent):
    """Emitted from GlobalBatchEndEvent when a batch's store has positive latency.

    Phase 6 (two-stage store): replaces the single KVTierStoreEndEvent with a
    two-stage chain: KVTierStoreStage1EndEvent (GPU->DRAM host-link completion)
    -> KVTierStoreEndEvent (DRAM->SSD async write). Stage 1 blocks the next
    batch (ReplicaScheduleEvent deferred to Stage1End); Stage 2 runs
    asynchronously after the next batch is unblocked.

    Backward compat: when ``stage1_latency_sec`` is not provided
    (``None``), stage 1 = the old ``store_latency_sec`` and stage 2 = 0,
    preserving the single-stage blocking behavior exactly.

    Phase 3 GC: only stage 2 (SSD write) goes through ``ssd_tier.plan_io``.
    Stage 1 (host-link only) is never queued behind GC.
    """

    def __init__(
        self,
        time: float,
        store_latency_sec: float,
        requests: list,
        total_bytes: int,
        replica_id: int,
        dp_id: int,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        ssd_tier=None,
        deferred: bool = False,
        stage1_latency_sec: "float | None" = None,
        stage2_latency_sec: "float | None" = None,
        gc_write_bytes: int = 0,
    ) -> None:
        super().__init__(time, EventType.KV_TIER_STORE_START)
        self._requests = list(requests)
        self._total_bytes = int(total_bytes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._ssd_tier = ssd_tier
        self._deferred = bool(deferred)
        self._gc_write_bytes = int(gc_write_bytes)
        # Phase 6: two-stage split. When the caller provides explicit stage
        # latencies, use them; otherwise fall back to the old single-stage
        # behaviour (all latency is stage 1, stage 2 is zero).
        if stage1_latency_sec is not None:
            self._stage1_latency_sec = float(stage1_latency_sec)
            self._stage2_latency_sec = float(stage2_latency_sec) if stage2_latency_sec is not None else 0.0
            self._store_latency_sec = self._stage1_latency_sec + self._stage2_latency_sec
        else:
            self._store_latency_sec = float(store_latency_sec)
            self._stage1_latency_sec = self._store_latency_sec
            self._stage2_latency_sec = 0.0

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.kv_tier_transfer_events import (
            KVTierStoreStage1EndEvent,
        )

        # Seed the per-request store window start timestamp (unchanged).
        for req in self._requests:
            req.on_kv_tier_store_start(self.time)

        # Stage 1 end time: host-link transfer (not an SSD IO, never queued).
        stage1_end_time = self.time + self._stage1_latency_sec

        def _build_stage1_end(end_time: float) -> "KVTierStoreStage1EndEvent":
            return KVTierStoreStage1EndEvent(
                end_time,
                stage1_latency_sec=self._stage1_latency_sec,
                stage2_latency_sec=self._stage2_latency_sec,
                requests=self._requests,
                total_bytes=self._total_bytes,
                replica_id=self._replica_id,
                dp_id=self._dp_id,
                cluster_type=self._cluster_type,
                ssd_tier=self._ssd_tier,
                start_time=self.time,
                deferred=self._deferred,
                gc_write_bytes=self._gc_write_bytes,
            )

        # Stage 1 is never an SSD IO — emit directly at host-link completion.
        return [_build_stage1_end(stage1_end_time)]

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_chrome_trace(self) -> dict:
        """Chrome trace 'B' (begin) event for KV store span."""
        return {
            "name": "KV_Store",
            "ph": "B",
            "ts": self.time * 1e6,
            "pid": 2,
            "tid": self._replica_id,
            "cat": "kv_store",
            "args": {
                "request_ids": [r.id for r in self._requests],
                "total_bytes": self._total_bytes,
                "bw_latency_us": round(self._store_latency_sec * 1e6, 3),
                "stage1_us": round(self._stage1_latency_sec * 1e6, 3),
                "stage2_us": round(self._stage2_latency_sec * 1e6, 3),
                "deferred": getattr(self, "_deferred", False),
            },
        }


class KVTierStoreStage1EndEvent(BaseEvent):
    """Emitted when the GPU->DRAM host-link transfer completes (Phase 6 store stage 1).

    Stage 1 is the synchronous GPU-to-CPU ``memcpy`` over the host link
    (PCIe / NVLink). It does NOT involve the SSD, so it is never queued
    behind GC. This event:

    1. Accrues the stage-1 duration on each request.
    2. Plans the stage-2 (DRAM->SSD) transport via :meth:`SSDTier.plan_io`
       (which may queue behind GC).
    3. Emits the deferred ``ReplicaScheduleEvent`` so the next batch can
       schedule immediately after stage 1 (unless ``deferred=True`` for
       Phase 5 async store).
    4. Emits (or queues) the ``KVTierStoreEndEvent`` for stage 2.

    The total end-to-end store interval (Start -> final End) equals
    ``stage1_latency + stage2_latency [+ GC stall]`` and is bit-identical
    to the pre-Phase-6 single-stage total when ``enable_gc=False``.
    """

    def __init__(
        self,
        time: float,
        stage1_latency_sec: float,
        stage2_latency_sec: float,
        requests: list,
        total_bytes: int,
        replica_id: int,
        dp_id: int,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        ssd_tier=None,
        start_time: float = 0.0,
        deferred: bool = False,
        gc_write_bytes: int = 0,
    ) -> None:
        super().__init__(time, EventType.KV_TIER_STORE_STAGE1_END)
        self._stage1_latency_sec = float(stage1_latency_sec)
        self._stage2_latency_sec = float(stage2_latency_sec)
        self._requests = list(requests)
        self._total_bytes = int(total_bytes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._ssd_tier = ssd_tier
        self._start_time = float(start_time)
        self._deferred = bool(deferred)
        self._gc_write_bytes = int(gc_write_bytes)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.kv_tier_transfer_events import KVTierStoreEndEvent
        from frontier.events.replica_schedule_event import ReplicaScheduleEvent

        # Accrue stage-1 duration on each request.
        stage1_duration = max(0.0, self.time - self._start_time)
        for req in self._requests:
            req.on_kv_tier_store_stage1_complete(self.time, stage1_duration)

        events: List[BaseEvent] = []

        # ---- Stage 2: DRAM -> SSD (or GDS direct) ----
        # This IS an SSD IO: plan_io with GC check.
        stage2_end_time = self.time + self._stage2_latency_sec

        def _build_stage2_end(end_time: float) -> "KVTierStoreEndEvent":
            return KVTierStoreEndEvent(
                end_time,
                self._stage2_latency_sec,
                self._requests,
                self._total_bytes,
                self._replica_id,
                self._dp_id,
                self._cluster_type,
                start_time=self._start_time,   # original store Start
                stage1_end_time=self.time,     # stage-1 boundary
                deferred=self._deferred,
                ssd_tier=self._ssd_tier,
                gc_write_bytes=self._gc_write_bytes,
                dp_id_for_gc=self._dp_id,
            )

        if self._ssd_tier is not None and self._ssd_tier.enable_gc:
            enqueued, end_time, _gc = self._ssd_tier.plan_io(
                self.time, self._stage2_latency_sec, _build_stage2_end,
                dp_id=self._dp_id,
            )
            if enqueued:
                # Stage 2 queued behind GC; GCEnd.release_io_queue emits End.
                pass  # no stage-2 end emitted now
            else:
                assert end_time is not None
                events.append(_build_stage2_end(end_time))
        else:
            events.append(_build_stage2_end(stage2_end_time))

        # ---- ReplicaScheduleEvent (unblock next batch) ----
        # Stage 1 completion means GPU is free. Emit schedule-next now
        # (unless store is deferred -- Phase 5 non-blocking mode).
        if not self._deferred:
            events.append(
                ReplicaScheduleEvent(
                    self.time, self._replica_id, self._cluster_type, self._dp_id,
                )
            )

        return events

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_chrome_trace(self) -> dict:
        """Chrome trace 'I' (instant) event marking the stage-1 end boundary."""
        duration_us = round(max(0.0, self.time - self._start_time) * 1e6, 3)
        return {
            "name": "KV_Store_Stage1_End",
            "ph": "i",
            "ts": self.time * 1e6,
            "pid": 2,
            "tid": self._replica_id,
            "cat": "kv_store",
            "s": "g",
            "args": {
                "request_ids": [r.id for r in self._requests],
                "total_bytes": self._total_bytes,
                "stage1_duration_us": duration_us,
                "stage2_pending_us": round(self._stage2_latency_sec * 1e6, 3),
                "deferred": self._deferred,
            },
        }


class KVTierStoreEndEvent(BaseEvent):
    """Emitted when a batch's GPU->SSD store stage-2 (DRAM->SSD) completes.

    Phase 6: this event now represents ONLY the async stage-2 completion
    (DRAM->SSD write or GDS direct). The next-batch ``ReplicaScheduleEvent``
    was already emitted by ``KVTierStoreStage1EndEvent``. This handler accrues
    the total end-to-end store duration (stage1 + stage2 + GC stall), emits the
    KV store trace, then records the completed SSD write and may emit a new GC
    event pair.

    The accrual duration is the wall-clock interval ``end_time -
    start_time`` (start_time = original KVTierStoreStartEvent emit time),
    so GC queueing wait naturally folds into ``_kv_tier_store_time``.
    ``enable_gc=False`` keeps it bit-identical to phase 2
    (``end - start == bw_latency``).

    Phase 6 stage breakout: ``stage1_end_time`` records the boundary
    between stage 1 (host-link) and stage 2 (SSD write), enabling
    fine-grained trace analysis.
    """

    def __init__(
        self,
        time: float,
        store_latency_sec: float,
        requests: list,
        total_bytes: int,
        replica_id: int,
        dp_id: int,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        start_time: float = 0.0,
        deferred: bool = False,
        stage1_end_time: "float | None" = None,
        ssd_tier=None,
        gc_write_bytes: int = 0,
        dp_id_for_gc: "int | None" = None,
    ) -> None:
        super().__init__(time, EventType.KV_TIER_STORE_END)
        self._store_latency_sec = float(store_latency_sec)
        self._requests = list(requests)
        self._total_bytes = int(total_bytes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._start_time = float(start_time)
        self._deferred = bool(deferred)
        # Phase 6: stage-1 end time for trace breakout. When None
        # (backward compat, pre-Phase-6 callers), treat as start_time.
        self._stage1_end_time = (
            float(stage1_end_time) if stage1_end_time is not None
            else float(start_time)
        )
        self._ssd_tier = ssd_tier
        self._gc_write_bytes = int(gc_write_bytes)
        self._dp_id_for_gc = dp_id_for_gc

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        duration = max(0.0, self.time - self._start_time)
        for req in self._requests:
            req.on_kv_tier_store_complete(self.time, duration)

        gc_events: List[BaseEvent] = []
        if self._ssd_tier is not None and self._gc_write_bytes > 0:
            gc_events = self._ssd_tier.record_write(
                self.time,
                self._gc_write_bytes,
                dp_id=self._dp_id_for_gc,
            )

        # Phase 6 stage breakout for fine-grained trace.
        stage1_duration = max(0.0, self._stage1_end_time - self._start_time)
        stage1_duration_ms = stage1_duration * 1000.0

        # Emit KV store trace event (Phase C).
        # gc_queue_wait = total - stage1 - stage2 = pure GC queue wait.
        gc_queue_wait_ms = max(0.0, (duration - stage1_duration - self._store_latency_sec) * 1000.0)
        bw_latency_ms = self._store_latency_sec * 1000.0
        metrics_store.emit_kv_store_trace(
            ts_start=self._start_time,
            duration_ms=duration * 1000.0,
            store_size_bytes=self._total_bytes,
            bw_latency_ms=bw_latency_ms,
            gc_queue_wait_ms=gc_queue_wait_ms,
            deferred=self._deferred,
            request_ids=[str(r.id) for r in self._requests],
            replica_id=self._replica_id,
            dp_id=self._dp_id,
            cluster_type=self._cluster_type,
            stage1_duration_ms=stage1_duration_ms,
            stage1_end_time=self._stage1_end_time,
        )

        # Phase 5: deferred store records metrics only (no ReplicaScheduleEvent).
        # ReplicaScheduleEvent was already emitted by Stage1End; only a GC pair
        # caused by this completed write may be returned here.
        return gc_events

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_chrome_trace(self) -> dict:
        """Chrome trace 'E' (end) event for KV store span."""
        duration_us = round(max(0.0, self.time - self._start_time) * 1e6, 3)
        stage1_duration_us = round(
            max(0.0, self._stage1_end_time - self._start_time) * 1e6, 3,
        )
        return {
            "name": "KV_Store",
            "ph": "E",
            "ts": self.time * 1e6,
            "pid": 2,
            "tid": self._replica_id,
            "cat": "kv_store",
            "args": {
                "request_ids": [r.id for r in self._requests],
                "total_bytes": self._total_bytes,
                "duration_us": duration_us,
                "stage1_duration_us": stage1_duration_us,
                "deferred": getattr(self, "_deferred", False),
            },
        }
