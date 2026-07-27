"""Phase 2 multi-tier KV transport event pairs (design §load/store).

Two Start/End event pairs model the **synchronous-blocking** transport latency
of KV tier move:
- ``KVTierLoadStartEvent`` -> ``KVTierLoadEndEvent``: SSD -> GPU load that
  defers a below-hit request's admission until the load completes (P2.2). The
  End event re-admits the request (appends to running + emits a
  ReplicaScheduleEvent so the scheduler re-enters).
- ``KVTierStoreStartEvent`` -> ``KVTierStoreEndEvent``: GPU -> SSD store that
  blocks a batch boundary -> next batch (F1.1). The Start is emitted from
  ``GlobalBatchEndEvent`` INSTEAD of the usual ReplicaScheduleEvent; the End
  event emits the deferred ReplicaScheduleEvent.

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
    """Emitted when a below-hit request's SSD->GPU load begins (admit-defer).

    Phase 2 load is synchronous-blocking for THAT request only: the request is
    held out of ``_running_requests`` in a ``_pending_tier_load_requests`` set
    until the load completes. Other requests continue scheduling normally.

    Phase 3 GC integration (B5 / B6): when the SSD tier is provided and a GC
    pass is in flight at ``self.time``, this handler asks ``ssd_tier.plan_io``
    whether the load must queue. If queued (``enqueued=True``), NO
    ``KVTierLoadEndEvent`` is emitted here — the End is built by
    :meth:`SSDTier.release_io_queue` at ``max(arrival, gc_end) + bw_latency``
    when GC releases. If not queued (idle, or GC disabled) the End is emitted at
    ``emit_at + bw_latency`` exactly as phase 2 (bit-identical when GC is off).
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
        prefetch_info: "dict | None" = None,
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
        self._prefetch_info: dict = prefetch_info if prefetch_info is not None else {"hit_count": 0, "miss_count": 0}

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.kv_tier_transfer_events import KVTierLoadEndEvent

        # Record the request-level load window start (metrics field seeding).
        self._request.on_kv_tier_load_start(self.time)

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
                prefetch_info=self._prefetch_info,
            )

        # Phase 3 GC: ask the SSD whether this IO queues behind a GC pass.
        if self._ssd_tier is not None and self._ssd_tier.enable_gc:
            enqueued, end_time, _gc_events = self._ssd_tier.plan_io(
                self.time, self._load_latency_sec, _build_end,
            )
            if enqueued:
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

    Re-admits the deferred request: touches SSD LRU for the loaded hashes,
    accrues the load time on the request, then calls the scheduler's
    ``_complete_tier_load`` to append it to ``_running_requests`` and emit a
    ReplicaScheduleEvent so the scheduler re-enters.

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
        prefetch_info: "dict | None" = None,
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
        self._prefetch_info: dict = prefetch_info if prefetch_info is not None else {"hit_count": 0, "miss_count": 0}

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        # Accrue the load window on the request (feeds TTFT_KV_TIER_LOAD). Use
        # the wall-clock interval so GC queueing wait is folded in (note #3).
        duration = max(0.0, self.time - self._start_time)
        self._request.on_kv_tier_load_complete(self.time, duration)

        # Emit KV load trace event (Phase B).
        gc_queue_wait_ms = max(0.0, (duration - self._load_latency_sec) * 1000.0)
        bw_latency_ms = self._load_latency_sec * 1000.0
        metrics_store.emit_kv_load_trace(
            ts_start=self._start_time,
            duration_ms=duration * 1000.0,
            num_hashes=len(self._load_hashes),
            load_size_bytes=self._load_size_bytes,
            bw_latency_ms=bw_latency_ms,
            gc_queue_wait_ms=gc_queue_wait_ms,
            background=self._background,
            request_ids=[str(self._request.id)],
            replica_id=self._replica_id,
            dp_id=self._dp_id,
            cluster_type=self._cluster_type,
            gds_enabled=False,
        )

        # Phase E: emit prefetch hit/miss trace after load completes.
        if self._prefetch_info.get("hit_count", 0) > 0 or self._prefetch_info.get("miss_count", 0) > 0:
            metrics_store.emit_prefetch_trace(
                ts_start=self._start_time,
                request_id=self._request.id,
                hit_count=int(self._prefetch_info.get("hit_count", 0)),
                miss_count=int(self._prefetch_info.get("miss_count", 0)),
                replica_id=self._replica_id,
                dp_id=self._dp_id,
                cluster_type=self._cluster_type,
            )

        # Phase 5 async load (background=True): the request was already admitted
        # to running; the load finishes in the background. Record the ready
        # timestamp so GlobalBatchEndEvent can gate decode progress, then return
        # no events (no _complete_tier_load, no ReplicaScheduleEvent).
        if self._background:
            if not self._request.is_prefill_complete:
                self._request._tier_load_ready_at = self.time
            return []

        from frontier.events.replica_schedule_event import ReplicaScheduleEvent

        cluster_scheduler = scheduler.get_cluster_scheduler(self._cluster_type)
        replica_scheduler = cluster_scheduler.get_dp_replica_scheduler(
            self._replica_id, self._dp_id
        )
        # Re-admit: touch SSD LRU for loaded hashes + remove from pending +
        # append to running. The manager does the SSD LRU touch; the scheduler
        # does the running-append defensively.
        replica_scheduler._complete_tier_load(self._request, self._load_hashes)

        # Emit the deferred ReplicaScheduleEvent so the scheduler re-enters and
        # the now-admitted request can join a batch.
        return [
            ReplicaScheduleEvent(
                self.time, self._replica_id, self._cluster_type, self._dp_id
            )
        ]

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

    Replaces the usual ReplicaScheduleEvent returned by GlobalBatchEndEvent; the
    next ReplicaScheduleEvent is deferred to the store End time. The physical
    SSD write already happened at batch_end (``_store_completed_chunks_instant``)
    so this event pair only models the transport time interval.

    Phase 3 GC (B5 / B6): when the SSD tier is provided and a GC pass is in
    flight at ``self.time``, this handler asks ``ssd_tier.plan_io`` whether the
    store must queue. If queued, NO ``KVTierStoreEndEvent`` is emitted here —
    the End is built at GC release time. The ``gc_events`` returned by
    ``plan_io`` are currently always empty (GC fires from the write path, not
    the IO path) but threaded through for future symmetry. Idle path emits the
    End at ``emit_at + bw_latency`` exactly as phase 2.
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
    ) -> None:
        super().__init__(time, EventType.KV_TIER_STORE_START)
        self._store_latency_sec = float(store_latency_sec)
        self._requests = list(requests)
        self._total_bytes = int(total_bytes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._ssd_tier = ssd_tier
        self._deferred = bool(deferred)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.kv_tier_transfer_events import KVTierStoreEndEvent

        # Seed the per-request store window start timestamp.
        for req in self._requests:
            req.on_kv_tier_store_start(self.time)

        def _build_end(end_time: float) -> "KVTierStoreEndEvent":
            return KVTierStoreEndEvent(
                end_time,
                self._store_latency_sec,
                self._requests,
                self._total_bytes,
                self._replica_id,
                self._dp_id,
                self._cluster_type,
                start_time=self.time,
                deferred=self._deferred,
            )

        # Phase 3 GC: ask the SSD whether this IO queues behind a GC pass.
        if self._ssd_tier is not None and self._ssd_tier.enable_gc:
            enqueued, end_time, _gc_events = self._ssd_tier.plan_io(
                self.time, self._store_latency_sec, _build_end,
            )
            if enqueued:
                # Queued: the End will be emitted by GCEnd.release_io_queue.
                return []
            assert end_time is not None
            return [_build_end(end_time)]
        # Idle path (GC disabled or no SSD tier): phase-2 contract.
        return [_build_end(self.time + self._store_latency_sec)]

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
                "deferred": getattr(self, "_deferred", False),
            },
        }


class KVTierStoreEndEvent(BaseEvent):
    """Emitted when a batch's GPU->SSD store completes.

    Accrues the store time on each request (feeds TPOT_KV_TIER_STORE) and emits
    the deferred ReplicaScheduleEvent so the next batch can schedule.

    Phase 3 GC (note #3): the accrual duration is the wall-clock interval
    ``end_time - start_time`` so GC queueing wait folds into
    ``_kv_tier_store_time``. ``enable_gc=False`` keeps it bit-identical to
    phase 2 (``end - start == bw_latency``).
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

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        duration = max(0.0, self.time - self._start_time)
        for req in self._requests:
            req.on_kv_tier_store_complete(self.time, duration)

        # Emit KV store trace event (Phase C).
        gc_queue_wait_ms = max(0.0, (duration - self._store_latency_sec) * 1000.0)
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
        )

        # Phase 5: deferred store records metrics only (no ReplicaScheduleEvent).
        # The next-batch schedule was NOT blocked by this store; the caller
        # (GlobalBatchEndEvent) already emitted the ReplicaScheduleEvent
        # alongside the store Start.
        if self._deferred:
            return []

        from frontier.events.replica_schedule_event import ReplicaScheduleEvent

        # Emit the deferred next-batch schedule event.
        return [
            ReplicaScheduleEvent(
                self.time, self._replica_id, self._cluster_type, self._dp_id
            )
        ]

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_chrome_trace(self) -> dict:
        """Chrome trace 'E' (end) event for KV store span."""
        duration_us = round(max(0.0, self.time - self._start_time) * 1e6, 3)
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
                "deferred": getattr(self, "_deferred", False),
            },
        }
