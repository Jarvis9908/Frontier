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
    ) -> None:
        super().__init__(time, EventType.KV_TIER_LOAD_START)
        self._request = request
        self._load_latency_sec = float(load_latency_sec)
        self._load_hashes = list(load_hashes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.kv_tier_transfer_events import KVTierLoadEndEvent

        # Record the request-level load window start (metrics field seeding).
        self._request.on_kv_tier_load_start(self.time)
        end_time = self.time + self._load_latency_sec
        return [
            KVTierLoadEndEvent(
                end_time,
                self._request,
                self._load_latency_sec,
                self._load_hashes,
                self._replica_id,
                self._dp_id,
                self._cluster_type,
            )
        ]

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type


class KVTierLoadEndEvent(BaseEvent):
    """Emitted when a below-hit request's SSD->GPU load completes.

    Re-admits the deferred request: touches SSD LRU for the loaded hashes,
    accrues the load time on the request, then calls the scheduler's
    ``_complete_tier_load`` to append it to ``_running_requests`` and emit a
    ReplicaScheduleEvent so the scheduler re-enters.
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
    ) -> None:
        super().__init__(time, EventType.KV_TIER_LOAD_END)
        self._request = request
        self._load_latency_sec = float(load_latency_sec)
        self._load_hashes = list(load_hashes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.replica_schedule_event import ReplicaScheduleEvent

        # Accrue the load window on the request (feeds TTFT_KV_TIER_LOAD).
        self._request.on_kv_tier_load_complete(self.time, self._load_latency_sec)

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


class KVTierStoreStartEvent(BaseEvent):
    """Emitted from GlobalBatchEndEvent when a batch's store has positive latency.

    Replaces the usual ReplicaScheduleEvent returned by GlobalBatchEndEvent; the
    next ReplicaScheduleEvent is deferred to the store End time. The physical
    SSD write already happened at batch_end (``_store_completed_chunks_instant``)
    so this event pair only models the transport time interval.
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
    ) -> None:
        super().__init__(time, EventType.KV_TIER_STORE_START)
        self._store_latency_sec = float(store_latency_sec)
        self._requests = list(requests)
        self._total_bytes = int(total_bytes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.kv_tier_transfer_events import KVTierStoreEndEvent

        # Seed the per-request store window start timestamp.
        for req in self._requests:
            req.on_kv_tier_store_start(self.time)
        end_time = self.time + self._store_latency_sec
        return [
            KVTierStoreEndEvent(
                end_time,
                self._store_latency_sec,
                self._requests,
                self._total_bytes,
                self._replica_id,
                self._dp_id,
                self._cluster_type,
            )
        ]

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type


class KVTierStoreEndEvent(BaseEvent):
    """Emitted when a batch's GPU->SSD store completes.

    Accrues the store time on each request (feeds TPOT_KV_TIER_STORE) and emits
    the deferred ReplicaScheduleEvent so the next batch can schedule.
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
    ) -> None:
        super().__init__(time, EventType.KV_TIER_STORE_END)
        self._store_latency_sec = float(store_latency_sec)
        self._requests = list(requests)
        self._total_bytes = int(total_bytes)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        from frontier.events.replica_schedule_event import ReplicaScheduleEvent

        for req in self._requests:
            req.on_kv_tier_store_complete(self.time, self._store_latency_sec)

        # Emit the deferred next-batch schedule event.
        return [
            ReplicaScheduleEvent(
                self.time, self._replica_id, self._cluster_type, self._dp_id
            )
        ]

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type
