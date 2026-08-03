"""SSD GC start/end event pair (per-domain long-tail latency windows).

The pair is emitted when :class:`SsdGcState` fires a pass: ``SSDGcStartEvent``
is a marker at the window open (the state machine is already busy), and
``SSDGcEndEvent`` releases the deferred I/O queue, flips the SSD idle, and
probes a chained pass. The released End events are returned by
``SsdGcState.on_gc_end`` and re-enter the DES heap from this handler.

Design reference: ``docs/roadmap/ssd-gc-long-tail-latency-design.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from frontier.events.base_event import BaseEvent
from frontier.kv_cache_transfer.ssd_gc_state import GcPass, SsdGcState
from frontier.types import ClusterType, EventType

if TYPE_CHECKING:
    from frontier.metrics import MetricsStore
    from frontier.scheduler import BaseGlobalScheduler


def build_gc_event_pair(
    gc_pass: GcPass,
    ssd_gc_state: SsdGcState,
    *,
    replica_id: int,
    dp_id: int,
    cluster_type: ClusterType,
    domain_id: int,
) -> List[BaseEvent]:
    """Build the [SSDGcStartEvent, SSDGcEndEvent] pair for a fired pass."""
    return [
        SSDGcStartEvent(
            gc_pass.start_time,
            gc_pass,
            ssd_gc_state=ssd_gc_state,
            replica_id=replica_id,
            dp_id=dp_id,
            cluster_type=cluster_type,
            domain_id=domain_id,
        ),
        SSDGcEndEvent(
            gc_pass.end_time,
            gc_pass,
            ssd_gc_state=ssd_gc_state,
            replica_id=replica_id,
            dp_id=dp_id,
            cluster_type=cluster_type,
            domain_id=domain_id,
        ),
    ]


class SSDGcStartEvent(BaseEvent):
    """Marker that a GC pass opened at ``self.time``."""

    def __init__(
        self,
        time: float,
        gc_pass: GcPass,
        *,
        ssd_gc_state: SsdGcState,
        replica_id: int = 0,
        dp_id: int = 0,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        domain_id: int = 0,
    ) -> None:
        super().__init__(time, EventType.GC_START)
        self._gc_pass = gc_pass
        self._ssd_gc_state = ssd_gc_state
        self._replica_id = int(replica_id)
        self._dp_id = int(dp_id)
        self._cluster_type = cluster_type
        self._domain_id = int(domain_id)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        return []

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_dict(self) -> dict:
        return {
            "time": self.time,
            "event_type": self.event_type.name,
            "replica_id": self._replica_id,
            "dp_id": self._dp_id,
            "cluster_type": self._cluster_type.name,
            "domain_id": self._domain_id,
            "gc_end_time": self._gc_pass.end_time,
            "stall_ms": self._gc_pass.stall_ms,
            "io_queue_depth_at_start": self._gc_pass.io_queue_depth_at_start,
            "write_counter_at_fire": self._gc_pass.write_counter_at_fire,
            "chained": self._gc_pass.chained,
            "gc_parameter_source": self._ssd_gc_state.parameter_source,
            "usage_at_fire": self._gc_pass.usage_at_fire,
        }


class SSDGcEndEvent(BaseEvent):
    """Release a GC pass: drain the deferred I/O queue and probe chained fire."""

    def __init__(
        self,
        time: float,
        gc_pass: GcPass,
        *,
        ssd_gc_state: SsdGcState,
        replica_id: int = 0,
        dp_id: int = 0,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        domain_id: int = 0,
    ) -> None:
        super().__init__(time, EventType.GC_END)
        self._gc_pass = gc_pass
        self._ssd_gc_state = ssd_gc_state
        self._replica_id = int(replica_id)
        self._dp_id = int(dp_id)
        self._cluster_type = cluster_type
        self._domain_id = int(domain_id)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        released, chained = self._ssd_gc_state.on_gc_end(self.time)
        events: List[BaseEvent] = []
        for event in released:
            if event is not None:
                events.append(event)
        if chained is not None:
            events.extend(
                build_gc_event_pair(
                    chained,
                    self._ssd_gc_state,
                    replica_id=self._replica_id,
                    dp_id=self._dp_id,
                    cluster_type=self._cluster_type,
                    domain_id=self._domain_id,
                )
            )
        metrics_store.on_ssd_gc(
            gc_pass=self._gc_pass,
            replica_id=self._replica_id,
            dp_id=self._dp_id,
            cluster_type=self._cluster_type,
            domain_id=self._domain_id,
            ssd_gc_state=self._ssd_gc_state,
        )
        return events

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_dict(self) -> dict:
        return {
            "time": self.time,
            "event_type": self.event_type.name,
            "replica_id": self._replica_id,
            "dp_id": self._dp_id,
            "cluster_type": self._cluster_type.name,
            "domain_id": self._domain_id,
            "stall_ms": self._gc_pass.stall_ms,
            "io_queue_depth_at_start": self._gc_pass.io_queue_depth_at_start,
            "write_counter_at_fire": self._gc_pass.write_counter_at_fire,
            "chained": self._gc_pass.chained,
            "gc_parameter_source": self._ssd_gc_state.parameter_source,
            "usage_at_fire": self._gc_pass.usage_at_fire,
        }
