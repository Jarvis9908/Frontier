from typing import TYPE_CHECKING, List, Optional

from frontier.events.base_event import BaseEvent
from frontier.kv_cache.tiered_cache_manager import KVCacheTier
from frontier.types import ClusterType, EventType

if TYPE_CHECKING:
    from frontier.metrics import MetricsStore
    from frontier.scheduler import BaseGlobalScheduler


class KVCacheStoreEndEvent(BaseEvent):
    """Emitted when a lower-tier store completes (WRITING -> READY)."""

    def __init__(
        self,
        time: float,
        replica_id: int,
        dp_id: int,
        cluster_type: ClusterType,
        tier: KVCacheTier,
        hashes: List[object],
        domain_id: int = 0,
        size_bytes: int = 0,
        start_time: float = 0.0,
        transfer_time_ms: float = 0.0,
        request_ids: Optional[List[int]] = None,
        gc_wait_ms: float = 0.0,
        transport: str = "staged",
        server_id: int = -1,
    ) -> None:
        super().__init__(time, EventType.KV_CACHE_STORE_END)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._tier = tier
        self._hashes = list(hashes)
        self._domain_id = int(domain_id)
        self._size_bytes = int(size_bytes)
        self._start_time = float(start_time)
        self._transfer_time_ms = float(transfer_time_ms)
        self._request_ids = list(request_ids or [])
        self._gc_wait_ms = float(gc_wait_ms)
        self._transport = str(transport)
        self._server_id = int(server_id)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        cluster_scheduler = scheduler.get_cluster_scheduler(self._cluster_type)
        replica_scheduler = cluster_scheduler.get_dp_replica_scheduler(
            self._replica_id, self._dp_id
        )
        events: List[BaseEvent] = []
        if self._gc_wait_ms > 0:
            # The Start event deferred metrics/trace recording for this
            # GC-affected store; record it here with the ACTUAL duration.
            metrics_store.on_multi_level_cache_store(
                time=self._start_time,
                replica_id=self._replica_id,
                dp_id=self._dp_id,
                cluster_type=self._cluster_type,
                hashes=self._hashes,
                size_bytes=self._size_bytes,
                duration_ms=self._transfer_time_ms,
                request_ids=self._request_ids,
                failure_count=0,
                tier=self._tier.value,
                domain_id=self._domain_id,
                gc_wait_ms=self._gc_wait_ms,
                transport=self._transport,
                server_id=self._server_id,
            )
            record_wait = getattr(
                replica_scheduler, "record_ssd_gc_wait", None
            )
            if record_wait is not None:
                record_wait(
                    self._request_ids, self._gc_wait_ms, "store"
                )
        if hasattr(replica_scheduler, "on_multi_level_cache_store_complete"):
            completed = replica_scheduler.on_multi_level_cache_store_complete(
                self._hashes,
                self._tier,
                self._domain_id,
                time=self.time,
                server_id=self._server_id,
            )
            events.extend(completed or [])
        if self._tier == KVCacheTier.SSD and self._size_bytes > 0:
            get_state = getattr(
                replica_scheduler, "get_ssd_gc_state", lambda domain: None
            )
            gc_state = get_state(self._domain_id)
            if gc_state is not None and gc_state.enable_gc:
                from frontier.events.ssd_gc_events import (
                    SSDGcEndEvent,
                    SSDGcStartEvent,
                )

                gc_pass = gc_state.on_ssd_write_completed(
                    self.time, self._size_bytes
                )
                if gc_pass is not None:
                    events.append(
                        SSDGcStartEvent(
                            gc_pass.start_time,
                            gc_pass,
                            ssd_gc_state=gc_state,
                            replica_id=self._replica_id,
                            dp_id=self._dp_id,
                            cluster_type=self._cluster_type,
                            domain_id=self._domain_id,
                        )
                    )
                    events.append(
                        SSDGcEndEvent(
                            gc_pass.end_time,
                            gc_pass,
                            ssd_gc_state=gc_state,
                            replica_id=self._replica_id,
                            dp_id=self._dp_id,
                            cluster_type=self._cluster_type,
                            domain_id=self._domain_id,
                        )
                    )
        if self._tier == KVCacheTier.RPS and self._size_bytes > 0:
            get_state = getattr(
                replica_scheduler, "get_rps_gc_state", lambda server: None
            )
            gc_state = get_state(self._server_id)
            if gc_state is not None and gc_state.enable_gc:
                from frontier.events.ssd_gc_events import (
                    SSDGcEndEvent,
                    SSDGcStartEvent,
                )

                gc_pass = gc_state.on_ssd_write_completed(
                    self.time, self._size_bytes
                )
                if gc_pass is not None:
                    events.append(
                        SSDGcStartEvent(
                            gc_pass.start_time,
                            gc_pass,
                            ssd_gc_state=gc_state,
                            replica_id=self._replica_id,
                            dp_id=self._dp_id,
                            cluster_type=self._cluster_type,
                            domain_id=self._server_id,
                        )
                    )
                    events.append(
                        SSDGcEndEvent(
                            gc_pass.end_time,
                            gc_pass,
                            ssd_gc_state=gc_state,
                            replica_id=self._replica_id,
                            dp_id=self._dp_id,
                            cluster_type=self._cluster_type,
                            domain_id=self._server_id,
                        )
                    )
        return events

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_dict(self) -> dict:
        result = {
            "time": self.time,
            "event_type": self.event_type.name,
            "replica_id": self._replica_id,
            "dp_id": self._dp_id,
            "cluster_type": self._cluster_type.name,
            "tier": self._tier.value,
            "hashes": self._hashes,
            "domain_id": self._domain_id,
        }
        if self._gc_wait_ms > 0:
            result["size_bytes"] = self._size_bytes
            result["start_time"] = self._start_time
            result["transfer_time_ms"] = self._transfer_time_ms
            result["gc_wait_ms"] = self._gc_wait_ms
            result["request_ids"] = self._request_ids
        result["transport"] = self._transport
        result["server_id"] = self._server_id
        return result
