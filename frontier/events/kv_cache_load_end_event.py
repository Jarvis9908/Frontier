from typing import TYPE_CHECKING, List, Optional

from frontier.events.base_event import BaseEvent
from frontier.kv_cache.tiered_cache_manager import KVCacheTier
from frontier.types import ClusterType, EventType

if TYPE_CHECKING:
    from frontier.metrics import MetricsStore
    from frontier.scheduler import BaseGlobalScheduler


class KVCacheLoadEndEvent(BaseEvent):
    """Emitted when a lower-tier KV load segment completes."""

    def __init__(
        self,
        time: float,
        replica_id: int,
        dp_id: int,
        cluster_type: ClusterType,
        tier: KVCacheTier,
        segment: str,
        hashes: List[object],
        size_bytes: int,
        transfer_time_ms: float,
        request_ids: List[int],
        domain_id: int = 0,
        layer_id: Optional[int] = None,
        num_layers: int = 1,
        first_segment: bool = True,
        gc_wait_ms: float = 0.0,
        server_id: int = -1,
    ) -> None:
        super().__init__(time, EventType.KV_CACHE_LOAD_END)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._tier = tier
        self._segment = segment
        self._hashes = list(hashes)
        self._size_bytes = int(size_bytes)
        self._transfer_time_ms = float(transfer_time_ms)
        self._request_ids = list(request_ids)
        self._domain_id = int(domain_id)
        self._layer_id = layer_id
        self._num_layers = int(num_layers)
        self._first_segment = bool(first_segment)
        self._gc_wait_ms = float(gc_wait_ms)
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
        if not hasattr(replica_scheduler, "on_multi_level_cache_load_segment_end"):
            return []
        if self._gc_wait_ms > 0:
            # The Start event deferred metrics/trace recording for this
            # GC-affected transfer; record them here with the ACTUAL duration
            # so spans and layerwise invariants see the real completion time.
            metrics_store.on_multi_level_cache_load_start(
                time=self.time - self._transfer_time_ms * 1e-3,
                replica_id=self._replica_id,
                dp_id=self._dp_id,
                cluster_type=self._cluster_type,
                tier=self._tier.value,
                segment=self._segment,
                hashes=self._hashes,
                size_bytes=self._size_bytes,
                duration_ms=self._transfer_time_ms,
                request_ids=self._request_ids,
                first_segment=self._first_segment,
                domain_id=self._domain_id,
                layer_id=self._layer_id,
                num_layers=self._num_layers,
                gc_wait_ms=self._gc_wait_ms,
                server_id=self._server_id,
            )
        return replica_scheduler.on_multi_level_cache_load_segment_end(
            hashes=self._hashes,
            tier=self._tier,
            segment=self._segment,
            end_time=self.time,
            start_time=self.time - self._transfer_time_ms * 1e-3,
            duration_ms=self._transfer_time_ms,
            request_ids=self._request_ids,
            domain_id=self._domain_id,
            layer_id=self._layer_id,
            num_layers=self._num_layers,
            gc_wait_ms=self._gc_wait_ms,
            server_id=self._server_id,
        )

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
            "segment": self._segment,
            "hashes": self._hashes,
            "size_bytes": self._size_bytes,
            "transfer_time_ms": self._transfer_time_ms,
            "request_ids": self._request_ids,
            "domain_id": self._domain_id,
            "layer_id": self._layer_id,
            "num_layers": self._num_layers,
        }
        if self._gc_wait_ms > 0:
            result["gc_wait_ms"] = self._gc_wait_ms
            result["first_segment"] = self._first_segment
        result["server_id"] = self._server_id
        return result
