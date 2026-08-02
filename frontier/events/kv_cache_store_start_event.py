from typing import TYPE_CHECKING, List

from frontier.events.base_event import BaseEvent
from frontier.events.kv_cache_store_end_event import KVCacheStoreEndEvent
from frontier.kv_cache.tiered_cache_manager import KVCacheTier
from frontier.types import ClusterType, EventType

if TYPE_CHECKING:
    from frontier.metrics import MetricsStore
    from frontier.scheduler import BaseGlobalScheduler


class KVCacheStoreStartEvent(BaseEvent):
    """Emitted when a write-through store into a lower tier starts."""

    def __init__(
        self,
        time: float,
        replica_id: int,
        dp_id: int,
        cluster_type: ClusterType,
        tier: KVCacheTier,
        hashes: List[object],
        size_bytes: int,
        transfer_time_ms: float,
        request_ids: List[int],
        domain_id: int = 0,
    ) -> None:
        super().__init__(time, EventType.KV_CACHE_STORE_START)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._tier = tier
        self._hashes = list(hashes)
        self._size_bytes = int(size_bytes)
        self._transfer_time_ms = float(transfer_time_ms)
        self._request_ids = list(request_ids)
        self._domain_id = int(domain_id)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        metrics_store.on_multi_level_cache_store(
            time=self.time,
            replica_id=self._replica_id,
            dp_id=self._dp_id,
            cluster_type=self._cluster_type,
            tier=self._tier.value,
            hashes=self._hashes,
            size_bytes=self._size_bytes,
            duration_ms=self._transfer_time_ms,
            request_ids=self._request_ids,
            domain_id=self._domain_id,
        )
        return [
            KVCacheStoreEndEvent(
                self.time + self._transfer_time_ms * 1e-3,
                self._replica_id,
                self._dp_id,
                self._cluster_type,
                self._tier,
                self._hashes,
                self._domain_id,
            )
        ]

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_dict(self) -> dict:
        return {
            "time": self.time,
            "event_type": self.event_type.name,
            "replica_id": self._replica_id,
            "dp_id": self._dp_id,
            "cluster_type": self._cluster_type.name,
            "tier": self._tier.value,
            "hashes": self._hashes,
            "size_bytes": self._size_bytes,
            "transfer_time_ms": self._transfer_time_ms,
            "request_ids": self._request_ids,
            "domain_id": self._domain_id,
        }
