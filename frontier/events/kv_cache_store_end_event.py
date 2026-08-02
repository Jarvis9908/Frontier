from typing import TYPE_CHECKING, List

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
    ) -> None:
        super().__init__(time, EventType.KV_CACHE_STORE_END)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._tier = tier
        self._hashes = list(hashes)
        self._domain_id = int(domain_id)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> List[BaseEvent]:
        cluster_scheduler = scheduler.get_cluster_scheduler(self._cluster_type)
        replica_scheduler = cluster_scheduler.get_dp_replica_scheduler(
            self._replica_id, self._dp_id
        )
        if hasattr(replica_scheduler, "on_multi_level_cache_store_complete"):
            return replica_scheduler.on_multi_level_cache_store_complete(
                self._hashes,
                self._tier,
                self._domain_id,
                time=self.time,
            )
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
            "tier": self._tier.value,
            "hashes": self._hashes,
            "domain_id": self._domain_id,
        }
