from typing import TYPE_CHECKING, List, Optional

from frontier.events.base_event import BaseEvent
from frontier.events.kv_cache_load_end_event import KVCacheLoadEndEvent
from frontier.kv_cache.tiered_cache_manager import KVCacheTier
from frontier.types import ClusterType, EventType

if TYPE_CHECKING:
    from frontier.metrics import MetricsStore
    from frontier.scheduler import BaseGlobalScheduler


class KVCacheLoadStartEvent(BaseEvent):
    """Emitted when a lower-tier KV load segment starts.

    ``segment`` is either "ssd_to_cpu" (segment 1) or "cpu_to_gpu"
    (final segment). CPU-only loads use a single "cpu_to_gpu" segment.
    """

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
        first_segment: bool = True,
        domain_id: int = 0,
        layer_id: Optional[int] = None,
        num_layers: int = 1,
        server_id: int = -1,
    ) -> None:
        super().__init__(time, EventType.KV_CACHE_LOAD_START)
        self._replica_id = replica_id
        self._dp_id = dp_id
        self._cluster_type = cluster_type
        self._tier = tier
        self._segment = segment
        self._hashes = list(hashes)
        self._size_bytes = int(size_bytes)
        self._transfer_time_ms = float(transfer_time_ms)
        self._request_ids = list(request_ids)
        self._first_segment = bool(first_segment)
        self._domain_id = int(domain_id)
        self._layer_id = layer_id
        self._num_layers = int(num_layers)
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

        # SSD GC service model: the SSD medium is shared by both staged
        # (ssd_to_cpu) and GDS (ssd_to_gpu) read segments.
        gc_state = None
        if self._segment in ("ssd_to_cpu", "ssd_to_gpu"):
            get_state = getattr(
                replica_scheduler, "get_ssd_gc_state", lambda domain: None
            )
            gc_state = get_state(self._domain_id)
        elif self._segment in ("rps_to_cpu", "rps_to_gpu"):
            get_state = getattr(
                replica_scheduler, "get_rps_gc_state", lambda server: None
            )
            gc_state = get_state(self._server_id)
        queued = False
        end_time = self.time + self._transfer_time_ms * 1e-3
        gc_wait_ms = 0.0
        fired_pass = None
        if gc_state is not None and gc_state.enable_gc:

            def build_end(release_time: float):
                actual_ms = max((release_time - self.time) * 1e3, 0.0)
                wait_ms = max(actual_ms - self._transfer_time_ms, 0.0)
                return KVCacheLoadEndEvent(
                    release_time,
                    self._replica_id,
                    self._dp_id,
                    self._cluster_type,
                    self._tier,
                    self._segment,
                    self._hashes,
                    self._size_bytes,
                    actual_ms,
                    self._request_ids,
                    self._domain_id,
                    self._layer_id,
                    self._num_layers,
                    self._first_segment,
                    wait_ms,
                    self._server_id,
                )

            queued, end_time, gc_wait_ms, fired_pass = gc_state.plan_io(
                direction="read",
                emit_at=self.time,
                duration_ms=self._transfer_time_ms,
                build_end=build_end,
            )

        gc_events: List[BaseEvent] = []
        if fired_pass is not None:
            from frontier.events.ssd_gc_events import build_gc_event_pair

            gc_events = build_gc_event_pair(
                fired_pass,
                gc_state,
                replica_id=self._replica_id,
                dp_id=self._dp_id,
                cluster_type=self._cluster_type,
                domain_id=self._domain_id,
            )

        if gc_wait_ms <= 0 and not queued:
            metrics_store.on_multi_level_cache_load_start(
                time=self.time,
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
                server_id=self._server_id,
            )

        if hasattr(replica_scheduler, "on_multi_level_cache_load_segment_start"):
            replica_scheduler.on_multi_level_cache_load_segment_start(
                self._hashes,
                self._tier,
                self._segment,
                self._domain_id,
                self._layer_id,
                self._num_layers,
                self._server_id,
            )

        if queued:
            if self._segment in ("rps_to_cpu", "rps_to_gpu"):
                release_slot = getattr(
                    replica_scheduler, "release_rps_io_slot", None
                )
                if release_slot is not None:
                    release_slot(self._server_id, "read")
            else:
                release_slot = getattr(
                    replica_scheduler, "release_ssd_io_slot", None
                )
                if release_slot is not None:
                    release_slot(self._domain_id, "read")
            return gc_events

        return gc_events + [
            KVCacheLoadEndEvent(
                end_time,
                self._replica_id,
                self._dp_id,
                self._cluster_type,
                self._tier,
                self._segment,
                self._hashes,
                self._size_bytes,
                (end_time - self.time) * 1e3,
                self._request_ids,
                self._domain_id,
                self._layer_id,
                self._num_layers,
                self._first_segment,
                gc_wait_ms,
                self._server_id,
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
            "segment": self._segment,
            "hashes": self._hashes,
            "size_bytes": self._size_bytes,
            "transfer_time_ms": self._transfer_time_ms,
            "request_ids": self._request_ids,
            "first_segment": self._first_segment,
            "domain_id": self._domain_id,
            "layer_id": self._layer_id,
            "num_layers": self._num_layers,
            "server_id": self._server_id,
        }
