"""Phase 3 SSD GC start/end event pair (design B1 / B4 / B5 / B6 / B7).

A ``GCStartEvent`` / ``GCEndEvent`` pair marks a single in-flight SSD GC pass.
The pair is emitted atomically by :meth:`SSDTier.maybe_fire_gc` when the
cumulative write counter crosses ``capacity_bytes * gc_op_factor`` AND the SSD
is idle (B1 single-instance + B7 consecutive-fire). Both events are emitted at
fire time so they reach the DES heap deterministically (G1): ``GCStartEvent`` is
scheduled ``@now`` and ``GCEndEvent`` is scheduled ``@now + sampled_stall``,
where the stall is the synchronous lognormal draw (B4).

- :class:`GCStartEvent` is a marker only: it logs the GC window open. The SSD's
  ``_gc_busy`` flag is already ``True`` (set by ``maybe_fire_gc`` when it fired)
  so arriving KV-tier transports queue on :meth:`SSDTier.plan_io`.
- :class:`GCEndEvent` drives the release: it flips the SSD idle, releases the
  FIFO IO queue (every queued transport's End is built at
  ``max(emit_at, gc_end) + bw_latency`` and returned to the heap), and then
  re-enters ``maybe_fire_gc`` so a write counter still past the threshold fires
  a consecutive GC pair immediately (B7 threshold slide). The chained pair (if
  any) is appended to the released End events in the returned list.

Both events carry the owning :class:`SSDTier` (so ``handle_event`` can drive the
state machine) and the ``replica_id`` / ``dp_id`` / ``cluster_type`` they
originated from — purely for logging / routing parity with the other KV-tier
events. They are MONOLITHIC-only (J2 first version); the gate is in the caller
(:meth:`plan_store_for_batch` / ``KVTierLoadStartEvent``) — the events themselves
do not re-check the cluster type because they are never constructed from a
non-MONOLITHIC path.

Design J2: GC stall does NOT enter the ExecutionTimePredictor. It folds into the
KV-tier transport End event times through the IO queue, so the per-request
``_kv_tier_load_time`` / ``_kv_tier_store_time`` fields accrue it naturally.
Metrics are unchanged (they read those existing fields).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from frontier.events.base_event import BaseEvent
from frontier.logger import get_cluster_logger
from frontier.types import ClusterType, EventType

if TYPE_CHECKING:
    from frontier.kv_cache.multi_tier_storage.ssd_tier import SSDTier
    from frontier.metrics import MetricsStore
    from frontier.scheduler import BaseGlobalScheduler


class GCStartEvent(BaseEvent):
    """Marker that a GC pass opened at ``self.time``.

    The SSD was already marked busy by :meth:`SSDTier.maybe_fire_gc` at fire
    time (so transports arriving between fire and this event's handling queue
    on ``plan_io``). This handler only logs the window open. Returns no events.
    """

    def __init__(
        self,
        time: float,
        gc_end_time: float,
        *,
        ssd_tier: "SSDTier",
        replica_id: int = 0,
        dp_id: int = 0,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        io_queue_depth_at_start: int = 0,
        write_counter_at_fire: int = 0,
    ) -> None:
        super().__init__(time, EventType.GC_START)
        self._gc_end_time = float(gc_end_time)
        self._ssd_tier = ssd_tier
        self._replica_id = int(replica_id)
        self._dp_id = int(dp_id)
        self._cluster_type = cluster_type
        self._io_queue_depth_at_start = int(io_queue_depth_at_start)
        self._write_counter_at_fire = int(write_counter_at_fire)

    @property
    def gc_end_time(self) -> float:
        return self._gc_end_time

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> list:
        logger = get_cluster_logger(__name__, self._cluster_type.name)
        logger.info(
            "[GC-START] SSD GC pass opened at %.6fs (will free at %.6fs, "
            "stall=%.6fs); io_queue_depth=%d write_counter=%d",
            self.time,
            self._gc_end_time,
            self._gc_end_time - self.time,
            self._ssd_tier.io_queue_depth,
            self._ssd_tier.gc_write_counter,
        )
        return []

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_chrome_trace(self) -> dict:
        """Chrome trace 'B' (begin) event marking GC window open."""
        return {
            "name": "SSD_GC",
            "ph": "B",
            "ts": self.time * 1e6,
            "pid": 1,
            "tid": 0,
            "cat": "gc",
            "args": {
                "stall_ms": round((self._gc_end_time - self.time) * 1000, 3),
                "gc_free_at_ms": round(self._gc_end_time * 1000, 3),
                "io_queue_depth": self._ssd_tier.io_queue_depth,
                "write_counter": self._ssd_tier.gc_write_counter,
            },
        }


class GCEndEvent(BaseEvent):
    """Release a GC pass: flip idle, drain the IO queue FIFO, probe chained fire.

    Ordering (B7, deterministic): (1) release the FIFO IO queue — each queued
    transport's End is built at ``max(emit_at, gc_end) + bw_latency`` and
    appended to the returned list; (2) flip the SSD idle; (3) re-enter
    ``maybe_fire_gc`` — if the still-accumulated write counter crosses the
    threshold, append a second ``[GCStartEvent, GCEndEvent]`` pair (consecutive
    fire). The returned list is ``released_ends + optional_chained_gc_pair``.

    The released End events carry the transport payload (request / latency /
    replica / dp / cluster) that was captured by the ``build_end_event`` closure
    at queue time, so they re-enter the scheduler exactly as if their Start had
    fired the End directly at ``gc_end + bw_latency``.
    """

    def __init__(
        self,
        time: float,
        *,
        ssd_tier: "SSDTier",
        replica_id: int = 0,
        dp_id: int = 0,
        cluster_type: ClusterType = ClusterType.MONOLITHIC,
        stall_ms: float = 0.0,
        io_queue_depth_at_start: int = 0,
        write_counter_at_fire: int = 0,
        chained: bool = False,
    ) -> None:
        super().__init__(time, EventType.GC_END)
        self._ssd_tier = ssd_tier
        self._replica_id = int(replica_id)
        self._dp_id = int(dp_id)
        self._cluster_type = cluster_type
        self._stall_ms = float(stall_ms)
        self._io_queue_depth_at_start = int(io_queue_depth_at_start)
        self._write_counter_at_fire = int(write_counter_at_fire)
        self._chained = bool(chained)

    def handle_event(
        self,
        scheduler: "BaseGlobalScheduler",
        metrics_store: "MetricsStore",
    ) -> list:
        logger = get_cluster_logger(__name__, self._cluster_type.name)
        released_depth = self._ssd_tier.io_queue_depth
        # Drive the state machine: release FIFO + flip idle + probe chained fire.
        events = self._ssd_tier.on_gc_end(self.time)
        logger.info(
            "[GC-END] SSD GC pass closed at %.6fs; released %d queued IO(s); "
            "chained_fire=%d write_counter=%d",
            self.time,
            released_depth,
            1 if any(getattr(e, "_event_type", None) == EventType.GC_START for e in events) else 0,
            self._ssd_tier.gc_write_counter,
        )
        # Emit GC trace event with snapshot data captured at GC start time.
        metrics_store.emit_gc_trace(
            ts_start=self.time - self._stall_ms / 1000.0,  # GC start time
            duration_ms=self._stall_ms,
            stall_ms=self._stall_ms,
            gc_threshold_bytes=self._ssd_tier.gc_threshold_bytes,
            write_counter_at_fire=self._write_counter_at_fire,
            io_queue_depth_at_start=self._io_queue_depth_at_start,
            io_queue_depth_released=released_depth,
            chained=self._chained,
            degraded_bandwidth_ratio=0.0,  # full_block default
            replica_id=self._replica_id,
            dp_id=self._dp_id,
            cluster_type=self._cluster_type,
        )
        return events

    def get_target_cluster(self) -> ClusterType:
        return self._cluster_type

    def to_chrome_trace(self) -> dict:
        """Chrome trace 'E' (end) event marking GC window close."""
        return {
            "name": "SSD_GC",
            "ph": "E",
            "ts": self.time * 1e6,
            "pid": 1,
            "tid": 0,
            "cat": "gc",
            "args": {
                "write_counter": self._ssd_tier.gc_write_counter,
            },
        }
