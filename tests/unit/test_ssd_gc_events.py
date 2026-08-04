#!/usr/bin/env python3
"""M1 unit tests: SSD GC events and KV-tier transport integration."""
from __future__ import annotations

import math

import pytest

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
)
from frontier.events.kv_cache_load_start_event import KVCacheLoadStartEvent
from frontier.events.kv_cache_load_end_event import KVCacheLoadEndEvent
from frontier.events.kv_cache_store_end_event import KVCacheStoreEndEvent
from frontier.events.kv_cache_store_start_event import KVCacheStoreStartEvent
from frontier.events.ssd_gc_events import (
    SSDGcEndEvent,
    build_gc_event_pair,
)
from frontier.kv_cache.tiered_cache_manager import KVCacheTier
from frontier.kv_cache_transfer.ssd_gc_state import SsdGcState
from frontier.types import ClusterType, EventType


def _gc_config(**overrides) -> AnalyticalMultiLevelCacheConfig:
    params = {
        "enable_ssd_gc": True,
        "cpu_capacity_gb": 8.0,
        "ssd_capacity_gb": 8.0,
        "enable_async_load": True,
        "gc_service_policy": "full_block",
        "gc_trigger_write_gb": 1e-6,
        "gc_stall_mode": "lognormal",
        "gc_lognormal_mu": math.log(5000.0),
        "gc_lognormal_sigma": 1e-6,
        "gc_random_seed": 1,
    }
    params.update(overrides)
    return AnalyticalMultiLevelCacheConfig(**params)


class _FakeMetrics:
    def __init__(self):
        self.load_start_calls = []
        self.store_calls = []
        self.gc_calls = []

    def on_multi_level_cache_load_start(self, **kwargs):
        self.load_start_calls.append(kwargs)

    def on_multi_level_cache_store(self, **kwargs):
        self.store_calls.append(kwargs)

    def on_ssd_gc(self, **kwargs):
        self.gc_calls.append(kwargs)


class _FakeReplicaScheduler:
    def __init__(self, gc_state=None):
        self.gc_state = gc_state
        self.store_complete_calls = []
        self.released_slots = []
        self.segment_starts = []
        self.segment_ends = []

    def get_ssd_gc_state(self, domain_id):
        return self.gc_state

    def release_ssd_io_slot(self, domain_id, direction):
        self.released_slots.append((domain_id, direction))

    def on_multi_level_cache_store_complete(
        self, hashes, tier, domain_id, time=None, server_id=-1
    ):
        self.store_complete_calls.append(
            (hashes, tier, domain_id, time, server_id)
        )
        return []

    def on_multi_level_cache_load_segment_start(
        self,
        hashes,
        tier,
        segment,
        domain_id=0,
        layer_id=None,
        num_layers=1,
        server_id=-1,
    ):
        self.segment_starts.append(
            (hashes, tier, segment, domain_id, layer_id, num_layers, server_id)
        )

    def on_multi_level_cache_load_segment_end(self, **kwargs):
        self.segment_ends.append(kwargs)
        return []


class _FakeClusterScheduler:
    def __init__(self, replica_scheduler):
        self._replica_scheduler = replica_scheduler

    def get_dp_replica_scheduler(self, replica_id, dp_id):
        return self._replica_scheduler


class _FakeGlobalScheduler:
    def __init__(self, replica_scheduler):
        self._cluster = _FakeClusterScheduler(replica_scheduler)

    def get_cluster_scheduler(self, cluster_type):
        return self._cluster


def test_event_types_registered() -> None:
    assert EventType.GC_START == 31
    assert EventType.GC_END == 32


def test_load_start_queued_release_flow() -> None:
    state = SsdGcState(_gc_config(), capacity_bytes=1024**3, domain_id=0)
    fired = state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    assert fired is not None
    gc_start_time = fired.start_time
    stall_ms = state.gc_stalls_ms[0]
    from frontier.kv_cache_transfer.ssd_gc_state import GcPass

    gc_pass = GcPass(
        start_time=gc_start_time,
        end_time=gc_start_time + stall_ms * 1e-3,
        stall_ms=stall_ms,
        io_queue_depth_at_start=0,
        write_counter_at_fire=state.gc_write_counter,
        chained=False,
    )
    replica = _FakeReplicaScheduler(state)
    scheduler = _FakeGlobalScheduler(replica)
    metrics = _FakeMetrics()

    event = KVCacheLoadStartEvent(
        1.0,
        0,
        0,
        ClusterType.MONOLITHIC,
        KVCacheTier.SSD,
        "ssd_to_cpu",
        ["h1"],
        1024,
        5.0,
        [3],
        True,
        0,
        None,
        1,
    )
    assert event.handle_event(scheduler, metrics) == []
    assert metrics.load_start_calls == []

    gc_events = build_gc_event_pair(
        gc_pass,
        state,
        replica_id=0,
        dp_id=0,
        cluster_type=ClusterType.MONOLITHIC,
        domain_id=0,
    )
    released = gc_events[1].handle_event(scheduler, metrics)
    assert len(released) == 1
    end_event = released[0]
    assert isinstance(end_event, KVCacheLoadEndEvent)
    assert end_event.time == pytest.approx(
        max(1.0, gc_pass.end_time) + 0.005
    )
    assert end_event._gc_wait_ms == pytest.approx(
        (max(1.0, gc_pass.end_time) - 1.0) * 1000.0
    )
    assert len(metrics.gc_calls) == 1


def test_degraded_load_records_metrics_at_end_with_actual_duration() -> None:
    state = SsdGcState(
        _gc_config(gc_service_policy="degraded_bandwidth"),
        capacity_bytes=1024**3,
        domain_id=0,
    )
    gc_pass = state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    assert gc_pass is not None
    replica = _FakeReplicaScheduler(state)
    scheduler = _FakeGlobalScheduler(replica)
    metrics = _FakeMetrics()

    event = KVCacheLoadStartEvent(
        1.0,
        0,
        0,
        ClusterType.MONOLITHIC,
        KVCacheTier.SSD,
        "ssd_to_cpu",
        ["h1"],
        1024,
        10.0,
        [3],
        True,
        0,
        None,
        1,
    )
    produced = event.handle_event(scheduler, metrics)
    assert len(produced) == 1
    end_event = produced[0]
    # r = 0.5 -> duration doubles from 10ms to 20ms.
    assert end_event.time == pytest.approx(1.0 + 0.020)
    assert end_event._gc_wait_ms == pytest.approx(10.0)
    assert metrics.load_start_calls == []  # deferred
    # The End event records the span with the ACTUAL duration.
    end_event.handle_event(scheduler, metrics)
    assert len(metrics.load_start_calls) == 1
    recorded = metrics.load_start_calls[0]
    assert recorded["duration_ms"] == pytest.approx(20.0)
    assert recorded["gc_wait_ms"] == pytest.approx(10.0)


def test_store_start_queued_during_gc_and_store_end_fires_gc() -> None:
    state = SsdGcState(
        _gc_config(),
        capacity_bytes=1024**3,
        domain_id=0,
    )
    gc_pass = state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    assert gc_pass is not None
    replica = _FakeReplicaScheduler(state)
    scheduler = _FakeGlobalScheduler(replica)
    metrics = _FakeMetrics()

    store_start = KVCacheStoreStartEvent(
        1.0,
        0,
        0,
        ClusterType.MONOLITHIC,
        KVCacheTier.SSD,
        ["h1"],
        1024,
        5.0,
        [3],
        0,
    )
    assert store_start.handle_event(scheduler, metrics) == []
    assert replica.released_slots == [(0, "write")]
    assert metrics.store_calls == []

    from frontier.kv_cache_transfer.ssd_gc_state import GcPass

    stall_ms = state.gc_stalls_ms[0]
    gc_pass = GcPass(
        start_time=0.0,
        end_time=stall_ms * 1e-3,
        stall_ms=stall_ms,
        io_queue_depth_at_start=0,
        write_counter_at_fire=state.gc_write_counter,
        chained=False,
    )
    released = build_gc_event_pair(
        gc_pass,
        state,
        replica_id=0,
        dp_id=0,
        cluster_type=ClusterType.MONOLITHIC,
        domain_id=0,
    )[1].handle_event(scheduler, metrics)
    assert len(released) == 1
    assert isinstance(released[0], KVCacheStoreEndEvent)
    assert released[0].time == pytest.approx(max(1.0, gc_pass.end_time) + 0.005)

    # A subsequent store completion accrues writes and can fire a chained GC.
    from frontier.events.ssd_gc_events import SSDGcStartEvent

    store_end = KVCacheStoreEndEvent(
        2.0,
        0,
        0,
        ClusterType.MONOLITHIC,
        KVCacheTier.SSD,
        ["h2"],
        0,
        state.gc_threshold_bytes,
        2.0,
        5.0,
        [4],
        0.0,
    )
    produced = store_end.handle_event(scheduler, metrics)
    assert any(isinstance(e, SSDGcStartEvent) for e in produced)
