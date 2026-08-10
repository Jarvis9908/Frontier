#!/usr/bin/env python3
"""M2 unit tests: layerwise load events, plan state machine, wakeups."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
)
from frontier.events.kv_cache_load_start_event import KVCacheLoadStartEvent
from frontier.events.prefill_layer_end_event import PrefillLayerEndEvent
from frontier.events.replica_schedule_event import ReplicaScheduleEvent
from frontier.kv_cache.tiered_cache_manager import (
    KVCacheTier,
    TierBlockState,
    TieredCacheManager,
)
from frontier.kv_cache_transfer.analytical_tier_transfer_predictor import (
    AnalyticalTierTransferPredictor,
)
from frontier.kv_cache_transfer.bandwidth_ledger import TransferBandwidthLedger
from frontier.scheduler.replica_scheduler.layerwise_load_plan import (
    LayerwiseLoadPlan,
)
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.types import ClusterType


def _config(**overrides) -> AnalyticalMultiLevelCacheConfig:
    return AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=8.0,
        bandwidth_efficiency=1.0,
        enable_async_load=True,
        enable_layerwise_load=True,
        **overrides,
    )


def _make_scheduler(num_layers: int = 8, factor: float = 0.0):
    config = _config(load_compute_interference_factor=factor)
    tiered = TieredCacheManager(
        config=config,
        num_cpu_blocks=64,
        num_ssd_blocks=64,
        bytes_per_block=1024,
    )
    scheduler = object.__new__(VLLMv1EngineReplicaScheduler)
    scheduler._multi_level_cache_domains = {0: tiered}
    scheduler._tier_bandwidth_ledgers = {0: TransferBandwidthLedger()}
    scheduler._tier_transfer_predictor = AnalyticalTierTransferPredictor(config)
    scheduler._layerwise_load_plans = {}
    scheduler._layerwise_waiting_batches = {}
    scheduler._layerwise_interference_factor = float(factor)
    scheduler._layerwise_load_count = 0
    scheduler._layerwise_layers_loaded = 0
    scheduler._layerwise_max_overlap_ms = 0.0
    scheduler._replica_id = 0
    scheduler._dp_id = 0
    scheduler._cluster_type = ClusterType.MONOLITHIC
    scheduler._kv_cache_manager = SimpleNamespace(
        on_load_complete=lambda hashes, success=True: None
    )
    scheduler._find_request_by_id = lambda request_id: SimpleNamespace(
        id=request_id,
        on_multi_level_cache_load=lambda *a, **k: None,
        set_layerwise_load_metrics=lambda **k: None,
    )
    return scheduler


def _make_plan(
    request_id: int = 1,
    cpu_hashes=("h1",),
    ssd_hashes=(),
    num_layers: int = 8,
    num_new_tokens: int = 16,
) -> LayerwiseLoadPlan:
    return LayerwiseLoadPlan(
        request_id=request_id,
        cpu_hashes=list(cpu_hashes),
        ssd_hashes=list(ssd_hashes),
        domain_id=0,
        num_layers=num_layers,
        num_new_tokens=num_new_tokens,
        pipeline_depth=2,
        next_ssd_load_layer=0 if ssd_hashes else num_layers,
        ssd_loaded_upto=-1 if ssd_hashes else num_layers - 1,
    )


def _seed_cpu(manager: TieredCacheManager, hashes) -> None:
    storing = manager.begin_store(list(hashes), KVCacheTier.CPU)
    manager.complete_store(storing, KVCacheTier.CPU)


def test_plan_dataclass_basics() -> None:
    plan = _make_plan()
    assert plan.loaded_upto == -1
    assert plan.is_complete is False
    assert plan.has_pending_layers is True
    plan.loaded_upto = 7
    assert plan.is_complete is True
    assert plan.has_pending_layers is False


def test_take_events_issues_first_cpu_layer_only() -> None:
    scheduler = _make_scheduler()
    _seed_cpu(scheduler._multi_level_cache_domains[0], ("h1",))
    plan = _make_plan()
    scheduler._layerwise_load_plans[1] = plan

    events = scheduler.take_pending_layerwise_load_events(1.0, 0, 0, ClusterType.MONOLITHIC)
    assert len(events) == 1
    event = events[0]
    assert isinstance(event, KVCacheLoadStartEvent)
    assert event._segment == "cpu_to_gpu"
    assert event._tier == KVCacheTier.CPU
    assert event._layer_id == 0
    assert event._num_layers == 8
    assert plan.next_cpu_load_layer == 1

    # Serial chain: no second layer issued before the first completes.
    assert scheduler.take_pending_layerwise_load_events(1.0, 0, 0, ClusterType.MONOLITHIC) == []


def test_take_events_issues_ssd_layer_first() -> None:
    scheduler = _make_scheduler()
    manager = scheduler._multi_level_cache_domains[0]
    storing = manager.begin_store(["s1"], KVCacheTier.SSD)
    manager.complete_store(storing, KVCacheTier.SSD)
    plan = _make_plan(ssd_hashes=("s1",))
    scheduler._layerwise_load_plans[1] = plan

    events = scheduler.take_pending_layerwise_load_events(1.0, 0, 0, ClusterType.MONOLITHIC)
    assert len(events) == 1
    assert events[0]._segment == "ssd_to_cpu"
    assert events[0]._layer_id == 0
    assert events[0]._num_layers == 8
    assert plan.next_ssd_load_layer == 1
    assert plan.next_cpu_load_layer == 0
    # Serial chain: no second SSD layer before the first completes.
    assert (
        scheduler.take_pending_layerwise_load_events(
            1.0, 0, 0, ClusterType.MONOLITHIC
        )
        == []
    )


def test_cpu_layer_end_chains_next_layer_and_tracks_progress() -> None:
    scheduler = _make_scheduler()
    _seed_cpu(scheduler._multi_level_cache_domains[0], ("h1",))
    plan = _make_plan()
    scheduler._layerwise_load_plans[1] = plan
    plan.next_cpu_load_layer = 1
    scheduler.on_multi_level_cache_load_segment_start(
        ["h1"], KVCacheTier.CPU, "cpu_to_gpu", 0, layer_id=0, num_layers=8
    )

    events = scheduler._on_layerwise_load_segment_end(
        hashes=["h1"],
        tier=KVCacheTier.CPU,
        segment="cpu_to_gpu",
        end_time=10.0,
        start_time=9.0,
        duration_ms=1.0,
        request_ids=[1],
        domain_id=0,
        layer_id=0,
        num_layers=8,
        multi_level_cache=scheduler._multi_level_cache_domains[0],
        ledger=scheduler._tier_bandwidth_ledgers[0],
        bytes_per_block=1024,
    )
    assert plan.loaded_upto == 0
    assert plan.first_layer_ready_at == 10.0
    # Layer 0 also triggers a reschedule so the request can be admitted and
    # its layer-0 compute overlaps the remaining loads.
    assert len(events) == 2
    assert isinstance(events[0], ReplicaScheduleEvent)
    nxt = events[1]
    assert isinstance(nxt, KVCacheLoadStartEvent)
    assert nxt._layer_id == 1
    assert nxt._num_layers == 8
    assert plan.next_cpu_load_layer == 2

    # Tier state: still LOADING after one layer.
    record = scheduler._multi_level_cache_domains[0]._record("h1", KVCacheTier.CPU)
    assert record is not None and record.state == TierBlockState.LOADING


def test_final_cpu_layer_completes_plan_and_emits_reschedule() -> None:
    scheduler = _make_scheduler()
    manager = scheduler._multi_level_cache_domains[0]
    _seed_cpu(manager, ("h1",))
    plan = _make_plan(num_layers=2)
    scheduler._layerwise_load_plans[1] = plan
    plan.loaded_upto = 0
    plan.next_cpu_load_layer = 1
    scheduler.on_multi_level_cache_load_segment_start(
        ["h1"], KVCacheTier.CPU, "cpu_to_gpu", 0, layer_id=1, num_layers=2
    )
    completed = []
    scheduler._kv_cache_manager.on_load_complete = (
        lambda hashes, success=True: completed.append((hashes, success))
    )

    events = scheduler._on_layerwise_load_segment_end(
        hashes=["h1"],
        tier=KVCacheTier.CPU,
        segment="cpu_to_gpu",
        end_time=20.0,
        start_time=19.0,
        duration_ms=1.0,
        request_ids=[1],
        domain_id=0,
        layer_id=1,
        num_layers=2,
        multi_level_cache=manager,
        ledger=scheduler._tier_bandwidth_ledgers[0],
        bytes_per_block=1024,
    )
    assert completed == [(["h1"], True)]
    assert 1 not in scheduler._layerwise_load_plans
    assert isinstance(events[0], ReplicaScheduleEvent)
    record = manager._record("h1", KVCacheTier.CPU)
    assert record is not None and record.state == TierBlockState.READY


def test_waiting_batch_registry_and_resume() -> None:
    scheduler = _make_scheduler()
    batch = SimpleNamespace(id=42, requests=[SimpleNamespace(id=1)])
    plan = _make_plan(num_layers=4)
    scheduler._layerwise_load_plans[1] = plan
    scheduler.register_layerwise_waiting_batch(
        batch,
        layer_id=1,
        stage_id=0,
        num_layers=4,
        layer_execution_time=0.1,
        residual=0.05,
        batch_stage=SimpleNamespace(id=1),
        is_last_stage=True,
        cluster_type=ClusterType.MONOLITHIC,
    )
    assert 42 in scheduler._layerwise_waiting_batches

    # Not ready yet -> no resume.
    assert scheduler._resume_layerwise_waiting_batches(1, 5.0) == []

    plan.loaded_upto = 1
    events = scheduler._resume_layerwise_waiting_batches(1, 6.0)
    assert len(events) == 1
    assert isinstance(events[0], PrefillLayerEndEvent)
    # The layer becomes ready at 6.0; its compute completes one layer
    # execution time later (PrefillLayerEndEvent fires at completion).
    assert events[0].time == 6.0 + 0.1
    assert events[0]._layer_id == 1
    assert 42 not in scheduler._layerwise_waiting_batches


def test_is_layerwise_layer_ready() -> None:
    scheduler = _make_scheduler()
    plan = _make_plan(num_layers=4)
    scheduler._layerwise_load_plans[1] = plan
    plain_request = SimpleNamespace(id=2)
    batch = SimpleNamespace(requests=[SimpleNamespace(id=1), plain_request])
    assert scheduler.is_layerwise_layer_ready(batch, 0) is False
    plan.loaded_upto = 0
    assert scheduler.is_layerwise_layer_ready(batch, 0) is True
    assert scheduler.is_layerwise_layer_ready(batch, 1) is False


def test_interference_scale_applies_only_with_pending_loads() -> None:
    scheduler = _make_scheduler(factor=0.5)
    plan = _make_plan(num_layers=4)
    scheduler._layerwise_load_plans[1] = plan
    batch = SimpleNamespace(requests=[SimpleNamespace(id=1)])
    assert scheduler.scale_layerwise_compute_time(batch, 0.2) == pytest.approx(0.3)
    plan.loaded_upto = 3
    assert scheduler.scale_layerwise_compute_time(batch, 0.2) == pytest.approx(0.2)

    no_factor = _make_scheduler(factor=0.0)
    no_factor._layerwise_load_plans[1] = _make_plan()
    assert no_factor.scale_layerwise_compute_time(batch, 0.2) == pytest.approx(0.2)


def test_prefill_layer_event_pauses_when_next_layer_not_ready() -> None:
    class FakeReplicaScheduler:
        def __init__(self):
            self.registered = None
            self.ready = False

        def is_layerwise_layer_ready(self, batch, layer_id):
            return self.ready

        def register_layerwise_waiting_batch(self, batch, **kwargs):
            self.registered = kwargs

        def scale_layerwise_compute_time(self, batch, time):
            return time

    fake = FakeReplicaScheduler()
    cluster = SimpleNamespace(
        get_dp_replica_scheduler=lambda rid, dp: fake
    )
    global_scheduler = SimpleNamespace(get_cluster_scheduler=lambda ct: cluster)
    batch = SimpleNamespace(id=7, requests=[])

    event = PrefillLayerEndEvent(
        1.0, 0, 0, batch, 0, 0, 4, 0.1, ClusterType.MONOLITHIC
    )
    events = event.handle_event(global_scheduler, None)
    assert events == []
    assert fake.registered is not None
    assert fake.registered["layer_id"] == 1

    fake.ready = True
    events = event.handle_event(global_scheduler, None)
    assert len(events) == 1
    assert isinstance(events[0], PrefillLayerEndEvent)
    assert events[0]._layer_id == 1
    assert events[0].time == 1.0 + 0.1
