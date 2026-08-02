#!/usr/bin/env python3
"""M1 unit tests: PrefillLayerEndEvent dense per-layer compute chain."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.events.batch_stage_end_event import BatchStageEndEvent
from frontier.events.prefill_layer_end_event import PrefillLayerEndEvent
from frontier.types import ClusterType, EventType


def _make_batch(batch_id: int = 7):
    return SimpleNamespace(
        id=batch_id,
        schedule_epoch=0,
        request_execution_signatures=None,
        thinking_round_start_times=None,
    )


def _make_batch_stage():
    return SimpleNamespace(id=1, execution_time=1.0)


def _make_event(
    time: float,
    layer_id: int,
    num_layers: int = 3,
    layer_time: float = 0.1,
    residual: float = 0.05,
):
    return PrefillLayerEndEvent(
        time,
        0,
        0,
        _make_batch(),
        0,
        layer_id,
        num_layers,
        layer_time,
        ClusterType.MONOLITHIC,
        _make_batch_stage(),
        True,
        residual,
    )


def test_event_type_registered() -> None:
    assert EventType.PREFILL_LAYER_END == 30
    event = _make_event(0.0, 0)
    assert event.event_type == EventType.PREFILL_LAYER_END
    assert event.to_dict()["event_type"] == "PREFILL_LAYER_END"


def test_chain_advances_one_layer_at_a_time() -> None:
    event = _make_event(time=1.0, layer_id=0)
    events = event.handle_event(scheduler=None, metrics_store=None)
    assert len(events) == 1
    nxt = events[0]
    assert isinstance(nxt, PrefillLayerEndEvent)
    assert nxt.time == 1.0 + 0.1
    assert nxt._layer_id == 1
    assert nxt._num_layers == 3


def test_final_layer_emits_batch_stage_end_with_residual() -> None:
    batch = _make_batch()
    batch_stage = _make_batch_stage()
    event = PrefillLayerEndEvent(
        2.0,
        3,
        1,
        batch,
        0,
        layer_id=2,
        num_layers=3,
        layer_execution_time=0.1,
        cluster_type=ClusterType.MONOLITHIC,
        batch_stage=batch_stage,
        is_last_stage=True,
        residual_execution_time=0.05,
    )
    events = event.handle_event(scheduler=None, metrics_store=None)
    assert len(events) == 1
    end = events[0]
    assert isinstance(end, BatchStageEndEvent)
    assert end.time == 2.0 + 0.05
    assert end._batch is batch
    assert end._batch_stage is batch_stage
    assert end._is_last_stage is True


def test_chain_total_matches_one_shot_prediction() -> None:
    start = 5.0
    num_layers = 4
    layer_time = 0.2
    residual = 0.13
    event = PrefillLayerEndEvent(
        start + layer_time,
        0,
        0,
        _make_batch(),
        0,
        0,
        num_layers,
        layer_time,
        ClusterType.MONOLITHIC,
        _make_batch_stage(),
        True,
        residual,
    )
    events = [event]
    for _ in range(num_layers):
        events = events[0].handle_event(scheduler=None, metrics_store=None)
    assert isinstance(events[0], BatchStageEndEvent)
    assert events[0].time == pytest.approx(
        start + num_layers * layer_time + residual, rel=1e-12
    )


def test_layerwise_chain_gate_requires_monolithic_dense_config() -> None:
    from frontier.events.replica_stage_schedule_event import (
        ReplicaStageScheduleEvent,
    )

    class _ReplicaScheduler:
        def __init__(self, config):
            self._multi_level_cache_config = config

    class _ClusterScheduler:
        def __init__(self, config):
            self._config = config

        def get_dp_replica_scheduler(self, replica_id, dp_id):
            return _ReplicaScheduler(self._config)

    enabled_config = SimpleNamespace(enable_layerwise_load=True)

    event = ReplicaStageScheduleEvent(0.0, 0, 0, ClusterType.MONOLITHIC, 0)
    event._batch = SimpleNamespace(num_prefill_tokens=32)
    assert event._is_layerwise_dense_chain_enabled(
        _ClusterScheduler(enabled_config), is_moe=False
    )
    assert not event._is_layerwise_dense_chain_enabled(
        _ClusterScheduler(enabled_config), is_moe=True
    )
    decode_batch_event = ReplicaStageScheduleEvent(
        0.0, 0, 0, ClusterType.MONOLITHIC, 0
    )
    decode_batch_event._batch = SimpleNamespace(num_prefill_tokens=0)
    assert not decode_batch_event._is_layerwise_dense_chain_enabled(
        _ClusterScheduler(enabled_config), is_moe=False
    )

    pdd_event = ReplicaStageScheduleEvent(0.0, 0, 0, ClusterType.PREFILL, 0)
    pdd_event._batch = SimpleNamespace(num_prefill_tokens=32)
    assert not pdd_event._is_layerwise_dense_chain_enabled(
        _ClusterScheduler(enabled_config), is_moe=False
    )

    disabled_event = ReplicaStageScheduleEvent(0.0, 0, 0, ClusterType.MONOLITHIC, 0)
    disabled_event._batch = SimpleNamespace(num_prefill_tokens=32)
    assert not disabled_event._is_layerwise_dense_chain_enabled(
        _ClusterScheduler(SimpleNamespace(enable_layerwise_load=False)),
        is_moe=False,
    )
    assert not disabled_event._is_layerwise_dense_chain_enabled(
        _ClusterScheduler(None), is_moe=False
    )
