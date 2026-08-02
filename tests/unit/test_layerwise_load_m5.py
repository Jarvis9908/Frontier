#!/usr/bin/env python3
"""M5 unit tests: request metrics, trace spans, layerwise counters."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.entities.request import Request
from frontier.events.prefill_layer_end_event import PrefillLayerEndEvent
from frontier.types import ClusterType


def test_request_layerwise_metrics_fields() -> None:
    request = Request(
        arrived_at=0.0,
        num_prefill_tokens=32,
        num_decode_tokens=2,
    )
    assert request.layerwise_load_total_time == 0.0
    request.set_layerwise_load_metrics(
        total_time=0.2,
        serial_time=0.05,
        pipeline_depth=2,
    )
    assert request.layerwise_load_total_time == 0.2
    assert request.layerwise_load_serial_time == 0.05
    assert request.layerwise_load_overlap_time == pytest.approx(0.15)
    assert request.layerwise_load_pipeline_depth == 2


def test_request_on_prefill_layer_complete() -> None:
    request = Request(
        arrived_at=0.0,
        num_prefill_tokens=32,
        num_decode_tokens=2,
    )
    request.on_prefill_layer_complete(0)
    assert request.completed_layer_count == 1
    request.on_prefill_layer_complete(3)
    assert request.completed_layer_count == 4


def test_prefill_layer_event_notifies_metrics_store() -> None:
    calls = []

    class FakeMetricsStore:
        def on_prefill_layer_end(self, *args, **kwargs):
            calls.append((args, kwargs))

    batch = SimpleNamespace(
        id=7,
        requests=[SimpleNamespace(id=1, on_prefill_layer_complete=lambda i: None)],
    )
    event = PrefillLayerEndEvent(
        1.0, 0, 0, batch, 0, 0, 2, 0.1, ClusterType.MONOLITHIC
    )
    events = event.handle_event(scheduler=None, metrics_store=FakeMetricsStore())
    assert len(calls) == 1
    assert calls[0][0][4] == 0  # layer_id
    assert len(events) == 1


def test_metrics_store_span_seq_is_monotonic() -> None:
    from frontier.metrics import MetricsStore

    store = object.__new__(MetricsStore)
    store._multi_level_cache_span_seq = 0
    assert store._next_multi_level_cache_span_seq() == 1
    assert store._next_multi_level_cache_span_seq() == 2
    assert store._next_multi_level_cache_span_seq() == 3
