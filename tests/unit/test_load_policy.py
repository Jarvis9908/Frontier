#!/usr/bin/env python3
"""Unit tests for the wait-vs-recompute load policy decision helpers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.scheduler.replica_scheduler.layerwise_load_plan import (
    LayerwiseLoadPlan,
)


class _FakeComputePredictor:
    def __init__(self, total_ms: float = 140.0):
        self._total_ms = total_ms

    def predict_stage_execution_time(
        self, batch, stage_id, cluster_type, num_layers=1
    ):
        return SimpleNamespace(total_time=self._total_ms)


class _FakeTransferPredictor:
    def get_rps_layer_load_time_ms(
        self, blocks, bytes_per_block, num_layers, pool_c, switch_c
    ):
        return 0.25

    def get_rps_to_cpu_layer_load_time_ms(
        self, blocks, bytes_per_block, num_layers, pool_c, switch_c
    ):
        return 0.25

    def get_ssd_to_cpu_layer_load_time_ms(
        self, blocks, bytes_per_block, num_layers, concurrency
    ):
        return 0.25

    def get_load_time_ms(self, blocks, bytes_, concurrency=1):
        return 0.1


def _make_scheduler(load_policy: str = "recompute_oracle"):
    scheduler = object.__new__(VLLMv1EngineReplicaScheduler)
    scheduler._load_policy = load_policy
    scheduler._load_policy_margin = 10.0
    scheduler._rps_io_mode = "rdma"
    scheduler._rps_attn_tp = 1
    scheduler._rps_ranks_per_node = 1
    scheduler._rps_pool = None
    scheduler._current_schedule_time = 200.0
    scheduler._cluster_type = None
    scheduler._tier_transfer_predictor = _FakeTransferPredictor()
    scheduler._replica_stage_schedulers = {
        "0": SimpleNamespace(
            _execution_time_predictor=_FakeComputePredictor(140.0)
        )
    }
    scheduler._memory_planner = SimpleNamespace(
        _replica=SimpleNamespace(num_layers=2)
    )
    scheduler._multi_level_cache_domains = {
        0: SimpleNamespace(bytes_per_block=1024)
    }
    scheduler.get_rps_gc_state = lambda server_id: None
    scheduler.get_ssd_gc_state = lambda domain: None
    return scheduler


class _StubRequest:
    def __init__(self) -> None:
        self.id = 1
        self.cache_domain_id = 0
        self._load_policy_decision = None
        self._load_policy_predicted_load_ms = 0.0
        self._load_policy_predicted_prefix_compute_ms = 0.0


def _request() -> _StubRequest:
    return _StubRequest()


def test_oracle_recomputes_when_extreme_stall_exceeds_prefix_compute() -> None:
    scheduler = _make_scheduler("recompute_oracle")
    scheduler.get_rps_gc_state = (
        lambda server_id: SimpleNamespace(
            is_busy=False,
            gc_free_at=-1e9,
            extreme_probability=1.0,
            extreme_stall_ms=1000.0,
        )
    )
    request = _request()
    decision = scheduler._decide_load_policy(
        request, [], [], ["h1", "h2"], 32, 32640, 200.0
    )
    assert decision == "recompute"
    assert request._load_policy_decision == "recompute"
    assert (
        request._load_policy_predicted_load_ms
        > request._load_policy_predicted_prefix_compute_ms
    )


def test_wait_when_load_is_small() -> None:
    scheduler = _make_scheduler("recompute_observable")
    request = _request()
    decision = scheduler._decide_load_policy(
        request, [], [], ["h1"], 32, 32640, 200.0
    )
    assert decision == "wait"
    assert request._load_policy_decision == "wait"
    assert (
        request._load_policy_predicted_load_ms
        < request._load_policy_predicted_prefix_compute_ms
    )


def test_observable_uses_current_gc_busy_window() -> None:
    scheduler = _make_scheduler("recompute_observable")
    scheduler.get_rps_gc_state = (
        lambda server_id: SimpleNamespace(
            is_busy=True,
            gc_free_at=205.0,
        )
    )
    request = _request()
    decision = scheduler._decide_load_policy(
        request, [], [], ["h1", "h2"], 32, 32640, 200.0
    )
    # 5 s GC window dominates the 140 ms prefix compute.
    assert decision == "recompute"
    assert request._load_policy_predicted_load_ms == pytest.approx(5000.5)


def _abort_plan() -> LayerwiseLoadPlan:
    return LayerwiseLoadPlan(
        request_id=1,
        cpu_hashes=[],
        ssd_hashes=[],
        domain_id=0,
        num_layers=2,
        num_new_tokens=16,
        prefix_cached_tokens=32,
        pipeline_depth=2,
        transport="rps_rdma",
        rps_io_mode="rdma",
        rps_hashes=["h1", "h2"],
        server_id=0,
        rps_loaded_upto=0,
    )


def test_layer_abort_triggers_on_observed_stall() -> None:
    scheduler = _make_scheduler("layer_abort")
    request = _request()
    plan = _abort_plan()
    assert (
        scheduler._maybe_abort_layerwise_plan(request, plan, 5000.0, 200.0)
        is True
    )
    assert plan.aborted is True
    assert request._load_policy_decision == "recompute"
    assert request._load_policy_predicted_load_ms > 5000.0


def test_layer_abort_waits_when_stall_is_small() -> None:
    scheduler = _make_scheduler("layer_abort")
    request = _request()
    plan = _abort_plan()
    assert (
        scheduler._maybe_abort_layerwise_plan(request, plan, 0.5, 200.0)
        is False
    )
    assert plan.aborted is False
    assert request._load_policy_decision is None
