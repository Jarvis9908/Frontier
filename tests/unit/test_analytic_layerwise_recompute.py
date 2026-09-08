from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.config.multi_level_cache_config import AnalyticalMultiLevelCacheConfig
from frontier.kv_cache_transfer.analytical_tier_transfer_predictor import (
    AnalyticalTierTransferPredictor,
)
from frontier.scheduler.replica_scheduler.layerwise_load_plan import (
    LayerwiseLoadPlan,
)
from frontier.events.replica_schedule_event import ReplicaScheduleEvent
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.types import ClusterType


def test_rps_analytic_formula_charges_fixed_latency_per_chunk() -> None:
    config = AnalyticalMultiLevelCacheConfig(
        rps_ssds_per_server=1,
        rps_per_ssd_read_bandwidth_gbps=8.0,
        rps_per_ssd_read_latency_ms=0.065,
        rps_network_latency_ms=0.05,
        rps_pooling_efficiency=1.0,
        l1_switch_bandwidth_gbps=8.0,
        l1_switch_efficiency=1.0,
        bandwidth_efficiency=0.5,
        rps_buffer_pool_mb=1.0,
        rps_chunk_size_mb=1.0,
        rps_analytic_fixed_latency_per_chunk=True,
    )
    predictor = AnalyticalTierTransferPredictor(config)

    size_bytes = 2 * 1024 * 1024 + 1
    observed = predictor.get_rps_layer_transfer_time_ms(
        size_bytes,
        pool_concurrency=1,
        switch_concurrency=1,
        per_chunk_fixed_latency=True,
    )
    chunk_count = 3
    pool_data_ms = size_bytes / ((8.0 * 0.5 * 1e9) / (8.0 * 1e3))
    switch_data_ms = size_bytes / ((8.0 * 0.5 * 1e9) / (8.0 * 1e3))
    expected = chunk_count * (0.065 + 0.05) + pool_data_ms + switch_data_ms
    assert observed == pytest.approx(expected)


def test_rps_analytic_tail_is_charged_per_chunk_when_fixed_latency_is_per_chunk() -> None:
    config = AnalyticalMultiLevelCacheConfig(
        rps_ssds_per_server=1,
        rps_per_ssd_read_bandwidth_gbps=8.0,
        rps_per_ssd_read_latency_ms=0.065,
        rps_network_latency_ms=0.05,
        rps_pooling_efficiency=1.0,
        l1_switch_bandwidth_gbps=8.0,
        l1_switch_efficiency=1.0,
        bandwidth_efficiency=0.5,
        rps_buffer_pool_mb=1.0,
        rps_chunk_size_mb=1.0,
    )
    predictor = AnalyticalTierTransferPredictor(config)

    size_bytes = 2 * 1024 * 1024 + 1
    base = predictor.get_rps_layer_transfer_time_ms(
        size_bytes,
        pool_concurrency=1,
        switch_concurrency=1,
        per_chunk_fixed_latency=True,
    )
    tail_ms = 10.0
    observed = predictor.get_rps_layer_transfer_time_ms(
        size_bytes,
        pool_concurrency=1,
        switch_concurrency=1,
        extra_latency_ms=tail_ms,
        per_chunk_fixed_latency=True,
    )

    assert observed - base == pytest.approx(3 * tail_ms)


def test_prediction_miss_forces_load_without_comparing_costs() -> None:
    decision, reason = (
        VLLMv1EngineReplicaScheduler._analytic_layerwise_decision(
            actual_gc=True,
            predicted_gc=False,
            predicted_i_ms=10_000.0,
            c_prev_ms=0.0,
            recompute_ms=0.0,
        )
    )

    assert decision == "load"
    assert reason == "prediction_miss_forced_load"


def test_layerwise_plan_ready_upto_unifies_load_and_recompute() -> None:
    plan = LayerwiseLoadPlan(
        request_id=7,
        cpu_hashes=[],
        ssd_hashes=[],
        rps_hashes=["prefix"],
        domain_id=0,
        num_layers=3,
        num_new_tokens=128,
        transport="rps_rdma",
    )
    plan.rps_loaded_upto = 0
    plan.recompute_ms[1] = 0.42
    assert plan.ready_upto() == 1
    assert not plan.is_complete

    plan.rps_loaded_upto = 2
    assert plan.ready_upto() == 2
    assert plan.is_complete


def test_layerwise_plan_does_not_skip_a_missing_layer() -> None:
    plan = LayerwiseLoadPlan(
        request_id=8,
        cpu_hashes=[],
        ssd_hashes=[],
        rps_hashes=["prefix"],
        domain_id=0,
        num_layers=4,
        num_new_tokens=128,
        transport="rps_rdma",
    )
    plan.rps_loaded_upto = 0
    plan.recompute_ms[2] = 0.42
    assert plan.ready_upto() == 0


def test_layerwise_recompute_advances_rps_source_cursor() -> None:
    plan = LayerwiseLoadPlan(
        request_id=9,
        cpu_hashes=[],
        ssd_hashes=[],
        rps_hashes=["prefix"],
        domain_id=0,
        num_layers=4,
        num_new_tokens=128,
        transport="rps_rdma",
    )
    plan.rps_loaded_upto = 0

    plan.mark_recompute_ready(1, 0.42)

    assert plan.ready_upto() == 1
    assert plan.next_rps_load_layer == 2

    # A following LOAD is now allowed to continue the source sequence.
    plan.rps_loaded_upto = 2
    assert plan.ready_upto() == 2


def test_stale_replica_schedule_keeps_layerwise_retry_events() -> None:
    class WaitingRequest:
        id = 42

        def get_cluster_arrival_time(self, cluster_type):
            return 2.0

    class ReplicaScheduler:
        num_pending_requests = 1

        def __init__(self):
            self.calls = 0
            self.on_schedule_called = False

        def peek_waiting_requests(self):
            return [WaitingRequest()]

        def take_pending_layerwise_load_events(
            self, time, replica_id, dp_id, cluster_type
        ):
            self.calls += 1
            return ["layerwise-retry"]

        def on_schedule(self, time):
            self.on_schedule_called = True
            return []

    replica_scheduler = ReplicaScheduler()

    class ClusterScheduler:
        def get_dp_replica_scheduler(self, replica_id, dp_id):
            return replica_scheduler

    class GlobalScheduler:
        def get_cluster_scheduler(self, cluster_type):
            return ClusterScheduler()

    events = ReplicaScheduleEvent(
        1.0, 0, ClusterType.MONOLITHIC, 0
    ).handle_event(GlobalScheduler(), None)

    assert events == ["layerwise-retry"]
    assert replica_scheduler.calls == 1
    assert not replica_scheduler.on_schedule_called


def test_pending_layerwise_owner_is_detected_for_queue_progress() -> None:
    scheduler = VLLMv1EngineReplicaScheduler.__new__(
        VLLMv1EngineReplicaScheduler
    )
    scheduler._kv_cache_manager = SimpleNamespace(
        _pending_load_hashes={"shared-prefix"}
    )
    scheduler._layerwise_load_plans = {
        6: LayerwiseLoadPlan(
            request_id=6,
            cpu_hashes=[],
            ssd_hashes=[],
            rps_hashes=["shared-prefix"],
            domain_id=0,
            num_layers=4,
            num_new_tokens=128,
            transport="rps_rdma",
        )
    }
    scheduler._pending_multi_level_load_plans = {}
    scheduler._running_requests = []
    scheduler._request_queue = [SimpleNamespace(id=6)]
    scheduler._waiting_requests = []
    scheduler._pending_multi_level_load_requests = set()

    request = SimpleNamespace(id=7, block_hash_ids=["shared-prefix"])

    assert scheduler._live_layerwise_pending_load_owners(request) == [6]
