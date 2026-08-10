#!/usr/bin/env python3
"""M4 unit tests: MoE layerwise gate and resume via PrefillSyncEvent."""
from __future__ import annotations

from types import SimpleNamespace

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
)
from frontier.events.prefill_sync_event import PrefillSyncEvent
from frontier.kv_cache.tiered_cache_manager import TieredCacheManager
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


def _make_scheduler():
    config = AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=8.0,
        bandwidth_efficiency=1.0,
        enable_layerwise_load=True,
    )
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
    scheduler._layerwise_interference_factor = 0.0
    scheduler._replica_id = 0
    scheduler._dp_id = 0
    scheduler._cluster_type = ClusterType.MONOLITHIC
    return scheduler


def test_moe_waiting_batch_resumes_with_prefill_sync_event() -> None:
    scheduler = _make_scheduler()
    batch = SimpleNamespace(id=7, requests=[SimpleNamespace(id=1)])
    plan = LayerwiseLoadPlan(
        request_id=1,
        cpu_hashes=["h1"],
        ssd_hashes=[],
        domain_id=0,
        num_layers=4,
        num_new_tokens=16,
        pipeline_depth=2,
        next_ssd_load_layer=4,
        ssd_loaded_upto=3,
    )
    scheduler._layerwise_load_plans[1] = plan
    scheduler.register_layerwise_waiting_batch(
        batch,
        layer_id=2,
        stage_id=0,
        num_layers=4,
        layer_execution_time=0.07,
        residual=0.0,
        batch_stage=None,
        is_last_stage=False,
        cluster_type=ClusterType.MONOLITHIC,
        kind="moe",
        stage_execution_time=0.07,
    )

    # Not ready yet.
    assert scheduler._resume_layerwise_waiting_batches(2, 5.0) == []

    plan.loaded_upto = 2
    events = scheduler._resume_layerwise_waiting_batches(2, 6.0)
    assert len(events) == 1
    event = events[0]
    assert isinstance(event, PrefillSyncEvent)
    # The resumed pre-MoE attention compute completes one stage execution
    # time after the load became ready (6.0 + 0.07).
    assert event.time == 6.0 + 0.07
    assert event._layer_id == 2
    assert event._sync_stage == "pre_moe"
    assert event._stage_execution_time == 0.07
    assert event._batch is batch


def test_moe_registry_keeps_dense_and_moe_entries_separate() -> None:
    scheduler = _make_scheduler()
    moe_batch = SimpleNamespace(id=1, requests=[SimpleNamespace(id=1)])
    dense_batch = SimpleNamespace(id=2, requests=[SimpleNamespace(id=2)])
    plan_moe = LayerwiseLoadPlan(
        request_id=1, cpu_hashes=["h1"], ssd_hashes=[], domain_id=0,
        num_layers=4, num_new_tokens=16, pipeline_depth=2,
        next_ssd_load_layer=4, ssd_loaded_upto=3,
    )
    plan_dense = LayerwiseLoadPlan(
        request_id=2, cpu_hashes=["h2"], ssd_hashes=[], domain_id=0,
        num_layers=4, num_new_tokens=16, pipeline_depth=2,
        next_ssd_load_layer=4, ssd_loaded_upto=3,
    )
    scheduler._layerwise_load_plans = {1: plan_moe, 2: plan_dense}
    scheduler.register_layerwise_waiting_batch(
        moe_batch, layer_id=1, stage_id=0, num_layers=4,
        layer_execution_time=0.07, residual=0.0, batch_stage=None,
        is_last_stage=False, cluster_type=ClusterType.MONOLITHIC,
        kind="moe", stage_execution_time=0.07,
    )
    scheduler.register_layerwise_waiting_batch(
        dense_batch, layer_id=1, stage_id=0, num_layers=4,
        layer_execution_time=0.1, residual=0.05, batch_stage=None,
        is_last_stage=True, cluster_type=ClusterType.MONOLITHIC,
    )
    plan_moe.loaded_upto = 1
    plan_dense.loaded_upto = 1

    events = scheduler._resume_layerwise_waiting_batches(1, 3.0)
    assert len(events) == 2
    kinds = sorted(type(e).__name__ for e in events)
    assert kinds == ["PrefillLayerEndEvent", "PrefillSyncEvent"]


def test_dense_waiting_batch_resume_adds_layer_execution_time() -> None:
    """Dense resume must fire at ready_time + C (completion), not ready_time."""
    scheduler = _make_scheduler()
    batch = SimpleNamespace(id=7, requests=[SimpleNamespace(id=1)])
    plan = LayerwiseLoadPlan(
        request_id=1,
        cpu_hashes=["h1"],
        ssd_hashes=[],
        domain_id=0,
        num_layers=4,
        num_new_tokens=16,
        pipeline_depth=2,
        next_ssd_load_layer=4,
        ssd_loaded_upto=3,
    )
    scheduler._layerwise_load_plans[1] = plan
    scheduler.register_layerwise_waiting_batch(
        batch,
        layer_id=2,
        stage_id=0,
        num_layers=4,
        layer_execution_time=0.07,
        residual=0.0,
        batch_stage=None,
        is_last_stage=False,
        cluster_type=ClusterType.MONOLITHIC,
    )
    plan.loaded_upto = 2
    events = scheduler._resume_layerwise_waiting_batches(2, 6.0)
    assert len(events) == 1
    event = events[0]
    assert type(event).__name__ == "PrefillLayerEndEvent"
    # Load became ready at 6.0; the resumed layer's compute starts then and
    # completes at 6.0 + layer_execution_time.
    assert event.time == 6.0 + 0.07
    assert event._layer_id == 2
