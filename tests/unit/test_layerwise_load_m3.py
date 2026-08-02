#!/usr/bin/env python3
"""M3 unit tests: layerwise SSD->CPU segment and cross-link pipelining."""
from __future__ import annotations

from types import SimpleNamespace

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
)
from frontier.events.kv_cache_load_start_event import KVCacheLoadStartEvent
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


def _make_scheduler(num_layers: int = 4):
    config = AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=8.0,
        ssd_capacity_gb=8.0,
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


def _make_ssd_plan(num_layers: int = 4) -> LayerwiseLoadPlan:
    return LayerwiseLoadPlan(
        request_id=1,
        cpu_hashes=[],
        ssd_hashes=["s1"],
        domain_id=0,
        num_layers=num_layers,
        num_new_tokens=16,
        pipeline_depth=2,
        next_ssd_load_layer=0,
        ssd_loaded_upto=-1,
    )


def _seed_ssd(manager: TieredCacheManager, hashes) -> None:
    storing = manager.begin_store(list(hashes), KVCacheTier.SSD)
    manager.complete_store(storing, KVCacheTier.SSD)


def test_ssd_end_chains_ssd_and_starts_cpu_layer() -> None:
    scheduler = _make_scheduler()
    manager = scheduler._multi_level_cache_domains[0]
    _seed_ssd(manager, ("s1",))
    plan = _make_ssd_plan()
    scheduler._layerwise_load_plans[1] = plan
    # Real flow: take issues ssd layer 0, then its start event fires.
    issued = scheduler.take_pending_layerwise_load_events(
        1.0, 0, 0, ClusterType.MONOLITHIC
    )
    assert len(issued) == 1
    assert issued[0]._segment == "ssd_to_cpu"
    assert issued[0]._layer_id == 0
    scheduler.on_multi_level_cache_load_segment_start(
        ["s1"], KVCacheTier.SSD, "ssd_to_cpu", 0, layer_id=0, num_layers=4
    )

    events = scheduler._on_layerwise_load_segment_end(
        hashes=["s1"],
        tier=KVCacheTier.SSD,
        segment="ssd_to_cpu",
        end_time=5.0,
        start_time=4.0,
        duration_ms=1.0,
        request_ids=[1],
        domain_id=0,
        layer_id=0,
        num_layers=4,
        multi_level_cache=manager,
        ledger=scheduler._tier_bandwidth_ledgers[0],
        bytes_per_block=1024,
    )
    assert plan.ssd_loaded_upto == 0
    assert plan.next_ssd_load_layer == 2
    assert plan.next_cpu_load_layer == 1
    assert len(events) == 2
    ssd_next = events[0]
    cpu_start = events[1]
    assert isinstance(ssd_next, KVCacheLoadStartEvent)
    assert ssd_next._segment == "ssd_to_cpu"
    assert ssd_next._layer_id == 1
    assert isinstance(cpu_start, KVCacheLoadStartEvent)
    assert cpu_start._segment == "cpu_to_gpu"
    assert cpu_start._layer_id == 0
    # Process the cpu start event (as the DES loop would) so the partial CPU
    # copy becomes pinned for the CPU->GPU read.
    scheduler.on_multi_level_cache_load_segment_start(
        ["s1"], KVCacheTier.CPU, "cpu_to_gpu", 0, layer_id=0, num_layers=4
    )

    # CPU partial copy exists and is LOADING with progress 1.
    cpu = manager._record("s1", KVCacheTier.CPU)
    assert cpu is not None
    assert cpu.state == TierBlockState.LOADING
    assert cpu.layer_progress == 1
    assert cpu.cpu_gpu_in_flight == 1


def test_cpu_layer_end_keeps_partial_loading_until_all_promoted() -> None:
    scheduler = _make_scheduler()
    manager = scheduler._multi_level_cache_domains[0]
    _seed_ssd(manager, ("s1",))
    plan = _make_ssd_plan()
    scheduler._layerwise_load_plans[1] = plan
    # ssd layers 0..2 complete (progress 3), cpu->gpu layer 1 completes.
    for layer in range(3):
        scheduler.on_multi_level_cache_load_segment_start(
            ["s1"], KVCacheTier.SSD, "ssd_to_cpu", 0,
            layer_id=layer, num_layers=4,
        )
        scheduler._on_layerwise_load_segment_end(
            hashes=["s1"], tier=KVCacheTier.SSD, segment="ssd_to_cpu",
            end_time=float(layer + 1), start_time=float(layer),
            duration_ms=1.0, request_ids=[1], domain_id=0,
            layer_id=layer, num_layers=4, multi_level_cache=manager,
            ledger=scheduler._tier_bandwidth_ledgers[0], bytes_per_block=1024,
        )
    # cpu->gpu layer 0 start/end while ssd layer 3 is still pending.
    scheduler.on_multi_level_cache_load_segment_start(
        ["s1"], KVCacheTier.CPU, "cpu_to_gpu", 0, layer_id=0, num_layers=4
    )
    scheduler._on_layerwise_load_segment_end(
        hashes=["s1"], tier=KVCacheTier.CPU, segment="cpu_to_gpu",
        end_time=4.0, start_time=3.0, duration_ms=1.0, request_ids=[1],
        domain_id=0, layer_id=0, num_layers=4, multi_level_cache=manager,
        ledger=scheduler._tier_bandwidth_ledgers[0], bytes_per_block=1024,
    )
    cpu = manager._record("s1", KVCacheTier.CPU)
    assert cpu is not None
    # progress 3 < 4 -> still LOADING even though the cpu->gpu read finished.
    assert cpu.state == TierBlockState.LOADING
    assert cpu.layer_progress == 3
    assert cpu.cpu_gpu_in_flight == 0

    # Final ssd layer promotes progress to 4 -> READY.
    scheduler.on_multi_level_cache_load_segment_start(
        ["s1"], KVCacheTier.SSD, "ssd_to_cpu", 0, layer_id=3, num_layers=4
    )
    scheduler._on_layerwise_load_segment_end(
        hashes=["s1"], tier=KVCacheTier.SSD, segment="ssd_to_cpu",
        end_time=5.0, start_time=4.0, duration_ms=1.0, request_ids=[1],
        domain_id=0, layer_id=3, num_layers=4, multi_level_cache=manager,
        ledger=scheduler._tier_bandwidth_ledgers[0], bytes_per_block=1024,
    )
    assert cpu.state == TierBlockState.READY
    assert cpu.layer_progress == 4


def test_full_ssd_pipeline_completes_plan() -> None:
    scheduler = _make_scheduler(num_layers=2)
    manager = scheduler._multi_level_cache_domains[0]
    _seed_ssd(manager, ("s1",))
    plan = _make_ssd_plan(num_layers=2)
    scheduler._layerwise_load_plans[1] = plan
    completed = []
    scheduler._kv_cache_manager.on_load_complete = (
        lambda hashes, success=True: completed.append((hashes, success))
    )

    # ssd layer 0 -> cpu layer 0
    scheduler.on_multi_level_cache_load_segment_start(
        ["s1"], KVCacheTier.SSD, "ssd_to_cpu", 0, layer_id=0, num_layers=2
    )
    scheduler._on_layerwise_load_segment_end(
        hashes=["s1"], tier=KVCacheTier.SSD, segment="ssd_to_cpu",
        end_time=1.0, start_time=0.0, duration_ms=1.0, request_ids=[1],
        domain_id=0, layer_id=0, num_layers=2, multi_level_cache=manager,
        ledger=scheduler._tier_bandwidth_ledgers[0], bytes_per_block=1024,
    )
    # ssd layer 1 (no cpu start yet: next_cpu_load_layer==1 != layer 1)
    scheduler.on_multi_level_cache_load_segment_start(
        ["s1"], KVCacheTier.SSD, "ssd_to_cpu", 0, layer_id=1, num_layers=2
    )
    scheduler._on_layerwise_load_segment_end(
        hashes=["s1"], tier=KVCacheTier.SSD, segment="ssd_to_cpu",
        end_time=2.0, start_time=1.0, duration_ms=1.0, request_ids=[1],
        domain_id=0, layer_id=1, num_layers=2, multi_level_cache=manager,
        ledger=scheduler._tier_bandwidth_ledgers[0], bytes_per_block=1024,
    )
    # cpu layer 0 end
    scheduler.on_multi_level_cache_load_segment_start(
        ["s1"], KVCacheTier.CPU, "cpu_to_gpu", 0, layer_id=0, num_layers=2
    )
    scheduler._on_layerwise_load_segment_end(
        hashes=["s1"], tier=KVCacheTier.CPU, segment="cpu_to_gpu",
        end_time=3.0, start_time=2.0, duration_ms=1.0, request_ids=[1],
        domain_id=0, layer_id=0, num_layers=2, multi_level_cache=manager,
        ledger=scheduler._tier_bandwidth_ledgers[0], bytes_per_block=1024,
    )
    # cpu layer 1 (needs ssd layer 1 done; start+end)
    scheduler.on_multi_level_cache_load_segment_start(
        ["s1"], KVCacheTier.CPU, "cpu_to_gpu", 0, layer_id=1, num_layers=2
    )
    events = scheduler._on_layerwise_load_segment_end(
        hashes=["s1"], tier=KVCacheTier.CPU, segment="cpu_to_gpu",
        end_time=4.0, start_time=3.0, duration_ms=1.0, request_ids=[1],
        domain_id=0, layer_id=1, num_layers=2, multi_level_cache=manager,
        ledger=scheduler._tier_bandwidth_ledgers[0], bytes_per_block=1024,
    )
    assert completed == [(["s1"], True)]
    assert 1 not in scheduler._layerwise_load_plans
    assert plan.ssd_loaded_upto == 1
    assert plan.loaded_upto == 1
