from __future__ import annotations

import pytest

from frontier.config.multi_level_cache_config import AnalyticalMultiLevelCacheConfig
from frontier.kv_cache_transfer.analytical_tier_transfer_predictor import (
    AnalyticalTierTransferPredictor,
)
from frontier.scheduler.replica_scheduler.layerwise_load_plan import (
    LayerwiseLoadPlan,
)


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
