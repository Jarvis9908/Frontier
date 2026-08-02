#!/usr/bin/env python3
from __future__ import annotations

import pytest

from frontier.config.multi_level_cache_config import AnalyticalMultiLevelCacheConfig
from frontier.kv_cache_transfer.analytical_tier_transfer_predictor import (
    AnalyticalTierTransferPredictor,
)
from frontier.kv_cache_transfer.bandwidth_ledger import TransferBandwidthLedger


def test_ledger_tracks_concurrency_and_peak() -> None:
    ledger = TransferBandwidthLedger()
    assert ledger.begin("cpu") == 1
    assert ledger.begin("cpu") == 2
    assert ledger.begin("ssd_read") == 1
    assert ledger.concurrency("cpu") == 2
    assert ledger.concurrency("ssd_read") == 1

    ledger.end("cpu")
    assert ledger.concurrency("cpu") == 1
    ledger.end("cpu")
    assert ledger.concurrency("cpu") == 0
    ledger.end("cpu")  # no-op below zero
    assert ledger.concurrency("cpu") == 0

    stats = ledger.make_stats()
    assert stats["cpu"] == 2
    assert stats["ssd_read"] == 1


def test_predictor_applies_efficiency_and_concurrency() -> None:
    config = AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=1.0,
        bandwidth_efficiency=1.0,
        enable_bandwidth_contention=True,
    )
    predictor = AnalyticalTierTransferPredictor(config)
    base = predictor.get_transfer_time_ms(1_000_000_000, 10.0, 0.0, concurrency=1)
    shared = predictor.get_transfer_time_ms(1_000_000_000, 10.0, 0.0, concurrency=2)
    assert shared == pytest.approx(base * 2)


def test_predictor_efficiency_factor_scales_time() -> None:
    config_full = AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=1.0, bandwidth_efficiency=1.0
    )
    config_half = AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=1.0, bandwidth_efficiency=0.5
    )
    full = AnalyticalTierTransferPredictor(config_full)
    half = AnalyticalTierTransferPredictor(config_half)
    assert half.get_transfer_time_ms(1_000_000_000, 10.0, 0.0) == pytest.approx(
        full.get_transfer_time_ms(1_000_000_000, 10.0, 0.0) * 2
    )


def test_predictor_contention_disabled_ignores_concurrency() -> None:
    config = AnalyticalMultiLevelCacheConfig(
        cpu_capacity_gb=1.0,
        bandwidth_efficiency=1.0,
        enable_bandwidth_contention=False,
    )
    predictor = AnalyticalTierTransferPredictor(config)
    assert predictor.get_transfer_time_ms(
        1_000_000_000, 10.0, 0.0, concurrency=8
    ) == pytest.approx(
        predictor.get_transfer_time_ms(1_000_000_000, 10.0, 0.0, concurrency=1)
    )
