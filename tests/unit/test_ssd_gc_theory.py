#!/usr/bin/env python3
"""M4 unit tests: SSD GC theory parameter derivation and occupancy trigger."""
from __future__ import annotations

import math

import pytest

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
)
from frontier.kv_cache_transfer.ssd_gc_state import SsdGcState
from frontier.kv_cache_transfer.ssd_gc_theory import (
    derive_theory_parameters,
)

_MIB = 1024**2
_GIB = 1024**3


def _gc_config(**overrides) -> AnalyticalMultiLevelCacheConfig:
    params = {
        "enable_ssd_gc": True,
        "cpu_capacity_gb": 0.0,
        "ssd_capacity_gb": 8.0,
        "enable_async_load": True,
        "enable_bandwidth_contention": True,
        "gc_parameter_source": "theory",
        "gc_trigger_mode": "write_volume",
        "gc_stall_mode": "structured_jitter",
        "gc_lognormal_sigma": 1e-6,
        "gc_random_seed": 1,
    }
    params.update(overrides)
    return AnalyticalMultiLevelCacheConfig(**params)


def _state(
    *,
    capacity_bytes: int = 8 * _GIB,
    domain_id: int = 0,
    usage_fn=None,
    **config_overrides,
) -> SsdGcState:
    return SsdGcState(
        _gc_config(**config_overrides),
        capacity_bytes=capacity_bytes,
        domain_id=domain_id,
        usage_fn=usage_fn,
    )


# ----------------------------------------------------------------------
# Theory derivation math
# ----------------------------------------------------------------------


def test_theory_derivation_base_write_volume() -> None:
    cfg = _gc_config()
    capacity = 8 * _GIB
    params = derive_theory_parameters(cfg, capacity)

    assert params.fill_ratio == pytest.approx(0.8)
    assert params.write_amplification == pytest.approx(5.0)
    # B_eff = 7 Gbps * 0.8 = 5.6 Gbps; copy_bw = 5.6 * 0.35.
    assert params.effective_bandwidth_gbps == pytest.approx(5.6)
    assert params.copy_bandwidth_gbps == pytest.approx(1.96)
    # B_gc = 64 MiB; T = B_gc / (WA - 1) = 16 MiB.
    assert params.pass_budget_bytes == 64 * _MIB
    assert params.trigger_threshold_bytes == 16 * _MIB
    # stall_base = 64 MiB / 245 MB/s.
    expected_stall_ms = 64 * _MIB / (1.96e9 / 8.0) * 1e3
    assert params.stall_base_ms == pytest.approx(expected_stall_ms)
    assert params.degraded_ratio == pytest.approx(0.65)
    assert params.lognormal_mu == pytest.approx(math.log(expected_stall_ms))
    assert params.threshold_overridden is False


def test_theory_conservation_write_volume() -> None:
    for fill in (0.7, 0.8, 0.9):
        cfg = _gc_config(gc_theory_fill_ratio=fill)
        params = derive_theory_parameters(cfg, 8 * _GIB)
        wa = 1.0 / (1.0 - fill)
        assert params.write_amplification == pytest.approx(wa)
        # (WA - 1) * T == B_gc (within float rounding of 1/(1-u)).
        assert (wa - 1.0) * params.trigger_threshold_bytes == pytest.approx(
            params.pass_budget_bytes, rel=1e-7
        )


def test_theory_derivation_occupancy() -> None:
    cfg = _gc_config(
        gc_trigger_mode="occupancy",
        gc_occupancy_high_watermark=0.8,
        gc_occupancy_low_watermark=0.5,
    )
    capacity = 8 * _GIB
    params = derive_theory_parameters(cfg, capacity)

    budget = int((0.8 - 0.5) * capacity)
    assert params.pass_budget_bytes == budget
    assert params.trigger_threshold_bytes == budget
    assert params.stall_base_ms == pytest.approx(
        budget / (1.96e9 / 8.0) * 1e3
    )


def test_theory_sensitivity_monotonicity() -> None:
    capacity = 8 * _GIB

    # Higher fill -> higher WA -> smaller write threshold (more frequent GC).
    low_fill = derive_theory_parameters(
        _gc_config(gc_theory_fill_ratio=0.7), capacity
    )
    high_fill = derive_theory_parameters(
        _gc_config(gc_theory_fill_ratio=0.9), capacity
    )
    assert high_fill.write_amplification > low_fill.write_amplification
    assert high_fill.trigger_threshold_bytes < low_fill.trigger_threshold_bytes

    # Higher GC bandwidth fraction -> larger copy bandwidth -> smaller stall.
    low_c = derive_theory_parameters(
        _gc_config(gc_theory_gc_bandwidth_fraction=0.2), capacity
    )
    high_c = derive_theory_parameters(
        _gc_config(gc_theory_gc_bandwidth_fraction=0.5), capacity
    )
    assert high_c.copy_bandwidth_gbps > low_c.copy_bandwidth_gbps
    assert high_c.stall_base_ms < low_c.stall_base_ms
    assert high_c.degraded_ratio < low_c.degraded_ratio

    # Larger pass budget -> larger threshold and stall.
    small_b = derive_theory_parameters(
        _gc_config(gc_theory_pass_budget_mib=16.0), capacity
    )
    large_b = derive_theory_parameters(
        _gc_config(gc_theory_pass_budget_mib=256.0), capacity
    )
    assert large_b.trigger_threshold_bytes > small_b.trigger_threshold_bytes
    assert large_b.stall_base_ms > small_b.stall_base_ms


def test_theory_threshold_override() -> None:
    cfg = _gc_config(gc_trigger_write_gb=1e-6)
    params = derive_theory_parameters(cfg, 8 * _GIB)
    assert params.trigger_threshold_bytes == int(1e-6 * _GIB)
    assert params.threshold_overridden is True


# ----------------------------------------------------------------------
# Config validation
# ----------------------------------------------------------------------


def test_config_validates_theory_source() -> None:
    with pytest.raises(ValueError, match="gc_parameter_source"):
        _gc_config(gc_parameter_source="bogus")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gc_theory_fill_ratio": 0.0},
        {"gc_theory_fill_ratio": 1.0},
        {"gc_theory_gc_bandwidth_fraction": 0.0},
        {"gc_theory_gc_bandwidth_fraction": 1.5},
        {"gc_theory_pass_budget_mib": 0.0},
    ],
)
def test_config_validates_theory_fields(kwargs) -> None:
    with pytest.raises(ValueError):
        _gc_config(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gc_occupancy_low_watermark": 0.0},
        {"gc_occupancy_high_watermark": 1.0},
        {"gc_occupancy_high_watermark": 0.4},
        {"gc_occupancy_low_watermark": 0.9},
    ],
)
def test_config_validates_occupancy_watermarks(kwargs) -> None:
    with pytest.raises(ValueError, match="gc_occupancy"):
        _gc_config(**kwargs)


def test_config_accepts_occupancy_trigger() -> None:
    cfg = _gc_config(gc_trigger_mode="occupancy")
    assert cfg.gc_trigger_mode == "occupancy"


# ----------------------------------------------------------------------
# SsdGcState: theory write_volume path
# ----------------------------------------------------------------------


def test_state_theory_write_volume_threshold_and_stall() -> None:
    capacity = 8 * _GIB
    state = _state(capacity_bytes=capacity)
    params = state.theory_params
    assert params is not None
    assert state.gc_threshold_bytes == 16 * _MIB
    assert state.degraded_ratio == pytest.approx(0.65)

    # Below threshold: no fire.
    assert state.on_ssd_write_completed(0.0, 8 * _MIB) is None
    # Crossing threshold fires with stall ~ stall_base (sigma ~ 0).
    gc_pass = state.on_ssd_write_completed(1.0, 8 * _MIB)
    assert gc_pass is not None
    assert gc_pass.stall_ms == pytest.approx(
        params.stall_base_ms, rel=1e-3
    )
    released, chained = state.on_gc_end(gc_pass.end_time)
    assert released == []
    assert chained is None

    audit = state.make_stats()["ssd_gc_audit"]
    assert audit["gc_parameter_source"] == "theory"
    assert audit["theory_write_amplification"] == pytest.approx(5.0)
    assert audit["observed_ssd_store_bytes"] == 16 * _MIB
    assert audit["expected_gc_count"] == 1
    assert audit["no_trigger_reason"] is None


def test_state_theory_no_trigger_reason() -> None:
    state = _state(capacity_bytes=8 * _GIB)
    state.on_ssd_write_completed(0.0, 1024)
    audit = state.make_stats()["ssd_gc_audit"]
    assert audit["observed_ssd_store_bytes"] == 1024
    assert audit["expected_gc_count"] == 0
    assert audit["no_trigger_reason"] == "store_volume_below_threshold"


# ----------------------------------------------------------------------
# SsdGcState: occupancy trigger
# ----------------------------------------------------------------------


def test_occupancy_trigger_low_usage_never_fires() -> None:
    state = _state(
        capacity_bytes=8 * _GIB,
        usage_fn=lambda: 0.4,
        gc_trigger_mode="occupancy",
        gc_occupancy_high_watermark=0.8,
        gc_occupancy_low_watermark=0.5,
    )
    assert state.on_ssd_write_completed(0.0, 1024) is None
    audit = state.make_stats()["ssd_gc_audit"]
    assert audit["no_trigger_reason"] == "occupancy_below_high_watermark"
    assert audit["occupancy_usage_max"] == pytest.approx(0.4)


def test_occupancy_trigger_fires_on_crossing_high_watermark() -> None:
    capacity = 8 * _GIB
    high, low = 0.8, 0.5
    budget = int((high - low) * capacity)
    state = _state(
        capacity_bytes=capacity,
        usage_fn=lambda: 0.85,
        gc_trigger_mode="occupancy",
        gc_occupancy_high_watermark=high,
        gc_occupancy_low_watermark=low,
    )
    params = state.theory_params
    assert params is not None
    assert state.gc_threshold_bytes == budget

    # First crossing fires immediately (armed at construction).
    gc_pass = state.on_ssd_write_completed(0.0, 1024)
    assert gc_pass is not None
    assert gc_pass.stall_ms == pytest.approx(
        params.stall_base_ms, rel=1e-3
    )
    assert gc_pass.usage_at_fire == pytest.approx(0.85)
    released, chained = state.on_gc_end(gc_pass.end_time)
    assert released == []
    assert chained is None  # debt not repaid during the pass

    # Not re-armed: a probe right after the pass must not fire again.
    assert state.on_ssd_write_completed(10.0, 1024) is None

    # After B_gc bytes of new stores the pass re-arms and fires again.
    gc_pass2 = state.on_ssd_write_completed(11.0, budget)
    assert gc_pass2 is not None
    released, chained = state.on_gc_end(gc_pass2.end_time)
    assert chained is None

    stats = state.make_stats()
    assert stats["ssd_gc_count"] == 2
    audit = stats["ssd_gc_audit"]
    assert audit["occupancy_usage_max"] == pytest.approx(0.85)
    assert audit["expected_gc_count"] >= 2
    assert audit["no_trigger_reason"] is None


def test_occupancy_trigger_requires_usage_fn() -> None:
    state = _state(
        capacity_bytes=8 * _GIB,
        usage_fn=None,
        gc_trigger_mode="occupancy",
    )
    assert state.on_ssd_write_completed(0.0, 1024) is None
    audit = state.make_stats()["ssd_gc_audit"]
    assert audit["no_trigger_reason"] == "occupancy_tracking_unavailable"


def test_occupancy_trigger_deterministic_stall() -> None:
    """Same seed + same usage sequence -> identical stalls."""
    capacity = 8 * _GIB

    def make() -> SsdGcState:
        return _state(
            capacity_bytes=capacity,
            usage_fn=lambda: 0.9,
            gc_trigger_mode="occupancy",
            gc_occupancy_high_watermark=0.8,
            gc_occupancy_low_watermark=0.5,
            gc_random_seed=7,
        )

    a, b = make(), make()
    pa = a.on_ssd_write_completed(0.0, 1024)
    pb = b.on_ssd_write_completed(0.0, 1024)
    assert pa is not None and pb is not None
    assert pa.stall_ms == pb.stall_ms


# ----------------------------------------------------------------------
# Explicit-mode isolation
# ----------------------------------------------------------------------


def test_explicit_mode_unchanged_when_theory_fields_present() -> None:
    """theory fields are inert in explicit mode (default)."""
    state = _state(
        gc_parameter_source="explicit",
        gc_trigger_write_gb=1e-7,
        gc_stall_mode="lognormal",
        gc_lognormal_mu=math.log(5.0),
        gc_lognormal_sigma=1e-6,
        gc_random_seed=1,
    )
    assert state.theory_params is None
    assert state.gc_threshold_bytes == int(1e-7 * _GIB)
    assert state.degraded_ratio == 0.5  # config default
    gc_pass = state.on_ssd_write_completed(0.0, 1024)
    assert gc_pass is not None
    assert gc_pass.stall_ms == pytest.approx(5.0, rel=1e-3)
    audit = state.make_stats()["ssd_gc_audit"]
    assert audit["gc_parameter_source"] == "explicit"
    assert "theory_write_amplification" not in audit
