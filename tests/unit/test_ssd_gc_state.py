#!/usr/bin/env python3
"""M0 unit tests: SSD GC configuration and SsdGcState state machine."""
from __future__ import annotations

import math

import numpy as np
import pytest

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
)
from frontier.kv_cache_transfer.ssd_gc_state import SsdGcState


def _gc_config(**overrides) -> AnalyticalMultiLevelCacheConfig:
    params = {
        "enable_ssd_gc": True,
        "cpu_capacity_gb": 8.0,
        "ssd_capacity_gb": 8.0,
        "enable_async_load": True,
        "enable_bandwidth_contention": True,
    }
    params.update(overrides)
    return AnalyticalMultiLevelCacheConfig(**params)


def _state(
    *,
    capacity_bytes: int = 4 * 65536,
    domain_id: int = 0,
    **config_overrides,
) -> SsdGcState:
    return SsdGcState(
        _gc_config(**config_overrides),
        capacity_bytes=capacity_bytes,
        domain_id=domain_id,
    )


def _fire_once(state: SsdGcState, now: float, write_bytes: int) -> float:
    """Drive one full GC pass through the public API; returns stall ms."""
    gc_pass = state.on_ssd_write_completed(now, write_bytes)
    assert gc_pass is not None, "expected a GC pass to fire"
    released, chained = state.on_gc_end(gc_pass.end_time)
    assert chained is None
    assert released == []
    return gc_pass.stall_ms


# ----------------------------------------------------------------------
# Config validation
# ----------------------------------------------------------------------


def test_config_requires_ssd_capacity() -> None:
    with pytest.raises(ValueError, match="ssd_capacity_gb"):
        AnalyticalMultiLevelCacheConfig(
            enable_ssd_gc=True,
            ssd_capacity_gb=0.0,
        )


def test_config_requires_async_load() -> None:
    with pytest.raises(ValueError, match="enable_async_load"):
        AnalyticalMultiLevelCacheConfig(
            enable_ssd_gc=True,
            cpu_capacity_gb=8.0,
            ssd_capacity_gb=8.0,
            enable_async_load=False,
        )


def test_config_validates_trigger_modes() -> None:
    with pytest.raises(ValueError, match="gc_trigger_mode"):
        _gc_config(gc_trigger_mode="bogus")
    with pytest.raises(ValueError, match="gc_interval_sec"):
        _gc_config(gc_trigger_mode="periodic", gc_interval_sec=0.0)


def test_config_validates_service_policy() -> None:
    with pytest.raises(ValueError, match="gc_service_policy"):
        _gc_config(gc_service_policy="bogus")
    with pytest.raises(ValueError, match="gc_degraded_bandwidth_ratio"):
        _gc_config(gc_degraded_bandwidth_ratio=1.5)
    with pytest.raises(ValueError, match="gc_priority_policy"):
        _gc_config(gc_priority_policy="bogus")


def test_config_validates_stall_mode() -> None:
    with pytest.raises(ValueError, match="gc_stall_mode"):
        _gc_config(gc_stall_mode="bogus")
    with pytest.raises(ValueError, match="gc_copy_bandwidth_gbps"):
        _gc_config(gc_stall_mode="structured_jitter", gc_copy_bandwidth_gbps=0.0)
    with pytest.raises(ValueError, match="gc_lognormal_sigma"):
        _gc_config(gc_lognormal_sigma=0.0)
    with pytest.raises(ValueError, match="gc_phase_offset"):
        _gc_config(gc_phase_offset=1.0)


# ----------------------------------------------------------------------
# Trigger model
# ----------------------------------------------------------------------


def test_write_volume_threshold_derivation() -> None:
    capacity = 4 * 65536
    state = _state(capacity_bytes=capacity, overprovisioning_ratio=0.25)
    # op_bytes = capacity * 0.25; WA = 1/(1-0.25) = 4/3.
    expected = int(capacity * 0.25 * (4.0 / 3.0))
    assert state.gc_threshold_bytes == expected


def test_write_volume_absolute_override() -> None:
    state = _state(gc_trigger_write_gb=1e-6)
    assert state.gc_threshold_bytes == int(1e-6 * (1024**3))


def test_write_threshold_fires_once_and_busy_blocks() -> None:
    state = _state(gc_trigger_write_gb=1e-6)
    gc_pass = state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    assert gc_pass is not None
    assert gc_pass.start_time == 0.0
    assert state.is_busy
    assert state.io_queue_depth == 0
    # No double fire while busy.
    assert state.on_ssd_write_completed(0.01, state.gc_threshold_bytes) is None


def test_chained_fire_on_writes_during_gc_window() -> None:
    state = _state(gc_trigger_write_gb=1e-6, gc_lognormal_sigma=1e-6)
    gc_pass = state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    assert gc_pass is not None
    # Writes accrue during the window; the GCEnd probe must chain a second pass.
    state.on_ssd_write_completed(0.001, state.gc_threshold_bytes)
    released, chained = state.on_gc_end(gc_pass.end_time)
    assert released == []
    assert chained is not None
    assert chained.chained is True
    assert chained.start_time == gc_pass.end_time


def test_no_chained_fire_without_fresh_writes() -> None:
    state = _state(gc_trigger_write_gb=1e-6, gc_lognormal_sigma=1e-6)
    gc_pass = state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    released, chained = state.on_gc_end(gc_pass.end_time)
    assert chained is None
    assert released == []


def test_periodic_trigger_and_phase() -> None:
    state = _state(
        gc_trigger_mode="periodic",
        gc_interval_sec=1.0,
        gc_phase_offset=0.5,
        gc_lognormal_sigma=1e-6,
    )
    # First fire happens at phase * interval (0.5s).
    assert state.on_ssd_write_completed(0.0, 1) is None
    gc_pass = state.on_ssd_write_completed(0.5, 1)
    assert gc_pass is not None
    assert gc_pass.start_time == pytest.approx(0.5)
    released, chained = state.on_gc_end(gc_pass.end_time)
    assert chained is None
    # Next fire advances by the interval.
    assert state.on_ssd_write_completed(0.6, 1) is None
    gc_pass2 = state.on_ssd_write_completed(1.5, 1)
    assert gc_pass2 is not None
    assert gc_pass2.start_time == pytest.approx(1.5)


def test_periodic_fire_on_io_arrival() -> None:
    state = _state(
        gc_trigger_mode="periodic",
        gc_interval_sec=1.0,
        gc_phase_offset=0.0,
        gc_lognormal_sigma=1e-6,
    )
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="read", emit_at=0.0, duration_ms=1.0, build_end=lambda t: None
    )
    assert fired is not None
    assert fired.start_time == pytest.approx(0.0)
    released, chained = state.on_gc_end(fired.end_time)
    assert chained is None
    assert released == []
    _, _, _, fired2 = state.plan_io(
        direction="read", emit_at=1.0, duration_ms=1.0, build_end=lambda t: None
    )
    assert fired2 is not None
    assert fired2.start_time == pytest.approx(1.0)


# ----------------------------------------------------------------------
# Service models
# ----------------------------------------------------------------------


def test_idle_plan_io_returns_base_end() -> None:
    state = _state()
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="read", emit_at=1.0, duration_ms=10.0, build_end=lambda t: None
    )
    assert queued is False
    assert end_time == pytest.approx(1.01)
    assert gc_wait == 0.0
    assert fired is None


def test_full_block_queues_and_releases_at_gc_end() -> None:
    state = _state(
        gc_service_policy="full_block",
        gc_trigger_write_gb=1e-6,
        gc_lognormal_sigma=1e-6,
    )
    state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    ends = []
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="read",
        emit_at=0.01,
        duration_ms=5.0,
        build_end=lambda t: ends.append(t) or t,
    )
    assert queued is True
    assert end_time is None
    assert gc_wait == 0.0
    assert fired is None
    gc_end = state._gc_free_at
    released, chained = state.on_gc_end(gc_end)
    assert chained is None
    assert len(released) == 1
    assert released[0] == pytest.approx(max(0.01, gc_end) + 0.005)
    assert ends == [pytest.approx(max(0.01, gc_end) + 0.005)]


def test_reads_first_release_order() -> None:
    state = _state(
        gc_service_policy="full_block",
        gc_priority_policy="reads_first",
        gc_trigger_write_gb=1e-6,
        gc_lognormal_sigma=1e-6,
    )
    state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    order: list[str] = []
    _, _, _, fired = state.plan_io(
        direction="write",
        emit_at=0.01,
        duration_ms=1.0,
        build_end=lambda t, direction="write": order.append(direction) or t,
    )
    _, _, _, fired2 = state.plan_io(
        direction="read",
        emit_at=0.02,
        duration_ms=1.0,
        build_end=lambda t, direction="read": order.append(direction) or t,
    )
    assert fired is None
    assert fired2 is None
    released, _ = state.on_gc_end(state._gc_free_at)
    assert order == ["read", "write"]
    assert len(released) == 2


def test_degraded_bandwidth_scales_duration() -> None:
    state = _state(
        gc_service_policy="degraded_bandwidth",
        gc_degraded_bandwidth_ratio=0.5,
        gc_trigger_write_gb=1e-6,
        gc_lognormal_sigma=1e-6,
    )
    state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="read", emit_at=0.01, duration_ms=10.0, build_end=lambda t: None
    )
    assert queued is False
    assert end_time == pytest.approx(0.01 + 0.020)
    assert gc_wait == pytest.approx(10.0)
    assert fired is None
    assert state.io_queue_depth == 0


def test_full_block_does_not_queue_when_disabled() -> None:
    state = _state(enable_ssd_gc=False)
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="read", emit_at=0.0, duration_ms=5.0, build_end=lambda t: None
    )
    assert queued is False
    assert end_time == pytest.approx(0.005)
    assert gc_wait == 0.0
    assert fired is None


# ----------------------------------------------------------------------
# Stall distribution & determinism
# ----------------------------------------------------------------------


def test_lognormal_stall_quantiles() -> None:
    mu = math.log(5.0)
    sigma = 0.5
    state = _state(
        gc_stall_mode="lognormal",
        gc_lognormal_mu=mu,
        gc_lognormal_sigma=sigma,
        gc_trigger_write_gb=1e-6,
        gc_random_seed=7,
    )
    stalls = [
        _fire_once(state, float(i) * 0.01, state.gc_threshold_bytes)
        for i in range(2000)
    ]
    arr = np.array(stalls)
    assert 0.5 * math.exp(mu) < float(np.percentile(arr, 50)) < 2.0 * math.exp(mu)
    expected_p99 = math.exp(mu + 2.326 * sigma)
    assert 0.25 * expected_p99 < float(np.percentile(arr, 99)) < 4.0 * expected_p99


def test_structured_stall_scales_with_capacity() -> None:
    config = _gc_config(
        gc_stall_mode="structured_jitter",
        gc_copy_bandwidth_gbps=1.0,
        gc_fixed_overhead_ms=0.0,
        gc_lognormal_sigma=1e-6,
        gc_random_seed=3,
        gc_trigger_write_gb=1e-6,
    )
    small = SsdGcState(config, capacity_bytes=1024**3, domain_id=0)
    large = SsdGcState(config, capacity_bytes=4 * 1024**3, domain_id=1)
    stall_small = _fire_once(small, 0.0, small.gc_threshold_bytes)
    stall_large = _fire_once(large, 0.0, large.gc_threshold_bytes)
    assert stall_large > stall_small * 3.0


def test_same_seed_reproducible_and_seed_changes_stall_values() -> None:
    kwargs = {
        "gc_stall_mode": "lognormal",
        "gc_trigger_write_gb": 1e-6,
        "gc_lognormal_sigma": 1.0,
    }
    state_a = _state(gc_random_seed=11, **kwargs)
    state_b = _state(gc_random_seed=11, **kwargs)
    state_c = _state(gc_random_seed=12, **kwargs)
    stalls_a = [_fire_once(state_a, float(i) * 0.01, state_a.gc_threshold_bytes) for i in range(50)]
    stalls_b = [_fire_once(state_b, float(i) * 0.01, state_b.gc_threshold_bytes) for i in range(50)]
    stalls_c = [_fire_once(state_c, float(i) * 0.01, state_c.gc_threshold_bytes) for i in range(50)]
    assert stalls_a == stalls_b
    assert stalls_a != stalls_c
    # Fire count/timing is seed-independent for write_volume mode.
    assert len(stalls_a) == len(stalls_c)


def test_stats_aggregate() -> None:
    state = _state(
        gc_service_policy="full_block",
        gc_trigger_write_gb=1e-6,
        gc_lognormal_sigma=1e-6,
    )
    state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    state.plan_io(direction="read", emit_at=0.01, duration_ms=1.0, build_end=lambda t: None)
    state.on_gc_end(state._gc_free_at)
    stats = state.make_stats()
    assert stats["ssd_gc_count"] == 1
    assert stats["ssd_io_queue_depth_peak"] == 1
    assert stats["ssd_gc_blocked_load_count"] == 1
    assert stats["ssd_gc_stall_p50_ms"] is not None


# ----------------------------------------------------------------------
# Mixture (per-I/O extreme long-tail) stall mode
# ----------------------------------------------------------------------


def test_config_validates_mixture_mode() -> None:
    with pytest.raises(ValueError, match="gc_extreme_stall_ms"):
        _gc_config(gc_stall_mode="mixture")
    with pytest.raises(ValueError, match="gc_extreme_stall_ms"):
        _gc_config(
            gc_stall_mode="mixture",
            gc_extreme_stall_ms=0.0,
            gc_extreme_probability=5e-4,
        )
    with pytest.raises(ValueError, match="gc_extreme_probability"):
        _gc_config(
            gc_stall_mode="mixture",
            gc_extreme_stall_ms=100.0,
            gc_extreme_probability=0.0,
        )
    with pytest.raises(ValueError, match="gc_extreme_probability"):
        _gc_config(
            gc_stall_mode="mixture",
            gc_extreme_stall_ms=100.0,
            gc_extreme_probability=1.0,
        )
    config = _gc_config(
        gc_stall_mode="mixture",
        gc_extreme_stall_ms=100.0,
        gc_extreme_probability=5e-4,
    )
    assert config.gc_extreme_stall_ms == 100.0
    assert config.gc_extreme_probability == 5e-4


def test_mixture_idle_extreme_stall_applies_to_loads_only() -> None:
    state = _state(
        gc_stall_mode="mixture",
        gc_extreme_stall_ms=100.0,
        gc_extreme_probability=1.0 - 1e-9,
        gc_lognormal_sigma=1e-6,
        gc_random_seed=7,
    )
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="read",
        emit_at=1.0,
        duration_ms=10.0,
        build_end=lambda t: None,
    )
    assert queued is False
    assert end_time == pytest.approx(1.0 + (10.0 + 100.0) * 1e-3)
    assert gc_wait == pytest.approx(100.0)
    assert fired is None

    # Stores keep normal service under the per-I/O load-tail semantics.
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="write",
        emit_at=2.0,
        duration_ms=10.0,
        build_end=lambda t: None,
    )
    assert queued is False
    assert end_time == pytest.approx(2.01)
    assert gc_wait == 0.0


def test_mixture_tiny_probability_keeps_normal_service() -> None:
    state = _state(
        gc_stall_mode="mixture",
        gc_extreme_stall_ms=100.0,
        gc_extreme_probability=1e-12,
        gc_lognormal_sigma=1e-6,
        gc_random_seed=7,
    )
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="read",
        emit_at=1.0,
        duration_ms=10.0,
        build_end=lambda t: None,
    )
    assert queued is False
    assert end_time == pytest.approx(1.01)
    assert gc_wait == 0.0
    assert fired is None


def test_mixture_full_block_queued_extreme_release() -> None:
    state = _state(
        gc_service_policy="full_block",
        gc_trigger_write_gb=1e-6,
        gc_stall_mode="mixture",
        gc_extreme_stall_ms=40.0,
        gc_extreme_probability=1.0 - 1e-9,
        gc_lognormal_sigma=1e-6,
        gc_random_seed=7,
    )
    state.on_ssd_write_completed(0.0, state.gc_threshold_bytes)
    ends: list[float] = []
    queued, end_time, gc_wait, fired = state.plan_io(
        direction="read",
        emit_at=0.01,
        duration_ms=5.0,
        build_end=lambda t: ends.append(t) or t,
    )
    assert queued is True
    assert end_time is None
    assert fired is None
    gc_end = state._gc_free_at
    released, chained = state.on_gc_end(gc_end)
    assert chained is None
    expected_end = max(0.01, gc_end) + (5.0 + 40.0) * 1e-3
    assert len(released) == 1
    assert released[0] == pytest.approx(expected_end)
    assert ends == [pytest.approx(expected_end)]


def test_mixture_stats_and_audit() -> None:
    state = _state(
        gc_stall_mode="mixture",
        gc_extreme_stall_ms=50.0,
        gc_extreme_probability=1.0 - 1e-9,
        gc_lognormal_sigma=1e-6,
        gc_random_seed=7,
    )
    state.plan_io(
        direction="read",
        emit_at=0.0,
        duration_ms=1.0,
        build_end=lambda t: None,
    )
    stats = state.make_stats()
    assert stats["ssd_gc_extreme_io_count"] == 1
    assert stats["ssd_gc_extreme_total_ms"] == pytest.approx(50.0)
    assert stats["ssd_gc_blocked_load_count"] == 1
    assert stats["ssd_gc_extra_load_ms"] == pytest.approx(50.0)
    audit = stats["ssd_gc_audit"]
    assert audit["gc_stall_mode"] == "mixture"
    assert audit["gc_extreme_stall_ms"] == pytest.approx(50.0)
    assert audit["gc_extreme_probability"] == pytest.approx(
        1.0 - 1e-9, abs=1e-9
    )


def test_mixture_statistical_rate() -> None:
    """Observed extreme rate over many reads tracks p (fixed-seed, wide band)."""
    state = _state(
        gc_stall_mode="mixture",
        gc_extreme_stall_ms=100.0,
        gc_extreme_probability=5e-4,
        gc_lognormal_sigma=1e-6,
        gc_random_seed=7,
    )
    n = 20000
    count = 0
    for i in range(n):
        _, _, gc_wait, _ = state.plan_io(
            direction="read",
            emit_at=float(i) * 1e-6,
            duration_ms=0.1,
            build_end=lambda t: None,
        )
        if gc_wait > 0:
            count += 1
    # Expected n * p = 10; wide band guards against RNG-version drift.
    assert 3 <= count <= 30


def test_mixture_normal_pass_uses_fixed_overhead() -> None:
    state = _state(
        gc_stall_mode="mixture",
        gc_extreme_stall_ms=100.0,
        gc_extreme_probability=1e-12,
        gc_fixed_overhead_ms=10.0,
        gc_trigger_write_gb=1e-6,
        gc_lognormal_sigma=1e-6,
        gc_random_seed=7,
    )
    stall = _fire_once(state, 0.0, state.gc_threshold_bytes)
    assert stall == pytest.approx(10.0)
