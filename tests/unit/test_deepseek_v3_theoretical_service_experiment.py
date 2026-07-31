from __future__ import annotations

from scripts.deepseek_v3_theoretical_service_experiment import (
    EFFICIENCIES,
    SSD_A,
    StorageProfile,
    RooflineDeepSeekV3,
    simulate,
    summarize,
)


def test_roofline_uses_checked_in_mla_kv_shape() -> None:
    model = RooflineDeepSeekV3(EFFICIENCIES["base"])
    assert model.kv_bytes_per_token == 70_272
    windows = model.layer_windows_ms(new_tokens=512, context_tokens=4_608)
    assert len(windows) == 61
    assert min(windows) > 0.0


def test_layerwise_reduces_no_gc_ttft_for_same_matched_workload() -> None:
    common = dict(
        profile=SSD_A,
        efficiency=EFFICIENCIES["base"],
        qps=0.05,
        requests=100,
        seed=7,
        gc_enabled=False,
        below_hit_rate=1.0,
    )
    without, _ = simulate(**common, layerwise=False)
    with_layerwise, _ = simulate(**common, layerwise=True)
    assert summarize(with_layerwise)["ttft_p99_ms"] < summarize(without)["ttft_p99_ms"]


def test_gc_write_windows_produce_gc_attributed_wait() -> None:
    gc_stress = StorageProfile(
        "gc_stress", "A", True, 20.0, 10.0,
        gc_write_interval_gb=0.01, gc_median_ms=100.0, gc_sigma=0.0,
    )
    result, metadata = simulate(
        profile=gc_stress,
        efficiency=EFFICIENCIES["base"],
        qps=5.0,
        requests=200,
        seed=3,
        layerwise=True,
        gc_enabled=True,
        below_hit_rate=1.0,
    )
    assert metadata["gc_passes_total"] > 0
    assert float(result["gc_blocked_ms"].max()) > 0.0


def test_shared_ep_capacity_adds_global_queueing_across_dp_groups() -> None:
    common = dict(
        profile=SSD_A,
        efficiency=EFFICIENCIES["base"],
        qps=12.0,
        requests=100,
        seed=11,
        layerwise=True,
        gc_enabled=False,
        below_hit_rate=0.5,
    )
    independent, independent_metadata = simulate(
        **common,
        ep_capacity_mode="independent",
    )
    shared, shared_metadata = simulate(
        **common,
        ep_capacity_mode="shared_fcfs",
    )

    assert independent_metadata["ep_capacity_mode"] == "independent"
    assert shared_metadata["ep_capacity_mode"] == "shared_fcfs"
    assert float(independent["ep_queue_ms"].max()) == 0.0
    assert float(shared["ep_queue_ms"].max()) > 0.0
    assert summarize(shared)["ttft_p99_ms"] > summarize(independent)["ttft_p99_ms"]
    assert (
        summarize(shared)["throughput_requests_per_second"]
        < summarize(independent)["throughput_requests_per_second"]
    )


def test_unknown_ep_capacity_mode_is_rejected() -> None:
    import pytest

    with pytest.raises(ValueError, match="unsupported ep_capacity_mode"):
        simulate(
            profile=SSD_A,
            efficiency=EFFICIENCIES["base"],
            qps=1.0,
            requests=100,
            seed=1,
            layerwise=True,
            gc_enabled=False,
            below_hit_rate=0.5,
            ep_capacity_mode="not-a-mode",
        )
