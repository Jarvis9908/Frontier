import pytest

from frontier.entities.request import Request
from scripts.deepseek_v3_gc_overlap_microexperiment import (
    deepseek_v3_kv_bytes_per_token,
    run_case,
)


def _case(profile: str, stall_ms: float, layerwise: bool):
    return run_case(
        profile=profile,
        cached_tokens=4096,
        stall_ms=stall_ms,
        layerwise=layerwise,
        load_arrival_ms=0.1,
        per_layer_compute_ms=1.0,
        overlap_efficiency=0.8,
    )


def test_deepseek_v3_original_mla_kv_size() -> None:
    assert deepseek_v3_kv_bytes_per_token() == 70_272


def test_gc_overlap_queue_wait_is_exposed_after_layerwise_overlap() -> None:
    no_layerwise = _case("ssd_a", 100.0, False)
    layerwise = _case("ssd_a", 100.0, True)

    assert no_layerwise["gc_queue_wait_ms"] == pytest.approx(99.9)
    assert layerwise["gc_queue_wait_ms"] == pytest.approx(99.9)
    assert layerwise["layerwise_hidden_ms"] > 0.0
    assert layerwise["exposed_load_gate_ms"] == pytest.approx(
        layerwise["effective_bandwidth_load_ms"]
        + layerwise["gc_queue_wait_ms"]
    )
    assert (
        layerwise["exposed_load_gate_ms"]
        < no_layerwise["exposed_load_gate_ms"]
    )


def test_no_gds_path_has_higher_raw_load_time() -> None:
    ssd_a = _case("ssd_a", 0.0, False)
    ssd_b = _case("ssd_b", 0.0, False)

    assert ssd_b["raw_load_ms"] > ssd_a["raw_load_ms"]
    assert ssd_a["gc_queue_wait_ms"] == 0.0
    assert ssd_b["gc_queue_wait_ms"] == 0.0


def test_request_accumulates_load_causal_breakdown() -> None:
    request = Request(
        arrived_at=0.0,
        num_prefill_tokens=16,
        num_decode_tokens=1,
    )
    request.on_kv_tier_load_complete(
        0.125,
        0.125,
        raw_load_time=0.100,
        layerwise_hidden_time=0.075,
        queue_wait_time=0.100,
        gc_blocked_time=0.100,
    )

    assert request.kv_tier_load_time == pytest.approx(0.125)
    assert request.kv_tier_load_raw_time == pytest.approx(0.100)
    assert request.kv_tier_load_layerwise_hidden_time == pytest.approx(0.075)
    assert request.kv_tier_load_queue_wait_time == pytest.approx(0.100)
    assert request.kv_tier_load_gc_blocked_time == pytest.approx(0.100)
