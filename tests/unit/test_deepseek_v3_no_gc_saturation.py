from __future__ import annotations

import pytest

from scripts.deepseek_v3_no_gc_saturation import (
    classify_saturation,
    generate_poisson_trace,
)


def test_poisson_trace_is_matched_seed_and_preserves_prefix_reuse() -> None:
    slow = generate_poisson_trace(
        offered_qps=1.0,
        num_requests=16,
        num_sessions=8,
        prefill_tokens=512,
        decode_tokens=32,
        prefix_reuse=0.5,
        block_size=16,
        seed=7,
    )
    fast = generate_poisson_trace(
        offered_qps=2.0,
        num_requests=16,
        num_sessions=8,
        prefill_tokens=512,
        decode_tokens=32,
        prefix_reuse=0.5,
        block_size=16,
        seed=7,
    )

    slow_arrivals = [float(row["arrived_at"]) for row in slow]
    fast_arrivals = [float(row["arrived_at"]) for row in fast]
    assert fast_arrivals == pytest.approx([value / 2.0 for value in slow_arrivals])

    first = str(slow[0]["block_hash_ids"]).split("|")
    replay = str(slow[8]["block_hash_ids"]).split("|")
    assert len(first) == len(replay) == 32
    assert replay[:16] == first[:16]
    assert replay[16:] != first[16:]


def test_saturation_requires_two_independent_signals() -> None:
    rows = [
        {
            "offered_qps": 1.0,
            "achieved_qps": 0.98,
            "throughput_efficiency": 0.98,
            "ttft_p95_ms": 100.0,
            "waiting_p95_ms": 10.0,
        },
        {
            "offered_qps": 2.0,
            "achieved_qps": 1.8,
            "throughput_efficiency": 0.90,
            "ttft_p95_ms": 120.0,
            "waiting_p95_ms": 15.0,
        },
        {
            "offered_qps": 4.0,
            "achieved_qps": 2.0,
            "throughput_efficiency": 0.50,
            "ttft_p95_ms": 250.0,
            "waiting_p95_ms": 30.0,
        },
    ]

    result = classify_saturation(rows)
    assert result["classification"] == "bracketed"
    assert result["bracket"]["last_unsaturated_qps"] == 2.0
    assert result["bracket"]["saturated_qps"] == 4.0
    assert rows[-1]["saturation_signal_count"] >= 2
