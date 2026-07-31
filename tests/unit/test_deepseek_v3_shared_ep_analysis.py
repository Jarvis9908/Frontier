from __future__ import annotations

import pandas as pd

from scripts.analyze_deepseek_v3_shared_ep_validation import (
    aggregate_runs,
    native_ab_effects,
    paired_ep_effects,
)


def _frame() -> pd.DataFrame:
    rows = []
    for seed in (1, 2, 3):
        for scenario, base_ttft in (("a_native", 10.0), ("b_native", 20.0)):
            for mode, multiplier, throughput in (
                ("independent", 1.0, 10.0),
                ("shared_fcfs", 2.0, 5.0),
            ):
                rows.append(
                    {
                        "efficiency_case": "base",
                        "scenario": scenario,
                        "ep_capacity_mode": mode,
                        "gc_enabled": 1,
                        "layerwise": 1,
                        "qps": 8.0,
                        "seed": seed,
                        "ttft_p99_ms": base_ttft * multiplier,
                        "throughput_requests_per_second": throughput,
                        "mean_ep_queue_ms": 0.0 if mode == "independent" else 5.0,
                        "mean_ep_service_ms": 100.0,
                        "shared_ep_capacity_requests_per_second": 10.0,
                        "ep_queue_request_rate": 0.0 if mode == "independent" else 1.0,
                        "mean_gc_blocked_ms": 0.0,
                        "mask_failure_layer_rate": 0.1,
                    }
                )
    return pd.DataFrame(rows)


def test_shared_ep_analysis_preserves_modes_and_seed_pairing() -> None:
    frame = _frame()
    aggregate = aggregate_runs(frame)
    effects = paired_ep_effects(frame)
    ab = native_ab_effects(frame)

    assert set(aggregate["ep_capacity_mode"]) == {"independent", "shared_fcfs"}
    ttft = effects[
        effects["metric"] == "ttft_p99_shared_over_independent"
    ]
    assert set(ttft["matched_seeds"]) == {3}
    assert set(ttft["effect_mean"]) == {2.0}
    ab_ttft = ab[ab["metric"] == "ttft_p99_b_over_a"]
    assert set(ab_ttft["effect_mean"]) == {2.0}
