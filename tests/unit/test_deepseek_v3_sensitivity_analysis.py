import importlib.util
from pathlib import Path

import pandas as pd


SCRIPT = (
    Path(__file__).parents[2]
    / "scripts"
    / "analyze_deepseek_v3_sensitivity.py"
)
SPEC = importlib.util.spec_from_file_location("sensitivity_analysis", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_bootstrap_mean_ci_is_deterministic() -> None:
    first = MODULE.bootstrap_mean_ci([1.0, 2.0, 3.0], samples=1000, seed=7)
    second = MODULE.bootstrap_mean_ci([1.0, 2.0, 3.0], samples=1000, seed=7)
    assert first == second
    assert first[0] <= 2.0 <= first[1]


def test_paired_effect_preserves_matched_seed_delta() -> None:
    rows = []
    for seed in (101, 102, 103):
        for profile, value in (("a_native", 10.0 + seed), ("b_native", 7.0 + seed)):
            rows.append(
                {
                    "load_fraction": 0.5,
                    "profile": profile,
                    "gc_level": "off",
                    "layerwise": False,
                    "seed": seed,
                    **{metric: value for metric in MODULE.METRICS},
                }
            )
    result = MODULE._paired_effect(
        pd.DataFrame(rows),
        comparison="ssd_a_minus_b",
        left_filter={"profile": "a_native"},
        right_filter={"profile": "b_native"},
        group_fields=["load_fraction", "gc_level", "layerwise"],
        samples=1000,
        seed=11,
    )
    achieved = next(row for row in result if row["metric"] == "achieved_qps")
    assert achieved["n_pairs"] == 3
    assert achieved["mean_paired_delta"] == 3.0
    assert achieved["ci95_low"] == 3.0
    assert achieved["ci95_high"] == 3.0
