import pandas as pd

from scripts.analyze_deepseek_v3_ssd_gc_experiment import factorial_effects


def test_factorial_effects_recover_balanced_media_contrast() -> None:
    rows = []
    for seed in (1, 2, 3):
        for media in ("A", "B"):
            for gds in (0, 1):
                for gc_profile in ("A", "B"):
                    for layerwise in (0, 1):
                        value = 10.0 + (5.0 if media == "B" else 0.0)
                        rows.append(
                            {
                                "seed": seed,
                                "gc": 1,
                                "media": media,
                                "gds": gds,
                                "gc_profile": gc_profile,
                                "layerwise": layerwise,
                                "ttft_p99_ms": value,
                                "e2e_p99_ms": value,
                                "load_p99_ms": value,
                                "gc_blocked_p99_ms": value,
                                "tokens_per_second": value,
                            }
                        )
    effects = factorial_effects(pd.DataFrame(rows))
    media_ttft = effects[
        (effects["gc"] == 1)
        & (effects["factor"] == "media")
        & (effects["metric"] == "ttft_p99_ms")
    ].iloc[0]
    assert media_ttft["effect_mean"] == 5.0
    assert media_ttft["bootstrap_ci95_low"] == 5.0
    assert media_ttft["bootstrap_ci95_high"] == 5.0
