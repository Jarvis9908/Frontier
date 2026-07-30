from scripts.deepseek_v3_theoretical_envelope import (
    gc_rows,
    kv_bytes_per_token,
    transport_rows,
)


def test_mla_kv_footprint_matches_checked_in_deepseek_shape() -> None:
    assert kv_bytes_per_token(dtype_bytes=2, tp=8) == 70_272
    assert kv_bytes_per_token(dtype_bytes=1, tp=8) == 35_136


def test_transport_envelope_preserves_expected_ordering() -> None:
    rows = transport_rows()
    selected = {
        (row["media"], row["efficiency_case"]): row
        for row in rows
        if row["dtype"] == "bf16" and row["prefix_tokens"] == 65536
    }
    assert (
        selected[("A", "base")]["load_lower_bound_ms"]
        < selected[("B", "base")]["load_lower_bound_ms"]
    )
    assert selected[("B", "base")]["host_stage_ms"] > 0
    assert selected[("A", "base")]["host_stage_ms"] == 0


def test_gc_assumption_quantiles_are_monotonic() -> None:
    rows = gc_rows()
    for case in ("low", "base", "high"):
        values = [
            row["stall_ms"] for row in rows if row["gc_case"] == case
        ]
        assert values == sorted(values)
