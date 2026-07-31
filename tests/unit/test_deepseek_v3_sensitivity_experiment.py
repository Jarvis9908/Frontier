import csv
from pathlib import Path

from scripts.deepseek_v3_sensitivity_experiment import (
    generate_s0_trace,
    generate_s1_trace,
)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_s0_trace_uses_global_poisson_and_unique_prefixes(tmp_path: Path) -> None:
    path = tmp_path / "s0.csv"
    generate_s0_trace(
        path,
        qps=2.0,
        request_count=10,
        input_tokens=512,
        output_tokens=2,
        seed=7,
    )
    rows = _read(path)

    assert len(rows) == 10
    assert [float(row["arrived_at"]) for row in rows] == sorted(
        float(row["arrived_at"]) for row in rows
    )
    assert len({row["block_hash_ids"] for row in rows}) == 10


def test_s1_trace_has_warmup_and_requested_prefix_reuse(tmp_path: Path) -> None:
    path = tmp_path / "s1.csv"
    generate_s1_trace(
        path,
        qps=1.0,
        measurement_requests=17,
        input_tokens=512,
        output_tokens=2,
        prefix_reuse=0.75,
        seed=11,
    )
    rows = _read(path)

    assert len(rows) == 34
    warmup = rows[0]["block_hash_ids"].split("|")
    replay = rows[17]["block_hash_ids"].split("|")
    assert replay[:24] == warmup[:24]
    assert replay[24:] != warmup[24:]
    assert float(rows[17]["arrived_at"]) > float(rows[16]["arrived_at"])
