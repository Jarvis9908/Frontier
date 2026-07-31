import json
from types import SimpleNamespace

import plotly.graph_objects as go
import pytest

from frontier.config.config import MetricsConfig
from frontier.metrics.constants import RequestMetricsTimeDistributions
from frontier.metrics import summary_plots
from frontier.metrics.data_series import DataSeries
from frontier.metrics.metrics_store import MetricsStore
from frontier.metrics.summary_plots import (
    aggregate_decode_batch_scaling,
    aggregate_op_families,
    build_decode_batch_scaling_figure,
    build_latency_by_arrival_figure,
    build_latency_cdf_figure,
    build_op_family_share_figure,
    write_summary_plots,
)


def _series(name: str, values):
    ds = DataSeries("Request Id", name)
    for i, v in enumerate(values):
        ds.put(i, v)
    return ds


def _series_map():
    return {
        "ttft": _series("ttft", [10.0, 5.0, 8.0]),
        "tpot": _series("tpot", [2.0, 1.0, 1.5]),
        "request_e2e_time": _series("request_e2e_time", [50.0, 30.0, 40.0]),
    }


def _request_metrics_time_distributions_stub():
    return {
        RequestMetricsTimeDistributions.TTFT: _series("ttft", [10.0, 5.0, 8.0]),
        RequestMetricsTimeDistributions.TPOT: _series("tpot", [2.0, 1.0, 1.5]),
        RequestMetricsTimeDistributions.REQUEST_E2E_TIME: _series(
            "request_e2e_time", [50.0, 30.0, 40.0]
        ),
    }


def _ledger_row(
    stage_id,
    component_ms,
    total_ms,
    n_req,
    tokens,
):
    return {
        "batch_id": 0,
        "cluster_type": "MONOLITHIC",
        "dp_id": 0,
        "execution_time": {
            "component_ledger_ms": component_ms,
            "diagnostic_component_ledger_ms": {},
            "diagnostic_total_time_ms": total_ms,
            "model_time_ms": total_ms,
            "total_time_ms": total_ms,
        },
        "replica_id": 0,
        "request_ids": [str(i) for i in range(n_req)],
        "request_num_tokens": [tokens // n_req] * n_req,
        "stage_end_ts": stage_id + 1,
        "stage_id": stage_id,
        "stage_start_ts": stage_id,
    }


def _write_fixture_ledger(path) -> None:
    prefill_comp = {
        "attention_prefill_execution_time": 10.0,
        "attention_pre_proj_time": 5.0,
        "attn_norm_time": 1.0,
        "moe_gating_linear_time": 2.0,
        "moe_grouped_gemm_time": 20.0,
        "moe_shuffling_time": 1.0,
        "add_attn_residual_time": 1.0,
        "schedule_time": 0.5,
        "sampler_e2e_time": 0.5,
    }
    decode_comp = {
        "attention_decode_execution_time": 12.0,
        "attention_kv_cache_save_execution_time": 3.0,
        "attention_pre_proj_time": 6.0,
        "attention_post_proj_time": 6.0,
        "attn_norm_time": 1.0,
        "moe_gating_linear_time": 2.0,
        "moe_gating_routing_topk_time": 1.0,
        "moe_grouped_gemm_time": 25.0,
        "moe_shuffling_time": 1.0,
        "add_ffn_residual_time": 1.0,
        "schedule_time": 0.5,
        "sampler_e2e_time": 0.5,
        "process_model_outputs_time": 0.5,
    }
    rows = [
        _ledger_row(0, prefill_comp, 41.0, 2, 16),
        _ledger_row(1, decode_comp, 60.0, 1, 1),
        _ledger_row(2, decode_comp, 1.0, 2, 2),
    ]
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def test_metrics_config_store_summary_plots_defaults_to_true() -> None:
    assert MetricsConfig().store_summary_plots is True


def test_build_latency_cdf_figure_has_three_ordered_traces() -> None:
    fig = build_latency_cdf_figure(_series_map())

    names = [trace.name for trace in fig.data]
    assert names == ["TTFT", "TPOT", "E2E"]

    ttft_trace = fig.data[0]
    assert list(ttft_trace.x) == [5.0, 8.0, 10.0]
    assert list(ttft_trace.y) == pytest.approx([1 / 3, 2 / 3, 1.0])


def test_build_latency_by_arrival_figure_preserves_arrival_order() -> None:
    fig = build_latency_by_arrival_figure(_series_map())

    names = [trace.name for trace in fig.data]
    assert names == ["TTFT", "E2E"]
    assert list(fig.data[0].x) == [0, 1, 2]
    assert list(fig.data[0].y) == [10.0, 5.0, 8.0]
    assert list(fig.data[1].y) == [50.0, 30.0, 40.0]


def test_aggregate_op_families_sums_components_by_phase(tmp_path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    _write_fixture_ledger(str(ledger))

    aggregated = aggregate_op_families(str(ledger))

    prefill = {family: ms for (family, _phase), ms in aggregated.items() if _phase == "prefill"}
    decode = {family: ms for (family, _phase), ms in aggregated.items() if _phase == "decode"}
    assert prefill["attention"] == 15.0
    assert prefill["norm/add"] == 2.0
    assert prefill["moe"] == 23.0
    assert prefill["overhead"] == 1.0
    assert decode["attention"] == 54.0
    assert decode["norm/add"] == 4.0
    assert decode["moe"] == 58.0
    assert decode["overhead"] == 3.0


def test_build_op_family_share_figure_matches_aggregation(tmp_path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    _write_fixture_ledger(str(ledger))

    fig = build_op_family_share_figure(aggregate_op_families(str(ledger)))

    by_name = {trace.name: trace for trace in fig.data}
    assert set(by_name) == {"prefill", "decode"}
    assert list(by_name["prefill"].y) == [
        "attention",
        "moe",
        "norm/add",
        "dense_mlp",
        "comm",
        "overhead",
    ]
    assert list(by_name["prefill"].x) == [15.0, 23.0, 2.0, 0.0, 0.0, 1.0]
    assert list(by_name["decode"].x) == [54.0, 58.0, 4.0, 0.0, 0.0, 3.0]


def test_aggregate_decode_batch_scaling_groups_by_batch_size(tmp_path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    _write_fixture_ledger(str(ledger))

    rows = aggregate_decode_batch_scaling(str(ledger))

    by_batch = {row["batch_size"]: row for row in rows}
    assert set(by_batch) == {1, 2}
    assert by_batch[1]["stage_count"] == 1
    assert by_batch[1]["mean_duration_ms"] == 60.0
    assert by_batch[1]["mean_per_token_ms"] == 60.0
    assert by_batch[2]["stage_count"] == 1
    assert by_batch[2]["mean_per_token_ms"] == 0.5


def test_build_decode_batch_scaling_figure_has_batch_size_trace() -> None:
    rows = [
        {"batch_size": 1, "stage_count": 1, "mean_duration_ms": 60.0, "mean_per_token_ms": 60.0},
        {"batch_size": 2, "stage_count": 1, "mean_duration_ms": 1.0, "mean_per_token_ms": 0.5},
    ]
    fig = build_decode_batch_scaling_figure(rows)

    assert list(fig.data[0].x) == [1, 2]
    assert list(fig.data[0].y) == [60.0, 0.5]


def test_write_summary_plots_writes_all_four_pngs(monkeypatch, tmp_path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    _write_fixture_ledger(str(ledger))
    written = []

    def fake_writer(fig, path):
        assert isinstance(fig, go.Figure)
        written.append(str(path))

    monkeypatch.setattr(summary_plots, "_write_figure", fake_writer)

    paths = write_summary_plots(_series_map(), str(ledger), str(tmp_path / "plots"))

    assert len(paths) == 4
    assert len(written) == 4
    assert all(path.endswith(".png") for path in paths)
    assert any("latency_cdf" in path for path in paths)
    assert any("latency_by_arrival" in path for path in paths)
    assert any("op_family_share" in path for path in paths)
    assert any("decode_batch_scaling" in path for path in paths)


def test_write_summary_plots_skips_ledger_charts_when_ledger_missing(
    monkeypatch, tmp_path
) -> None:
    written = []
    monkeypatch.setattr(
        summary_plots, "_write_figure", lambda fig, path: written.append(str(path))
    )

    paths = write_summary_plots(
        _series_map(), str(tmp_path / "missing.jsonl"), str(tmp_path / "plots")
    )

    assert len(paths) == 2
    assert any("latency_cdf" in path for path in paths)
    assert any("latency_by_arrival" in path for path in paths)


def test_store_summary_plots_method_requires_store_plots(monkeypatch, tmp_path) -> None:
    calls = []
    monkeypatch.setattr(
        summary_plots, "write_summary_plots", lambda *args, **kwargs: calls.append(args)
    )

    store = SimpleNamespace(
        _config=SimpleNamespace(
            store_summary_plots=True,
            store_plots=False,
            store_frontier_stage_batch_ledger=True,
            output_dir=str(tmp_path),
        ),
        _request_metrics_time_distributions=_request_metrics_time_distributions_stub(),
    )
    MetricsStore._store_summary_plots(store, str(tmp_path / "plots"))
    assert calls == []


def test_store_summary_plots_method_calls_module_when_enabled(
    monkeypatch, tmp_path
) -> None:
    calls = []
    monkeypatch.setattr(
        summary_plots, "write_summary_plots", lambda *args, **kwargs: calls.append(args)
    )
    ledger = tmp_path / "frontier_stage_batch_ledger.jsonl"
    _write_fixture_ledger(str(ledger))

    store = SimpleNamespace(
        _config=SimpleNamespace(
            store_summary_plots=True,
            store_plots=True,
            store_frontier_stage_batch_ledger=True,
            output_dir=str(tmp_path),
        ),
        _request_metrics_time_distributions=_request_metrics_time_distributions_stub(),
    )
    MetricsStore._store_summary_plots(store, str(tmp_path / "plots"))

    assert len(calls) == 1
    series_map, ledger_path, plot_dir = calls[0]
    assert set(series_map) == {"ttft", "tpot", "request_e2e_time"}
    assert ledger_path == str(ledger)
    assert plot_dir == str(tmp_path / "plots" / "summary")
