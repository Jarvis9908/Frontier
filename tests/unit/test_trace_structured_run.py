"""End-to-end test: a dummy simulation with structured trace enabled."""

from __future__ import annotations

import os
import sys
import json
from collections import Counter

import pytest

from frontier.config import SimulationConfig


def _build_config(
    tmp_path,
    run_id: str,
    enable: bool,
    check: bool = False,
    fail_on_error: bool = False,
):
    args = [
        "frontier",
        "--simulation_mode", "offline",
        "--sys_arch", "co-location",
        "--cc_backend_config_type", "analytical",
        "--cluster_config_num_replicas", "1",
        "--replica_config_device", "a100",
        "--replica_config_model_name", "meta-llama/Llama-2-7b-hf",
        "--replica_config_attn_tensor_parallel_size", "1",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_config_attn_data_parallel_size", "1",
        "--replica_scheduler_config_type", "vllm_v1",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--vllm_v1_scheduler_config_long_prefill_token_threshold", "64",
        "--decode_cuda_graph_mode", "none",
        "--request_generator_config_type", "synthetic",
        "--synthetic_request_generator_config_num_requests", "2",
        "--length_generator_config_type", "fixed",
        "--fixed_request_length_generator_config_prefill_tokens", "8",
        "--fixed_request_length_generator_config_decode_tokens", "4",
        "--interval_generator_config_type", "poisson",
        "--poisson_request_interval_generator_config_qps", "1.0",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms", "1.0",
        "--metrics_config_output_dir", str(tmp_path),
        "--metrics_config_run_id", run_id,
        "--metrics_config_write_metrics",
        "--metrics_config_store_request_metrics",
        "--no-metrics_config_store_plots",
        "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--no-metrics_config_store_frontier_stage_batch_ledger",
    ]
    if enable:
        args.append("--metrics_config_enable_structured_trace")
    if check:
        args.append("--metrics_config_enable_structured_trace_check")
    if fail_on_error:
        args.append("--metrics_config_structured_trace_check_fail_on_error")
    return args


def _run_simulation(
    monkeypatch,
    tmp_path,
    run_id: str,
    enable: bool,
    check: bool = False,
    fail_on_error: bool = False,
):
    from frontier.simulator import Simulator

    args = _build_config(
        tmp_path, run_id, enable, check=check, fail_on_error=fail_on_error
    )
    monkeypatch.setattr(sys, "argv", args)
    config = SimulationConfig.create_from_cli_args()
    simulator = Simulator(config)
    simulator.run()
    return config


def _load_trace(path: str):
    from frontier.trace.io import iter_trace_records

    return list(iter_trace_records(path))


def test_structured_trace_enabled_produces_valid_file(monkeypatch, tmp_path):
    config = _run_simulation(monkeypatch, tmp_path, "trace_on", enable=True)
    trace_path = os.path.join(
        config.metrics_config.output_dir, "frontier_trace.jsonl"
    )
    assert os.path.isfile(trace_path), f"missing trace file: {trace_path}"

    records = _load_trace(trace_path)
    assert records, "trace file is empty"
    assert records[0]["type"] == "meta"
    assert records[0]["version"] == 1

    spans = [r["span"] for r in records if r["type"] == "span"]
    events = [r["event"] for r in records if r["type"] == "event"]
    kinds = Counter(s["kind"] for s in spans)

    assert kinds["REQUEST"] == 2
    assert kinds["STAGE"] > 0
    assert kinds["OP"] > 0 or kinds["COMM"] > 0
    assert events, "no DES events recorded"

    # Every OP/COMM span must reference an existing STAGE parent.
    stage_ids = {s["span_id"] for s in spans if s["kind"] == "STAGE"}
    op_spans = [s for s in spans if s["kind"] in ("OP", "COMM")]
    assert op_spans
    for span in op_spans:
        assert span["parent_span_id"] in stage_ids, (
            f"op span {span['span_id']} has missing parent "
            f"{span['parent_span_id']}"
        )

    # REQUEST spans must carry lifecycle attrs.
    request_spans = [s for s in spans if s["kind"] == "REQUEST"]
    for span in request_spans:
        assert span["attrs"]["num_prefill_tokens"] == 8
        assert span["attrs"]["num_decode_tokens"] == 4
        assert span["attrs"]["completed_at"] > span["ts"]

    # Event causality: producers exist; produced ids exist.
    event_ids = {e["event_id"] for e in events}
    for event in events:
        producer = event.get("producer_event_id")
        if producer is not None:
            assert producer in event_ids
        for child_id in event.get("produced_event_ids") or []:
            assert child_id in event_ids


def test_structured_trace_disabled_writes_nothing(monkeypatch, tmp_path):
    config = _run_simulation(monkeypatch, tmp_path, "trace_off", enable=False)
    trace_path = os.path.join(
        config.metrics_config.output_dir, "frontier_trace.jsonl"
    )
    assert not os.path.exists(trace_path)


def test_structured_trace_auto_check_writes_report(monkeypatch, tmp_path):
    config = _run_simulation(
        monkeypatch, tmp_path, "trace_check", enable=True, check=True
    )
    check_path = os.path.join(
        config.metrics_config.output_dir, "trace_checks.json"
    )
    assert os.path.isfile(check_path), f"missing check report: {check_path}"
    with open(check_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["failed"] == []
    statuses = {result["id"]: result["status"] for result in payload["results"]}
    # r15 must have compared against system_metrics.json and passed.
    assert statuses["r15"] == "PASS"


def test_structured_trace_auto_check_fail_on_error_healthy(monkeypatch, tmp_path):
    config = _run_simulation(
        monkeypatch,
        tmp_path,
        "trace_check_strict",
        enable=True,
        check=True,
        fail_on_error=True,
    )
    check_path = os.path.join(
        config.metrics_config.output_dir, "trace_checks.json"
    )
    assert os.path.isfile(check_path)


def test_structured_trace_auto_check_fail_on_error_raises(monkeypatch, tmp_path):
    def fake_run_checks(conn, run_dir=None, rules=None, skip_rules=None, strict=False):
        return [
            {
                "id": "r3",
                "level": "error",
                "name": "parent_exists",
                "status": "FAIL",
                "count": 1,
                "violations": [{"location": "op:x", "message": "missing parent"}],
            }
        ]

    monkeypatch.setattr("frontier.trace.check.run_checks", fake_run_checks)
    with pytest.raises(RuntimeError, match="Structured trace check failed"):
        _run_simulation(
            monkeypatch,
            tmp_path,
            "trace_check_fail",
            enable=True,
            check=True,
            fail_on_error=True,
        )


def test_structured_trace_export_csv(monkeypatch, tmp_path):
    from frontier.trace.export import export_run

    config = _run_simulation(monkeypatch, tmp_path, "trace_export", enable=True)
    output_dir = tmp_path / "export_out"
    written = export_run(
        config.metrics_config.output_dir,
        formats=("csv",),
        output_dir=str(output_dir),
    )
    assert os.path.isfile(written["csv_spans"])
    assert os.path.isfile(written["csv_events"])
    with open(written["csv_spans"], encoding="utf-8") as handle:
        span_lines = handle.readlines()
    assert len(span_lines) >= 2  # header + at least one span
    with open(written["csv_events"], encoding="utf-8") as handle:
        event_lines = handle.readlines()
    assert len(event_lines) >= 2  # header + at least one event
