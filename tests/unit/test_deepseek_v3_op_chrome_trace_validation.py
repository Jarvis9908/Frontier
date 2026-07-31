import json
from pathlib import Path

from scripts.deepseek_v3_ssd_gc_experiment import SSD_A, build_command
from scripts.validate_deepseek_v3_op_chrome_trace import (
    validate_op_chrome_trace,
)


def _event(category: str, name: str, args: dict) -> dict:
    return {
        "name": name,
        "cat": category,
        "ph": "X",
        "ts": 1000.0,
        "dur": 100.0,
        "pid": 1,
        "tid": 1,
        "args": args,
    }


def test_experiment_command_enables_op_chrome_trace(tmp_path: Path) -> None:
    command = build_command(
        profile=SSD_A,
        scenario_name="a_native",
        trace=tmp_path / "trace.csv",
        output_root=tmp_path / "outputs",
        seed=1,
        layerwise=True,
        gc_enabled=True,
        num_blocks=64,
        dummy_execution_ms=1.0,
    )

    assert "--metrics_config_enable_chrome_trace" in command
    assert "--metrics_config_enable_op_level_tracing" in command
    assert "--no-metrics_config_enable_chrome_trace" not in command


def test_valid_trace_passes_and_summarizes_categories(tmp_path: Path) -> None:
    path = tmp_path / "op_chrome_trace.json"
    path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    _event(
                        "COMPUTE",
                        "attn_pre_proj",
                        {
                            "request_ids": ["1"],
                            "model_name": "deepseek-v3",
                            "parallel_context": {},
                        },
                    ),
                    _event(
                        "KV_STORE",
                        "kv_tier_store",
                        {
                            "request_ids": ["1"],
                            "store_size_bytes": 4096,
                            "bw_latency_ms": 0.1,
                            "gc_queue_wait_ms": 0.0,
                            "dp_id": 0,
                        },
                    ),
                    _event(
                        "GC",
                        "ssd_gc",
                        {
                            "stall_ms": 1.0,
                            "gc_threshold_bytes": 4096,
                            "write_counter_at_fire": 4096,
                            "io_queue_depth_at_start": 0,
                            "dp_id": 0,
                        },
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )

    report = validate_op_chrome_trace(path, {"COMPUTE", "KV_STORE", "GC"})

    assert report["status"] == "pass"
    assert report["event_count"] == 3
    assert report["category_counts"] == {"COMPUTE": 1, "GC": 1, "KV_STORE": 1}


def test_missing_required_category_fails(tmp_path: Path) -> None:
    path = tmp_path / "op_chrome_trace.json"
    path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    _event(
                        "COMPUTE",
                        "attn_pre_proj",
                        {
                            "request_ids": ["1"],
                            "model_name": "deepseek-v3",
                            "parallel_context": {},
                        },
                    )
                ]
            }
        ),
        encoding="utf-8",
    )

    report = validate_op_chrome_trace(path, {"COMPUTE", "KV_LOAD"})

    assert report["status"] == "fail"
    assert "required category has no events: KV_LOAD" in report["errors"]


def test_invalid_duration_and_missing_kv_metadata_fail(tmp_path: Path) -> None:
    path = tmp_path / "op_chrome_trace.json"
    event = _event("KV_LOAD", "kv_tier_load", {"request_ids": ["1"]})
    event["dur"] = 0
    path.write_text(json.dumps({"traceEvents": [event]}), encoding="utf-8")

    report = validate_op_chrome_trace(path, {"KV_LOAD"})

    assert report["status"] == "fail"
    assert any(".dur must be finite and > 0" in error for error in report["errors"])
    assert any("missing args:" in error for error in report["errors"])
