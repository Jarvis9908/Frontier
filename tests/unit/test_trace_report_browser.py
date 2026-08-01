"""jsdom-based headless smoke tests for the self-contained HTML report.

These tests require Node.js and the jsdom dev dependency:

    cd tests/jsdom && npm install

They are skipped automatically when either is unavailable. jsdom does not
render pixels: Canvas drawing is stubbed, so this covers JS logic and DOM
behavior (tabs, tables, playback, filters), not visual quality.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from frontier.trace.report import build_report
from frontier.trace.schema import EventRecord, SpanRecord

JSDOM_DIR = Path(__file__).resolve().parents[1] / "jsdom"
VERIFY_SCRIPT = JSDOM_DIR / "verify_report.js"

NODE = shutil.which("node")
HAS_JSDOM = NODE is not None and (JSDOM_DIR / "node_modules" / "jsdom").is_dir()

needs_jsdom = pytest.mark.skipif(
    not HAS_JSDOM,
    reason="Node.js/jsdom unavailable; run 'npm install' in tests/jsdom",
)


def _sample_records():
    """A small but structured trace: 4 requests, prefill/decode stages,
    ops, a TRANSFER span, and 220 causally-chained DES events."""
    records = [
        {
            "type": "meta",
            "version": 1,
            "simulation_info": {
                "sys_arch": "co-location",
                "simulation_mode": "offline",
                "clusters": ["MONOLITHIC"],
            },
        }
    ]
    for req in range(4):
        base_ms = req * 20.0
        request = SpanRecord(
            span_id=f"req:{req}",
            kind="REQUEST",
            name=f"request:{req}",
            ts=base_ms / 1000.0,
            dur_ms=500.0,
            request_ids=[str(req)],
            attrs={
                "ttft_ms": 50.0 + req * 5.0,
                "tpot_ms": 3.0 + req,
                "num_prefill_tokens": 64,
                "num_decode_tokens": 8,
                "completed_at": (base_ms + 500.0) / 1000.0,
                "preemption_count": 0,
            },
        )
        records.append(request.to_dict())

        stage_specs = [
            ("prefill", 0.0, 300.0, 64),
            ("decode", 350.0, 100.0, 1),
        ]
        for stage_seq, (tag, stage_offset, stage_dur, tokens) in enumerate(stage_specs):
            stage = SpanRecord(
                span_id=f"stage:MONOLITHIC:0:{req}:{stage_seq}",
                kind="STAGE",
                name=f"stage:{stage_seq}",
                ts=(base_ms + stage_offset) / 1000.0,
                dur_ms=stage_dur,
                cluster="MONOLITHIC",
                replica_id=0,
                stage_id=stage_seq,
                batch_id=req,
                request_ids=[str(req)],
                attrs={"model_time_ms": stage_dur, "num_tokens": tokens},
            )
            records.append(stage.to_dict())
            cursor = base_ms + stage_offset
            for op_seq, op_name in enumerate(
                ("attn_pre_proj", "attn_prefill", "mlp_up_proj", "mlp_down_proj")
            ):
                op = SpanRecord(
                    span_id=f"op:MONOLITHIC:0:{req}:{stage_seq}:{op_seq}",
                    kind="OP",
                    name=op_name,
                    ts=(cursor + op_seq * 50.0) / 1000.0,
                    dur_ms=50.0,
                    parent_span_id=stage.span_id,
                    cluster="MONOLITHIC",
                    replica_id=0,
                    stage_id=stage_seq,
                    layer_id=op_seq,
                    batch_id=req,
                    request_ids=[str(req)],
                    attrs={
                        "op_type": "COMPUTE",
                        "num_tokens": [tokens],
                        "tensor_shape": {"input": [tokens, 4096]},
                    },
                )
                records.append(op.to_dict())

    records.append(
        SpanRecord(
            span_id="transfer:MONOLITHIC:0:0",
            kind="TRANSFER",
            name="kv_cache_transfer",
            ts=0.32,
            dur_ms=5.0,
            cluster="MONOLITHIC",
            replica_id=0,
            batch_id=0,
            request_ids=["0"],
            attrs={"kv_cache_size_bytes": 12345},
        ).to_dict()
    )

    for i in range(1, 221):
        event = EventRecord(
            event_id=i,
            time=i * 0.001,
            event_type=(
                "RequestArrivalEvent",
                "GlobalScheduleEvent",
                "ReplicaScheduleEvent",
                "BatchStageArrivalEvent",
                "BatchStageEndEvent",
            )[i % 5],
            producer_event_id=i - 1 if i > 1 else None,
            produced_event_ids=[i + 1] if i < 220 else None,
            handle_duration_ms=0.01,
            attrs={"request_id": i % 4},
        )
        records.append(event.to_dict())
    return records


def _write_trace(tmp_path, records) -> str:
    path = tmp_path / "frontier_trace.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return str(path)


def _inline_app_js(html: str) -> str:
    blocks = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, re.S)
    return blocks[-1]


@needs_jsdom
def test_report_inline_js_syntax(tmp_path):
    trace_path = _write_trace(tmp_path, _sample_records())
    report_path = build_report(trace_path, output_path=str(tmp_path / "report.html"))
    with open(report_path, encoding="utf-8") as handle:
        html = handle.read()
    js_path = tmp_path / "report_app.js"
    js_path.write_text(_inline_app_js(html), encoding="utf-8")

    result = subprocess.run(
        [NODE, "--check", str(js_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"JS syntax error:\n{result.stdout}\n{result.stderr}"


@needs_jsdom
def test_report_html_jsdom_smoke(tmp_path):
    trace_path = _write_trace(tmp_path, _sample_records())
    report_path = build_report(trace_path, output_path=str(tmp_path / "report.html"))

    result = subprocess.run(
        [NODE, str(VERIFY_SCRIPT), report_path],
        cwd=str(JSDOM_DIR),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, (
        f"jsdom smoke test failed:\n{result.stdout}\n{result.stderr}"
    )
    assert "DONE" in result.stdout
