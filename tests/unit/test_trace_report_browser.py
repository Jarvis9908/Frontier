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
from trace_sample_data import sample_records

JSDOM_DIR = Path(__file__).resolve().parents[1] / "jsdom"
VERIFY_SCRIPT = JSDOM_DIR / "verify_report.js"

NODE = shutil.which("node")
HAS_JSDOM = NODE is not None and (JSDOM_DIR / "node_modules" / "jsdom").is_dir()

needs_jsdom = pytest.mark.skipif(
    not HAS_JSDOM,
    reason="Node.js/jsdom unavailable; run 'npm install' in tests/jsdom",
)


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
    trace_path = _write_trace(tmp_path, sample_records())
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
    trace_path = _write_trace(tmp_path, sample_records())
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
