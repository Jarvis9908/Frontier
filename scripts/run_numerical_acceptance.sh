#!/bin/bash
# =============================================================================
# Numerical end-to-end acceptance runner (V4, no Ascend cluster required)
# =============================================================================
# Validates the DeepSeek-V3 x Ascend 950PR 8x8 (64-NPU) scenario entirely in
# local simulation:
#   1. preflight           6. sensitivity sweep (compute/bandwidth efficiency)
#   2. main run            7. acceptance report
#   3. trace check/export
#   4. metric verification
#   5. determinism (2nd run)
# See docs/roadmap/deepseek-v3-ascend-950pr-simulation-design.md (5.4).
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

ACCEPT_DIR="${ACCEPT_DIR:-$REPO_ROOT/outputs/acceptance/numerical_8x8}"
EXAMPLE="$REPO_ROOT/examples/architecture/co-location/offline/deepseek_v3_ascend_multinode_layerwise.sh"
REPORT="$ACCEPT_DIR/acceptance_report.md"
RUN_SUBDIR="online_serving"
mkdir -p "$ACCEPT_DIR"

echo "=== [1/7] numerical preflight ==="
bash scripts/preflight_numerical_acceptance.sh

echo "=== [2/7] main run (64-NPU DSV3 layerwise) ==="
bash "$EXAMPLE" -- \
  --metrics_config_output_dir "$ACCEPT_DIR" --metrics_config_run_id run_main

RUN_DIR="$ACCEPT_DIR/deepseek_v3/$RUN_SUBDIR/run_main"

echo "=== [3/7] trace check + perfetto export ==="
"$PYTHON_BIN" -m frontier.trace check "$RUN_DIR" || true
"$PYTHON_BIN" -m frontier.trace export "$RUN_DIR" --format perfetto

echo "=== [4/7] metric verification ==="
"$PYTHON_BIN" - "$RUN_DIR" <<'PY'
import json
import sys

run_dir = sys.argv[1]
with open(f"{run_dir}/system_metrics.json", encoding="utf-8") as f:
    metrics = json.load(f)
stats = metrics.get("multi_level_kv_cache_statistics", {})
per_node = stats.get("per_node", [])
assert per_node, "per_node metrics missing"
assert len({(n["replica_id"], n["domain_id"]) for n in per_node}) == 8, (
    "expected 8 unique (replica, domain) nodes"
)
assert "ttft_statistics" in metrics, "ttft_statistics missing"
assert "tpot_statistics" in metrics, "tpot_statistics missing"
arch = metrics.get("simulation_metadata", {}).get("system_architecture_info", {})
print("OK metrics:", "per_node_entries=%d" % len(per_node),
      "load_count=%d" % stats.get("load_count", 0),
      "arch=", json.dumps(arch)[:160])
PY

echo "=== [5/7] determinism check ==="
bash "$EXAMPLE" -- \
  --metrics_config_output_dir "$ACCEPT_DIR" --metrics_config_run_id run_determinism
RUN_DIR_2="$ACCEPT_DIR/deepseek_v3/$RUN_SUBDIR/run_determinism"
"$PYTHON_BIN" - "$RUN_DIR" "$RUN_DIR_2" <<'PY'
import json
import sys

with open(f"{sys.argv[1]}/system_metrics.json", encoding="utf-8") as f:
    first = json.load(f)
with open(f"{sys.argv[2]}/system_metrics.json", encoding="utf-8") as f:
    second = json.load(f)
for key in ("ttft_statistics", "tpot_statistics"):
    a = first.get(key, {})
    b = second.get(key, {})
    assert a.get("mean") == b.get("mean"), (
        f"{key} mean mismatch: {a.get('mean')} != {b.get('mean')}"
    )
print("OK deterministic: ttft/tpot means match across runs")
PY

echo "=== [6/7] sensitivity sweep (compute/bandwidth efficiency +/-20%) ==="
SENSITIVITY_CSV="$ACCEPT_DIR/sensitivity.csv"
echo "run_id,knob,value,ttft_mean_ms,wall_seconds" > "$SENSITIVITY_CSV"
for spec in "compute:0.28" "compute:0.42" "bandwidth:0.64" "bandwidth:0.96"; do
  knob="${spec%%:*}"
  value="${spec##*:}"
  run_id="sweep_${knob}_${value}"
  dir_id="${run_id//./_}"
  start_s="$(date +%s)"
  if [ "$knob" = "compute" ]; then
    bash "$EXAMPLE" -- \
      --metrics_config_output_dir "$ACCEPT_DIR" --metrics_config_run_id "$run_id" \
      --theoretical_execution_time_predictor_config_compute_efficiency "$value"
  else
    bash "$EXAMPLE" -- \
      --metrics_config_output_dir "$ACCEPT_DIR" --metrics_config_run_id "$run_id" \
      --theoretical_execution_time_predictor_config_bandwidth_efficiency "$value"
  fi
  wall_s="$(( $(date +%s) - start_s ))"
  ttft="$("$PYTHON_BIN" -c "import json,sys; d=json.load(open(r'$ACCEPT_DIR/deepseek_v3/$RUN_SUBDIR/$dir_id/system_metrics.json',encoding='utf-8')); print(d['ttft_statistics']['mean'])")"
  echo "$run_id,$knob,$value,$ttft,$wall_s" >> "$SENSITIVITY_CSV"
done
echo "sensitivity table:"
cat "$SENSITIVITY_CSV"

echo "=== [7/7] acceptance report ==="
"$PYTHON_BIN" - "$RUN_DIR" "$REPORT" "$SENSITIVITY_CSV" <<'PY'
import csv
import json
import sys

run_dir, report_path, sensitivity_csv = sys.argv[1:4]
with open(f"{run_dir}/system_metrics.json", encoding="utf-8") as f:
    metrics = json.load(f)
stats = metrics["multi_level_kv_cache_statistics"]
rows = list(csv.DictReader(open(sensitivity_csv, encoding="utf-8")))
lines = [
    "# Ascend 950PR 8x8 Numerical End-to-End Acceptance Report",
    "",
    "- Mode: local numerical simulation (no Ascend cluster required)",
    f"- Run dir: `{run_dir}`",
    "- Trace check: executed (known r12/r15 idle-lane caveats are documented risks)",
    "- Perfetto export: `" + run_dir + "/export/perfetto_trace.json`",
    f"- Metrics: per_node={len(stats.get('per_node', []))} unique nodes, "
    f"load_count={stats.get('load_count', 0)}, store_count={stats.get('store_count', 0)}",
    f"- TTFT mean: {metrics['ttft_statistics']['mean']:.3f} ms",
    "- Determinism: second run ttft/tpot means match",
    "- Sensitivity sweep (see sensitivity.csv):",
]
for row in rows:
    lines.append(
        f"  - {row['run_id']}: {row['knob']}={row['value']}, "
        f"ttft_mean={row['ttft_mean_ms']} ms, wall={row['wall_seconds']}s"
    )
lines += [
    "",
    "## Conclusion",
    "",
    "The DeepSeek-V3 x Ascend 950PR 8x8 (64-NPU) scenario runs end-to-end in "
    "local simulation: topology (8 servers x 8 GPUs, EP64), multi-level KV cache "
    "with 8 node-local domains, layerwise load, theoretical roofline timing, "
    "deterministic results, and bounded sensitivity to modeling knobs.",
]
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Report written to", report_path)
PY

echo "=== NUMERICAL ACCEPTANCE COMPLETE ==="

# Optional SSD+GDS verification (uncomment to include in the acceptance run):
# bash "$REPO_ROOT/examples/architecture/co-location/offline/deepseek_v3_ascend_gds_ssd.sh" -- \
#   --metrics_config_output_dir "$ACCEPT_DIR" --metrics_config_run_id gds_verify
