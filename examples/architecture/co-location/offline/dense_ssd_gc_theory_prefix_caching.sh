#!/bin/bash
# =============================================================================
# Co-location (Monolithic) Mode - SSD GC Theory Parameter Source (M4)
# =============================================================================
# Demonstrates the theory-derived SSD GC mode
# (docs/roadmap/ssd-gc-theory-mode-design.md):
#
#   - gc_parameter_source=theory derives threshold, stall base and
#     degraded ratio from SSD capacity + theoretical peak bandwidth;
#   - default trigger is 'occupancy': the SSD cache region is shrunk to 3
#     blocks so the prefix-cache fixture fills it and GC fires when the
#     high watermark is crossed;
#   - a GC-off control run is executed for comparison and the theory audit
#     (derived intermediates + expected/observed GC count) is printed.
#
# Verification:
#   python -m frontier.trace check  <run_dir>
#   python -m frontier.trace export <run_dir> --format perfetto
#   # open ui.perfetto.dev with <run_dir>/export/perfetto_trace.json and
#   # look for cat=gc "ssd_gc" spans carrying theory_* attrs.
#
# Theory-only: all gc_* values are derived from the assumptions below, not
# from hardware measurements. Outputs must not be quoted as device p99.
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-2-tiny}"
SIMULATION_MODE="${SIMULATION_MODE:-online}"
SYS_ARCH="${SYS_ARCH:-co-location}"
CC_BACKEND="${CC_BACKEND:-analytical}"
NUM_REPLICAS="${NUM_REPLICAS:-1}"
ATTN_TP="${ATTN_TP:-1}"
PP="${PP:-1}"
DP="${DP:-1}"
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/prefix_cache_eviction_trace.csv}"
MAX_TOKENS="${MAX_TOKENS:-64}"
ENABLE_DUMMY_MODE="${ENABLE_DUMMY_MODE:-true}"
DUMMY_EXEC_TIME_MS="${DUMMY_EXEC_TIME_MS:-5.0}"
DECODE_CUDA_GRAPH_MODE="${DECODE_CUDA_GRAPH_MODE:-none}"
MAX_TOKENS_IN_BATCH="${MAX_TOKENS_IN_BATCH:-64}"
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-0}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
NUM_BLOCKS="${NUM_BLOCKS:-3}"
CPU_CAPACITY_GB="${CPU_CAPACITY_GB:-0.0}"
# 3 blocks x 512 B/block for Llama-2-tiny = 0.000001430511474609375 GiB.
# Override when using another model or when SSD_CAPACITY_GB is set explicitly.
SSD_CAPACITY_GB="${SSD_CAPACITY_GB:-0.000001430511474609375}"
ENABLE_LAYERWISE_LOAD="${ENABLE_LAYERWISE_LOAD:-true}"
ENABLE_SSD_GC="${ENABLE_SSD_GC:-true}"
GC_PARAMETER_SOURCE="${GC_PARAMETER_SOURCE:-theory}"
GC_TRIGGER_MODE="${GC_TRIGGER_MODE:-occupancy}"
GC_THEORY_FILL_RATIO="${GC_THEORY_FILL_RATIO:-0.8}"
GC_THEORY_GC_BANDWIDTH_FRACTION="${GC_THEORY_GC_BANDWIDTH_FRACTION:-0.35}"
GC_THEORY_PASS_BUDGET_MIB="${GC_THEORY_PASS_BUDGET_MIB:-64.0}"
GC_OCCUPANCY_HIGH="${GC_OCCUPANCY_HIGH:-0.6}"
GC_OCCUPANCY_LOW="${GC_OCCUPANCY_LOW:-0.2}"
GC_STALL_MODE="${GC_STALL_MODE:-structured_jitter}"
GC_LOG_SIGMA="${GC_LOG_SIGMA:-1e-6}"
GC_SERVICE_POLICY="${GC_SERVICE_POLICY:-degraded_bandwidth}"
GC_RANDOM_SEED="${GC_RANDOM_SEED:-1}"
ENABLE_STRUCTURED_TRACE="${ENABLE_STRUCTURED_TRACE:-true}"
ENABLE_TRACE_CHECK="${ENABLE_TRACE_CHECK:-true}"
METRICS_OUTPUT_DIR="${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/examples/co-location/offline}"
RUN_ID_PREFIX="${RUN_ID_PREFIX:-dense_ssd_gc_theory_prefix_caching}"

require_bool() {
  local name="$1"
  local value="$2"
  if [ "$value" != "true" ] && [ "$value" != "false" ]; then
    echo "ERROR: $name must be true or false; got $value" >&2
    exit 2
  fi
}

require_bool "ENABLE_DUMMY_MODE" "$ENABLE_DUMMY_MODE"
require_bool "ENABLE_LAYERWISE_LOAD" "$ENABLE_LAYERWISE_LOAD"
require_bool "ENABLE_SSD_GC" "$ENABLE_SSD_GC"
require_bool "ENABLE_STRUCTURED_TRACE" "$ENABLE_STRUCTURED_TRACE"
require_bool "ENABLE_TRACE_CHECK" "$ENABLE_TRACE_CHECK"

if [ ! -f "$TRACE_FILE" ]; then
  echo "ERROR: TRACE_FILE does not exist: $TRACE_FILE" >&2
  exit 2
fi

CMD=()
build_cmd() {
  local run_id="$1"
  local enable_gc="$2"
  CMD=(
    "$PYTHON_BIN" -m frontier.main
    --simulation_mode "$SIMULATION_MODE"
    --sys_arch "$SYS_ARCH"
    --cc_backend_config_type "$CC_BACKEND"
    --cluster_config_num_replicas "$NUM_REPLICAS"
    --cluster_scheduler_config_type round_robin
    --replica_config_device a100
    --replica_config_model_name "$MODEL_NAME"
    --replica_config_attn_tensor_parallel_size "$ATTN_TP"
    --replica_config_num_pipeline_stages "$PP"
    --replica_config_attn_data_parallel_size "$DP"
    --replica_scheduler_config_type "$REPLICA_SCHEDULER"
    --decode_cuda_graph_mode "$DECODE_CUDA_GRAPH_MODE"
    --vllm_v1_scheduler_config_block_size "$BLOCK_SIZE"
    --vllm_v1_scheduler_config_num_blocks "$NUM_BLOCKS"
    --vllm_v1_scheduler_config_max_tokens_in_batch "$MAX_TOKENS_IN_BATCH"
    --vllm_v1_scheduler_config_long_prefill_token_threshold "$LONG_PREFILL_TOKEN_THRESHOLD"
    --vllm_v1_scheduler_config_enable_prefix_caching
    --request_generator_config_type trace_replay
    --trace_request_generator_config_trace_file "$TRACE_FILE"
    --trace_request_generator_config_max_tokens "$MAX_TOKENS"
    --multi_level_cache_config_type analytical
    --analytical_multi_level_cache_config_cpu_capacity_gb "$CPU_CAPACITY_GB"
    --analytical_multi_level_cache_config_ssd_capacity_gb "$SSD_CAPACITY_GB"
    --metrics_config_output_dir "$METRICS_OUTPUT_DIR"
    --metrics_config_run_id "$run_id"
    --metrics_config_write_metrics
    --metrics_config_store_request_metrics
    --no-metrics_config_store_plots
    --no-metrics_config_enable_chrome_trace
    --no-metrics_config_write_json_trace
  )
  if [ "$ENABLE_LAYERWISE_LOAD" = "true" ]; then
    CMD+=(--analytical_multi_level_cache_config_enable_layerwise_load)
  fi
  if [ "$enable_gc" = "true" ]; then
    CMD+=(
      --analytical_multi_level_cache_config_enable_ssd_gc
      --analytical_multi_level_cache_config_gc_parameter_source "$GC_PARAMETER_SOURCE"
      --analytical_multi_level_cache_config_gc_trigger_mode "$GC_TRIGGER_MODE"
      --analytical_multi_level_cache_config_gc_theory_fill_ratio "$GC_THEORY_FILL_RATIO"
      --analytical_multi_level_cache_config_gc_theory_gc_bandwidth_fraction "$GC_THEORY_GC_BANDWIDTH_FRACTION"
      --analytical_multi_level_cache_config_gc_theory_pass_budget_mib "$GC_THEORY_PASS_BUDGET_MIB"
      --analytical_multi_level_cache_config_gc_occupancy_high_watermark "$GC_OCCUPANCY_HIGH"
      --analytical_multi_level_cache_config_gc_occupancy_low_watermark "$GC_OCCUPANCY_LOW"
      --analytical_multi_level_cache_config_gc_stall_mode "$GC_STALL_MODE"
      --analytical_multi_level_cache_config_gc_lognormal_sigma "$GC_LOG_SIGMA"
      --analytical_multi_level_cache_config_gc_service_policy "$GC_SERVICE_POLICY"
      --analytical_multi_level_cache_config_gc_random_seed "$GC_RANDOM_SEED"
    )
  fi
  if [ "$ENABLE_DUMMY_MODE" = "true" ]; then
    CMD+=(
      --random_forrest_execution_time_predictor_config_enable_dummy_mode
      --random_forrest_execution_time_predictor_config_dummy_execution_time_ms "$DUMMY_EXEC_TIME_MS"
    )
  fi
  if [ "$ENABLE_STRUCTURED_TRACE" = "true" ]; then
    CMD+=(--metrics_config_enable_structured_trace)
  fi
  if [ "$ENABLE_TRACE_CHECK" = "true" ]; then
    CMD+=(
      --metrics_config_enable_structured_trace_check
      --metrics_config_structured_trace_check_fail_on_error
    )
  fi
}

run_case() {
  local enable_gc="$1"
  local run_id="${RUN_ID_PREFIX}_gc_${enable_gc}"
  echo "============================================"
  echo "Running theory-mode case: GC=${enable_gc}"
  echo "  source=${GC_PARAMETER_SOURCE} trigger=${GC_TRIGGER_MODE}"
  echo "  fill=${GC_THEORY_FILL_RATIO} c=${GC_THEORY_GC_BANDWIDTH_FRACTION}"
  echo "  B_gc=${GC_THEORY_PASS_BUDGET_MIB}MiB high=${GC_OCCUPANCY_HIGH} low=${GC_OCCUPANCY_LOW}"
  echo "============================================"
  build_cmd "$run_id" "$enable_gc"
  "${CMD[@]}"
}

run_case "true"
if [ "$ENABLE_SSD_GC" = "true" ]; then
  run_case "false"
fi

echo ""
echo "Theory audit (GC-on run):"
"$PYTHON_BIN" - "$REPO_ROOT" "$RUN_ID_PREFIX" <<'PY'
import json
import os
import sys

repo_root, prefix = sys.argv[1], sys.argv[2]
run_dir = None
for model_dir in os.listdir(os.path.join(repo_root, "outputs", "examples", "co-location", "offline")):
    workload_dir = os.path.join(
        repo_root, "outputs", "examples", "co-location", "offline",
        model_dir, "online_serving"
    )
    if not os.path.isdir(workload_dir):
        continue
    candidate = os.path.join(workload_dir, f"{prefix}_gc_true")
    if os.path.isdir(candidate):
        run_dir = candidate
        break
if run_dir is None:
    sys.exit("GC-on run dir not found")

with open(os.path.join(run_dir, "system_metrics.json"), encoding="utf-8") as handle:
    metrics = json.load(handle)
stats_block = metrics.get("multi_level_kv_cache_statistics", {})
audit = stats_block.get("ssd_gc_audit", [{}])[0]
gc_stats = stats_block.get("ssd_gc", {})
print(json.dumps(
    {
        "ssd_gc_count": gc_stats.get("ssd_gc_count"),
        "ssd_gc_stall_total_ms": gc_stats.get("ssd_gc_stall_total_ms"),
        "theory_audit": audit,
    },
    indent=2,
    ensure_ascii=False,
))
if audit.get("gc_parameter_source") != "theory":
    sys.exit("ERROR: theory audit missing")
print("theory-mode audit OK")
print(f"run dir: {run_dir}")
PY

cat <<EOF
============================================
Next steps:
  python -m frontier.trace check  <run_dir>
  python -m frontier.trace export <run_dir> --format perfetto
  # open ui.perfetto.dev with <run_dir>/export/perfetto_trace.json
EOF
