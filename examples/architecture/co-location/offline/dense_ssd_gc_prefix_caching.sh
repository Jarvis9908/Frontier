#!/bin/bash
# =============================================================================
# Co-location (Monolithic) Mode - SSD GC Long-Tail Latency Recipe
# =============================================================================
# Demonstrates SSD garbage-collection long-tail latency on top of the
# multi-level KV cache: with ENABLE_SSD_GC=true the periodic trigger is
# aligned so a GC pass at t=200s overlaps the third request's SSD below-hit
# load, delaying its TTFT by ~GC_STALL_MS.
#
# The trace requests arrive at t=0/100/200s (online mode). CPU capacity is
# sized to ~2 blocks so request 1's copies are evicted from CPU and request 3
# resolves to an SSD hit. SSD-only tier (cpu_capacity_gb=0) is a pre-existing
# deadlock in this branch and is intentionally avoided here.
#
# Verification:
#   python -m frontier.trace check  <run_dir>
#   python -m frontier.trace export <run_dir> --format perfetto
#   # open ui.perfetto.dev with <run_dir>/export/perfetto_trace.json
#   # look for cat=gc "ssd_gc" spans and kv_cache_load spans that extend
#   # past the GC window (gc_blocked=true, gc_wait_ms>0).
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
CPU_CAPACITY_GB="${CPU_CAPACITY_GB:-0.0000005}"
SSD_CAPACITY_GB="${SSD_CAPACITY_GB:-8.0}"
ENABLE_LAYERWISE_LOAD="${ENABLE_LAYERWISE_LOAD:-true}"
ENABLE_SSD_GC="${ENABLE_SSD_GC:-true}"
GC_TRIGGER_MODE="${GC_TRIGGER_MODE:-periodic}"
GC_INTERVAL_SEC="${GC_INTERVAL_SEC:-100.0}"
GC_PHASE_OFFSET="${GC_PHASE_OFFSET:-0.0}"
GC_SERVICE_POLICY="${GC_SERVICE_POLICY:-full_block}"
GC_STALL_MODE="${GC_STALL_MODE:-lognormal}"
GC_STALL_MS="${GC_STALL_MS:-100.0}"
GC_RANDOM_SEED="${GC_RANDOM_SEED:-1}"
ENABLE_STRUCTURED_TRACE="${ENABLE_STRUCTURED_TRACE:-true}"
ENABLE_TRACE_CHECK="${ENABLE_TRACE_CHECK:-true}"
METRICS_OUTPUT_DIR="${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/examples/co-location/offline}"
RUN_ID="${RUN_ID:-dense_ssd_gc_prefix_caching}"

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

GC_LOG_MU="$("$PYTHON_BIN" -c "import math; print(math.log($GC_STALL_MS))")"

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
  --metrics_config_run_id "$RUN_ID"
  --metrics_config_write_metrics
  --metrics_config_store_request_metrics
  --no-metrics_config_store_plots
  --no-metrics_config_enable_chrome_trace
  --no-metrics_config_write_json_trace
)

if [ "$ENABLE_LAYERWISE_LOAD" = "true" ]; then
  CMD+=(--analytical_multi_level_cache_config_enable_layerwise_load)
fi

if [ "$ENABLE_SSD_GC" = "true" ]; then
  CMD+=(
    --analytical_multi_level_cache_config_enable_ssd_gc
    --analytical_multi_level_cache_config_gc_trigger_mode "$GC_TRIGGER_MODE"
    --analytical_multi_level_cache_config_gc_interval_sec "$GC_INTERVAL_SEC"
    --analytical_multi_level_cache_config_gc_phase_offset "$GC_PHASE_OFFSET"
    --analytical_multi_level_cache_config_gc_service_policy "$GC_SERVICE_POLICY"
    --analytical_multi_level_cache_config_gc_stall_mode "$GC_STALL_MODE"
    --analytical_multi_level_cache_config_gc_lognormal_mu "$GC_LOG_MU"
    --analytical_multi_level_cache_config_gc_lognormal_sigma 1e-6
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

if [ "$#" -gt 0 ]; then
  if [ "$1" = "--" ]; then
    shift
  fi
  CMD+=("$@")
fi

cat <<EOF
============================================
  Co-location Mode - SSD GC Long-Tail Latency
============================================
Model: $MODEL_NAME
Mode: $SIMULATION_MODE
Trace: $TRACE_FILE
Multi-level cache: CPU=${CPU_CAPACITY_GB}GiB SSD=${SSD_CAPACITY_GB}GiB
Layerwise: $ENABLE_LAYERWISE_LOAD
SSD GC: $ENABLE_SSD_GC (mode=$GC_TRIGGER_MODE interval=${GC_INTERVAL_SEC}s
        policy=$GC_SERVICE_POLICY stall=${GC_STALL_MS}ms)
Metrics: $METRICS_OUTPUT_DIR/$RUN_ID
============================================
EOF

echo "Running simulation..."
"${CMD[@]}"
