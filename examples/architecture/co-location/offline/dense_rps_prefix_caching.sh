#!/bin/bash
# =============================================================================
# Co-location (Monolithic) Mode - Dense RPS-only Multi-level KV Cache Recipe
# =============================================================================
# RPS-only variant: no persistent CPU/SSD tier (cpu_capacity_gb=0,
# ssd_capacity_gb=0). All lower-tier hits come from the remote pooled
# storage (RPS) tier behind the L1 switch.
#
#   RPS_IO_MODE=staged (default): RPS->CPU->GPU two-segment loads with CPU
#       copy promotion (CPU is transient host staging when capacity is 0).
#   RPS_IO_MODE=rdma: single-segment RPS->GPU direct loads (no CPU copy).
#
# Verification:
#   python -m frontier.trace check  <run_dir>
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-2-tiny}"
SYS_ARCH="${SYS_ARCH:-co-location}"
CC_BACKEND="${CC_BACKEND:-analytical}"
NUM_REPLICAS="${NUM_REPLICAS:-1}"
ATTN_TP="${ATTN_TP:-1}"
PP="${PP:-1}"
DP="${DP:-1}"
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/prefix_cache_shared_session_trace.csv}"
MAX_TOKENS="${MAX_TOKENS:-64}"
ENABLE_DUMMY_MODE="${ENABLE_DUMMY_MODE:-true}"
DUMMY_EXEC_TIME_MS="${DUMMY_EXEC_TIME_MS:-5.0}"
DECODE_CUDA_GRAPH_MODE="${DECODE_CUDA_GRAPH_MODE:-none}"
MAX_TOKENS_IN_BATCH="${MAX_TOKENS_IN_BATCH:-64}"
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-0}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
NUM_BLOCKS="${NUM_BLOCKS:-3}"
ENABLE_LAYERWISE_LOAD="${ENABLE_LAYERWISE_LOAD:-false}"
RPS_IO_MODE="${RPS_IO_MODE:-staged}"
RPS_SSDS_PER_SERVER="${RPS_SSDS_PER_SERVER:-4}"
RPS_NUM_SERVERS="${RPS_NUM_SERVERS:-1}"
RPS_PER_SSD_READ_BANDWIDTH_GBPS="${RPS_PER_SSD_READ_BANDWIDTH_GBPS:-320.0}"
RPS_PER_SSD_WRITE_BANDWIDTH_GBPS="${RPS_PER_SSD_WRITE_BANDWIDTH_GBPS:-160.0}"
L1_SWITCH_BANDWIDTH_GBPS="${L1_SWITCH_BANDWIDTH_GBPS:-30000.0}"
RPS_BUFFER_POOL_MB="${RPS_BUFFER_POOL_MB:-128.0}"
ENABLE_STRUCTURED_TRACE="${ENABLE_STRUCTURED_TRACE:-true}"
ENABLE_TRACE_CHECK="${ENABLE_TRACE_CHECK:-true}"
METRICS_OUTPUT_DIR="${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/examples/co-location/offline}"
RUN_ID="${RUN_ID:-dense_rps_prefix_caching}"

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
require_bool "ENABLE_STRUCTURED_TRACE" "$ENABLE_STRUCTURED_TRACE"
require_bool "ENABLE_TRACE_CHECK" "$ENABLE_TRACE_CHECK"

if [ "$RPS_IO_MODE" != "staged" ] && [ "$RPS_IO_MODE" != "rdma" ]; then
  echo "ERROR: RPS_IO_MODE must be staged or rdma; got $RPS_IO_MODE" >&2
  exit 2
fi

if [ ! -f "$TRACE_FILE" ]; then
  echo "ERROR: TRACE_FILE does not exist: $TRACE_FILE" >&2
  exit 2
fi

CMD=(
  "$PYTHON_BIN" -m frontier.main
  --simulation_mode offline
  --sys_arch "$SYS_ARCH"
  --cc_backend_config_type "$CC_BACKEND"
  --cluster_config_num_replicas "$NUM_REPLICAS"
  --cluster_scheduler_config_type round_robin
  --replica_config_model_name "$MODEL_NAME"
  --replica_config_attn_tensor_parallel_size "$ATTN_TP"
  --replica_config_num_pipeline_stages "$PP"
  --replica_config_attn_data_parallel_size "$DP"
  --replica_scheduler_config_type "$REPLICA_SCHEDULER"
  --decode_cuda_graph_mode "$DECODE_CUDA_GRAPH_MODE"
  --vllm_v1_scheduler_config_max_tokens_in_batch "$MAX_TOKENS_IN_BATCH"
  --vllm_v1_scheduler_config_long_prefill_token_threshold "$LONG_PREFILL_TOKEN_THRESHOLD"
  --vllm_v1_scheduler_config_block_size "$BLOCK_SIZE"
  --vllm_v1_scheduler_config_num_blocks "$NUM_BLOCKS"
  --vllm_v1_scheduler_config_enable_prefix_caching
  --request_generator_config_type trace_replay
  --trace_request_generator_config_trace_file "$TRACE_FILE"
  --trace_request_generator_config_max_tokens "$MAX_TOKENS"
  --multi_level_cache_config_type analytical
  --analytical_multi_level_cache_config_cpu_capacity_gb 0.0
  --analytical_multi_level_cache_config_ssd_capacity_gb 0.0
  --analytical_multi_level_cache_config_rps_ssds_per_server "$RPS_SSDS_PER_SERVER"
  --analytical_multi_level_cache_config_rps_num_servers "$RPS_NUM_SERVERS"
  --analytical_multi_level_cache_config_rps_per_ssd_read_bandwidth_gbps "$RPS_PER_SSD_READ_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_rps_per_ssd_write_bandwidth_gbps "$RPS_PER_SSD_WRITE_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_rps_io_mode "$RPS_IO_MODE"
  --analytical_multi_level_cache_config_l1_switch_bandwidth_gbps "$L1_SWITCH_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_rps_buffer_pool_mb "$RPS_BUFFER_POOL_MB"
  --analytical_multi_level_cache_config_enable_async_load
  --metrics_config_output_dir "$METRICS_OUTPUT_DIR"
  --metrics_config_run_id "$RUN_ID"
  --metrics_config_write_metrics
  --no-metrics_config_store_plots
  --no-metrics_config_enable_chrome_trace
  --no-metrics_config_write_json_trace
)

if [ "$ENABLE_LAYERWISE_LOAD" = "true" ]; then
  CMD+=(--analytical_multi_level_cache_config_enable_layerwise_load)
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
  CMD+=(--metrics_config_enable_structured_trace_check)
fi

if [ "$#" -gt 0 ]; then
  if [ "$1" = "--" ]; then
    shift
  fi
  CMD+=("$@")
fi

cat <<EOF
============================================
  Co-location Mode - Dense RPS-only KV Cache
============================================
Model: $MODEL_NAME
Trace: $TRACE_FILE
Multi-level cache: CPU=0GiB SSD=0GiB RPS=${RPS_SSDS_PER_SERVER} SSDs/server
RPS I/O mode: $RPS_IO_MODE
Layerwise load: $ENABLE_LAYERWISE_LOAD
L1 switch: $L1_SWITCH_BANDWIDTH_GBPS Gbps
Metrics: $METRICS_OUTPUT_DIR/$RUN_ID
============================================
EOF

echo "Running simulation..."
"${CMD[@]}"
