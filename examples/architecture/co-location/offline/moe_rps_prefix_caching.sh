#!/bin/bash
# =============================================================================
# Co-location (Monolithic) Mode - MoE Prefix Caching with RPS Tier
# =============================================================================
# CPU + SSD + RPS all enabled (write-through fan-out to every tier); the
# RPS tier is the deepest shared layer behind the L1 switch.
#
#   RPS_IO_MODE=staged (default) | rdma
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

MODEL_NAME="${MODEL_NAME:-Phi-tiny-MoE-instruct}"
SYS_ARCH="${SYS_ARCH:-co-location}"
CC_BACKEND="${CC_BACKEND:-analytical}"
NUM_REPLICAS="${NUM_REPLICAS:-1}"
ATTN_TP="${ATTN_TP:-2}"
MOE_TP="${MOE_TP:-1}"
MOE_EP="${MOE_EP:-2}"
PP="${PP:-1}"
DP="${DP:-1}"
TOTAL_EXPERTS="${TOTAL_EXPERTS:-8}"
ROUTER_TOPK="${ROUTER_TOPK:-2}"
MOE_ROUTING_MODE="${MOE_ROUTING_MODE:-simulation}"
MOE_ROUTING_SEED="${MOE_ROUTING_SEED:-42}"
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/prefix_cache_shared_session_trace.csv}"
MAX_TOKENS="${MAX_TOKENS:-128}"
ENABLE_DUMMY_MODE="${ENABLE_DUMMY_MODE:-true}"
DUMMY_EXEC_TIME_MS="${DUMMY_EXEC_TIME_MS:-1.0}"
DECODE_CUDA_GRAPH_MODE="${DECODE_CUDA_GRAPH_MODE:-full_decode_only}"
ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-true}"
MAX_TOKENS_IN_BATCH="${MAX_TOKENS_IN_BATCH:-128}"
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-16}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
NUM_BLOCKS="${NUM_BLOCKS:-128}"
CPU_CAPACITY_GB="${CPU_CAPACITY_GB:-2.0}"
SSD_CAPACITY_GB="${SSD_CAPACITY_GB:-4.0}"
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
RUN_ID="${RUN_ID:-moe_rps_prefix_caching}"

require_bool() {
  local name="$1"
  local value="$2"
  if [ "$value" != "true" ] && [ "$value" != "false" ]; then
    echo "ERROR: $name must be true or false; got $value" >&2
    exit 2
  fi
}

require_bool "ENABLE_DUMMY_MODE" "$ENABLE_DUMMY_MODE"
require_bool "ENABLE_CHUNKED_PREFILL" "$ENABLE_CHUNKED_PREFILL"
require_bool "ENABLE_STRUCTURED_TRACE" "$ENABLE_STRUCTURED_TRACE"
require_bool "ENABLE_TRACE_CHECK" "$ENABLE_TRACE_CHECK"

if [ "$RPS_IO_MODE" != "staged" ] && [ "$RPS_IO_MODE" != "rdma" ]; then
  echo "ERROR: RPS_IO_MODE must be staged or rdma; got $RPS_IO_MODE" >&2
  exit 2
fi

if [ "$SYS_ARCH" != "co-location" ]; then
  echo "ERROR: this example only supports SYS_ARCH=co-location; got SYS_ARCH=$SYS_ARCH" >&2
  exit 2
fi

if (( ATTN_TP * DP != MOE_TP * MOE_EP )); then
  echo "ERROR: shared-domain MoE requires ATTN_TP * DP == MOE_TP * MOE_EP" >&2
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
  --cluster_scheduler_config_type sticky_round_robin
  --replica_config_model_name "$MODEL_NAME"
  --replica_config_attn_tensor_parallel_size "$ATTN_TP"
  --replica_config_moe_tensor_parallel_size "$MOE_TP"
  --replica_config_moe_expert_parallel_size "$MOE_EP"
  --replica_config_num_pipeline_stages "$PP"
  --replica_config_attn_data_parallel_size "$DP"
  --replica_config_total_expert_num "$TOTAL_EXPERTS"
  --replica_config_router_topk "$ROUTER_TOPK"
  --replica_config_moe_routing_mode "$MOE_ROUTING_MODE"
  --replica_config_moe_routing_seed "$MOE_ROUTING_SEED"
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
  --analytical_multi_level_cache_config_cpu_capacity_gb "$CPU_CAPACITY_GB"
  --analytical_multi_level_cache_config_ssd_capacity_gb "$SSD_CAPACITY_GB"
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
  --metrics_config_store_request_metrics
  --metrics_config_store_batch_metrics
  --metrics_config_store_token_completion_metrics
  --metrics_config_store_utilization_metrics
  --no-metrics_config_store_plots
  --no-metrics_config_enable_chrome_trace
  --no-metrics_config_write_json_trace
)

if [ "$ENABLE_CHUNKED_PREFILL" = "true" ]; then
  CMD+=(--vllm_v1_scheduler_config_enable_chunked_prefill)
else
  CMD+=(--no-vllm_v1_scheduler_config_enable_chunked_prefill)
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
  Co-location Mode - MoE Prefix Caching + RPS
============================================
Model: $MODEL_NAME
Trace: $TRACE_FILE
Multi-level cache: CPU=${CPU_CAPACITY_GB}GiB SSD=${SSD_CAPACITY_GB}GiB RPS=${RPS_SSDS_PER_SERVER} SSDs/server
RPS I/O mode: $RPS_IO_MODE
Parallelism: Attn_TP=$ATTN_TP, MoE_TP=$MOE_TP, MoE_EP=$MOE_EP, DP=$DP
Metrics: $METRICS_OUTPUT_DIR/$RUN_ID
============================================
EOF

echo "Running simulation..."
"${CMD[@]}"
