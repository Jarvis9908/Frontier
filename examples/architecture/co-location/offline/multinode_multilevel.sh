#!/bin/bash
# =============================================================================
# Generic Multi-Node Multi-Level KV Cache Template (phase3c)
# =============================================================================
# Two deployment templates:
#   DEPLOYMENT=dpmultinode (default): N replicas, each one node-local cache domain
#   DEPLOYMENT=single_engine : num_replicas=1, cache_domains_per_replica=N,
#                              cache_domain_assignment=session_hash
# Dummy mode keeps the template runnable without profiling data; swap in a
# profiling-backed predictor (or the theoretical predictor) for realism.
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

DEPLOYMENT="${DEPLOYMENT:-dpmultinode}"
MODEL_NAME="${MODEL_NAME:-meta-llama/Llama-2-tiny}"
DEVICE="${DEVICE:-a100}"
NETWORK_DEVICE="${NETWORK_DEVICE:-a100_dgx}"
SYS_ARCH="${SYS_ARCH:-co-location}"
CC_BACKEND="${CC_BACKEND:-analytical}"
NUM_NODES="${NUM_NODES:-8}"
ATTN_TP="${ATTN_TP:-8}"
PP="${PP:-1}"
DP="${DP:-1}"
MOE_TP="${MOE_TP:-1}"
MOE_EP="${MOE_EP:-8}"
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/deepseek_v3_shared_session_trace.csv}"
MAX_TOKENS="${MAX_TOKENS:-64}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
NUM_BLOCKS="${NUM_BLOCKS:-8}"
CPU_CAPACITY_GB="${CPU_CAPACITY_GB:-8.0}"
SSD_CAPACITY_GB="${SSD_CAPACITY_GB:-0.0}"
LOAD_PIPELINE_DEPTH="${LOAD_PIPELINE_DEPTH:-2}"
ENABLE_DUMMY_MODE="${ENABLE_DUMMY_MODE:-true}"
DUMMY_EXEC_TIME_MS="${DUMMY_EXEC_TIME_MS:-5.0}"
METRICS_OUTPUT_DIR="${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/examples/co-location/offline}"
RUN_ID="${RUN_ID:-multinode_multilevel}"

if [ "$DEPLOYMENT" = "single_engine" ]; then
  NUM_REPLICAS=1
  CACHE_DOMAINS_PER_REPLICA="$NUM_NODES"
  CACHE_DOMAIN_ASSIGNMENT="session_hash"
else
  NUM_REPLICAS="$NUM_NODES"
  CACHE_DOMAINS_PER_REPLICA=1
  CACHE_DOMAIN_ASSIGNMENT="replica"
fi

CMD=(
  "$PYTHON_BIN" -m frontier.main
  --simulation_mode offline
  --sys_arch "$SYS_ARCH"
  --cc_backend_config_type "$CC_BACKEND"
  --cluster_config_num_replicas "$NUM_REPLICAS"
  --replica_config_model_name "$MODEL_NAME"
  --replica_config_device "$DEVICE"
  --replica_config_network_device "$NETWORK_DEVICE"
  --replica_config_num_pipeline_stages "$PP"
  --replica_config_attn_tensor_parallel_size "$ATTN_TP"
  --replica_config_attn_data_parallel_size "$DP"
  --replica_config_moe_tensor_parallel_size "$MOE_TP"
  --replica_config_moe_expert_parallel_size "$MOE_EP"
  --replica_scheduler_config_type "$REPLICA_SCHEDULER"
  --decode_cuda_graph_mode none
  --vllm_v1_scheduler_config_block_size "$BLOCK_SIZE"
  --vllm_v1_scheduler_config_num_blocks "$NUM_BLOCKS"
  --vllm_v1_scheduler_config_enable_prefix_caching
  --request_generator_config_type trace_replay
  --trace_request_generator_config_trace_file "$TRACE_FILE"
  --trace_request_generator_config_max_tokens "$MAX_TOKENS"
  --multi_level_cache_config_type analytical
  --analytical_multi_level_cache_config_cpu_capacity_gb "$CPU_CAPACITY_GB"
  --analytical_multi_level_cache_config_ssd_capacity_gb "$SSD_CAPACITY_GB"
  --analytical_multi_level_cache_config_enable_async_load
  --analytical_multi_level_cache_config_enable_layerwise_load
  --analytical_multi_level_cache_config_load_pipeline_depth "$LOAD_PIPELINE_DEPTH"
  --analytical_multi_level_cache_config_cache_domains_per_replica "$CACHE_DOMAINS_PER_REPLICA"
  --analytical_multi_level_cache_config_cache_domain_assignment "$CACHE_DOMAIN_ASSIGNMENT"
  --metrics_config_output_dir "$METRICS_OUTPUT_DIR"
  --metrics_config_run_id "$RUN_ID"
  --metrics_config_write_metrics
  --metrics_config_enable_structured_trace
  --metrics_config_enable_structured_trace_check
  --no-metrics_config_store_plots
)

if [ "$ENABLE_DUMMY_MODE" = "true" ]; then
  CMD+=(
    --random_forrest_execution_time_predictor_config_enable_dummy_mode
    --random_forrest_execution_time_predictor_config_dummy_execution_time_ms "$DUMMY_EXEC_TIME_MS"
  )
fi

if [ "$#" -gt 0 ]; then
  if [ "$1" = "--" ]; then
    shift
  fi
  CMD+=("$@")
fi

echo "============================================"
echo " Multi-Node Multi-Level KV Cache Template"
echo " deployment=${DEPLOYMENT} | nodes=${NUM_NODES} | replicas=${NUM_REPLICAS}"
echo " domains/replica=${CACHE_DOMAINS_PER_REPLICA} (${CACHE_DOMAIN_ASSIGNMENT})"
echo "============================================"

exec "${CMD[@]}"
