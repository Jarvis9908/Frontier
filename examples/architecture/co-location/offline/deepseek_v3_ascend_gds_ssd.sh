#!/bin/bash
# =============================================================================
# DeepSeek-V3 x Ascend 950PR GDS + SSD Tier End-to-End Verification
# =============================================================================
# Same 64-NPU single-engine topology as deepseek_v3_ascend_multinode_layerwise.sh
# but with the CPU tier disabled and the SSD tier enabled in GDS transport mode:
#   - CPU_CAPACITY_GB=0   -> SSD is the only lower tier, so round-3 prefix
#                            reuse is guaranteed to exercise SSD loads
#   - SSD_IO_MODE=gds     -> single-segment SSD<->GPU DMA transfers
#   - layerwise load on   -> per-layer GDS load spans (layer_id 0..60)
#
# Verification:
#   python -m frontier.trace check  <run_dir>
#   # expect ssd_load_count > 0 and kv_cache_load spans with transport=gds
#
# GDS fallback variant (filesystem without nvidia-fs):
#   GDS_SUPPORTED=false bash examples/architecture/co-location/offline/deepseek_v3_ascend_gds_ssd.sh
#   # expect gds_fallback_count > 0 and staged two-segment SSD loads
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL_NAME="${MODEL_NAME:-deepseek-v3}"
DEVICE="${DEVICE:-ascend_950pr}"
NETWORK_DEVICE="${NETWORK_DEVICE:-ascend_950pr_lingqu}"
SIMULATION_MODE="${SIMULATION_MODE:-online}"
SYS_ARCH="${SYS_ARCH:-co-location}"
CC_BACKEND="${CC_BACKEND:-astra_sim_analytical}"
INTRA_SERVER_BANDWIDTH_GBPS="${INTRA_SERVER_BANDWIDTH_GBPS:-16000}"
INTER_SERVER_BANDWIDTH_GBPS="${INTER_SERVER_BANDWIDTH_GBPS:-16000}"
NUM_REPLICAS="${NUM_REPLICAS:-1}"
ATTN_TP="${ATTN_TP:-8}"
ATTN_DP="${ATTN_DP:-8}"
MOE_TP="${MOE_TP:-1}"
MOE_EP="${MOE_EP:-64}"
PP="${PP:-1}"
TOTAL_EXPERTS="${TOTAL_EXPERTS:-256}"
ROUTER_TOPK="${ROUTER_TOPK:-8}"
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/deepseek_v3_shared_session_trace.csv}"
MAX_TOKENS="${MAX_TOKENS:-64}"
DECODE_CUDA_GRAPH_MODE="${DECODE_CUDA_GRAPH_MODE:-none}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
NUM_BLOCKS="${NUM_BLOCKS:-8}"
CPU_CAPACITY_GB="${CPU_CAPACITY_GB:-0.0}"
SSD_CAPACITY_GB="${SSD_CAPACITY_GB:-8.0}"
SSD_IO_MODE="${SSD_IO_MODE:-gds}"
GDS_SUPPORTED="${GDS_SUPPORTED:-true}"
GDS_FALLBACK_TO_STAGED="${GDS_FALLBACK_TO_STAGED:-true}"
GDS_READ_BANDWIDTH_GBPS="${GDS_READ_BANDWIDTH_GBPS:-56.0}"
GDS_WRITE_BANDWIDTH_GBPS="${GDS_WRITE_BANDWIDTH_GBPS:-28.0}"
GDS_BUFFER_POOL_MB="${GDS_BUFFER_POOL_MB:-128.0}"
CACHE_DOMAINS_PER_REPLICA="${CACHE_DOMAINS_PER_REPLICA:-8}"
CACHE_DOMAIN_ASSIGNMENT="${CACHE_DOMAIN_ASSIGNMENT:-session_hash}"
LOAD_PIPELINE_DEPTH="${LOAD_PIPELINE_DEPTH:-2}"
LOAD_COMPUTE_INTERFERENCE_FACTOR="${LOAD_COMPUTE_INTERFERENCE_FACTOR:-0.0}"
BANDWIDTH_EFFICIENCY="${BANDWIDTH_EFFICIENCY:-0.8}"
COMPUTE_EFFICIENCY="${COMPUTE_EFFICIENCY:-0.35}"
PRECISION="${PRECISION:-fp8}"
ENABLE_STRUCTURED_TRACE="${ENABLE_STRUCTURED_TRACE:-true}"
ENABLE_TRACE_CHECK="${ENABLE_TRACE_CHECK:-true}"
METRICS_OUTPUT_DIR="${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/examples/co-location/offline}"
RUN_ID="${RUN_ID:-deepseek_v3_ascend_gds_ssd}"

if [ ! -f "$TRACE_FILE" ]; then
  echo "ERROR: TRACE_FILE does not exist: $TRACE_FILE" >&2
  exit 2
fi

CMD=(
  "$PYTHON_BIN" -m frontier.main
  --simulation_mode "$SIMULATION_MODE"
  --sys_arch "$SYS_ARCH"
  --cc_backend_config_type "$CC_BACKEND"
  --astra_sim_analytical_cc_backend_config_intra_server_bandwidth_gbps "$INTRA_SERVER_BANDWIDTH_GBPS"
  --astra_sim_analytical_cc_backend_config_inter_server_bandwidth_gbps "$INTER_SERVER_BANDWIDTH_GBPS"
  --cluster_config_num_replicas "$NUM_REPLICAS"
  --replica_config_model_name "$MODEL_NAME"
  --replica_config_device "$DEVICE"
  --replica_config_network_device "$NETWORK_DEVICE"
  --replica_config_num_pipeline_stages "$PP"
  --replica_config_attn_tensor_parallel_size "$ATTN_TP"
  --replica_config_attn_data_parallel_size "$ATTN_DP"
  --replica_config_moe_tensor_parallel_size "$MOE_TP"
  --replica_config_moe_expert_parallel_size "$MOE_EP"
  --replica_config_total_expert_num "$TOTAL_EXPERTS"
  --replica_config_router_topk "$ROUTER_TOPK"
  --replica_scheduler_config_type "$REPLICA_SCHEDULER"
  --decode_cuda_graph_mode "$DECODE_CUDA_GRAPH_MODE"
  --vllm_v1_scheduler_config_block_size "$BLOCK_SIZE"
  --vllm_v1_scheduler_config_num_blocks "$NUM_BLOCKS"
  --vllm_v1_scheduler_config_enable_prefix_caching
  --request_generator_config_type trace_replay
  --trace_request_generator_config_trace_file "$TRACE_FILE"
  --trace_request_generator_config_max_tokens "$MAX_TOKENS"
  --execution_time_predictor_config_type theoretical
  --theoretical_execution_time_predictor_config_compute_efficiency "$COMPUTE_EFFICIENCY"
  --theoretical_execution_time_predictor_config_bandwidth_efficiency "$BANDWIDTH_EFFICIENCY"
  --theoretical_execution_time_predictor_config_precision "$PRECISION"
  --multi_level_cache_config_type analytical
  --analytical_multi_level_cache_config_cpu_capacity_gb "$CPU_CAPACITY_GB"
  --analytical_multi_level_cache_config_ssd_capacity_gb "$SSD_CAPACITY_GB"
  --analytical_multi_level_cache_config_ssd_io_mode "$SSD_IO_MODE"
  --analytical_multi_level_cache_config_gds_read_bandwidth_gbps "$GDS_READ_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_gds_write_bandwidth_gbps "$GDS_WRITE_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_gds_buffer_pool_mb "$GDS_BUFFER_POOL_MB"
  --analytical_multi_level_cache_config_enable_async_load
  --analytical_multi_level_cache_config_enable_layerwise_load
  --analytical_multi_level_cache_config_load_pipeline_depth "$LOAD_PIPELINE_DEPTH"
  --analytical_multi_level_cache_config_load_compute_interference_factor "$LOAD_COMPUTE_INTERFERENCE_FACTOR"
  --analytical_multi_level_cache_config_bandwidth_efficiency "$BANDWIDTH_EFFICIENCY"
  --analytical_multi_level_cache_config_cache_domains_per_replica "$CACHE_DOMAINS_PER_REPLICA"
  --analytical_multi_level_cache_config_cache_domain_assignment "$CACHE_DOMAIN_ASSIGNMENT"
  --metrics_config_output_dir "$METRICS_OUTPUT_DIR"
  --metrics_config_run_id "$RUN_ID"
  --metrics_config_write_metrics
  --no-metrics_config_store_plots
  --no-metrics_config_enable_chrome_trace
  --no-metrics_config_write_json_trace
)

if [ "$GDS_SUPPORTED" = "true" ]; then
  CMD+=(--analytical_multi_level_cache_config_gds_supported)
else
  CMD+=(--no-analytical_multi_level_cache_config_gds_supported)
fi

if [ "$GDS_FALLBACK_TO_STAGED" = "true" ]; then
  CMD+=(--analytical_multi_level_cache_config_gds_fallback_to_staged)
else
  CMD+=(--no-analytical_multi_level_cache_config_gds_fallback_to_staged)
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

echo "============================================"
echo " DeepSeek-V3 x Ascend 950PR GDS + SSD Verification"
echo " CPU=${CPU_CAPACITY_GB}GiB SSD=${SSD_CAPACITY_GB}GiB io=${SSD_IO_MODE} gds_supported=${GDS_SUPPORTED}"
echo "============================================"

exec "${CMD[@]}"
