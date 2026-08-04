#!/bin/bash
# =============================================================================
# DeepSeek-V4-Pro x Ascend 950PR RPS Tier Recipe (staged / rdma)
# =============================================================================
# Same 64-NPU single-engine topology as the layerwise recipe (8 nodes x 8
# NPUs, TP8 machine-local x DP8, EP64), with the remote pooled storage (RPS)
# tier as the only lower tier behind the L1 switch.
#
#   RPS_IO_MODE=staged (default): RPS->CPU->GPU layerwise loads with CPU
#       promotion; CPU is transient staging (cpu_capacity_gb=0).
#   RPS_IO_MODE=rdma: single-segment RPS->GPU direct layerwise reads.
#
# A' byte accounting: ranks_per_node = world_size // (replicas x domains)
# = 64 / (1 x 8) = 8; pool/switch ledgers charge full-replica bytes.
#
# Bandwidth anchors (docs/deepseek-kimi-建模信息.xlsx): 96 SSDs x 40/20 GB/s
# (pool read 3840 GB/s), NPU uplink 4096 GB/s, switch effective 2867.2 GB/s
# (= uplink x 0.7). Frontier flags: rps_ssds_per_server=96,
# l1_switch_bandwidth_gbps=32768 (= 4096 GB/s x 8), l1_switch_efficiency=1.0
# (the 0.7 factor is applied by the global bandwidth_efficiency), and
# gpu_to_cpu_bandwidth_gbps=256 (staged node-side DDR 32 GB/s).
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

MODEL_NAME="${MODEL_NAME:-deepseek-ai/DeepSeek-V4-Pro}"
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
TOTAL_EXPERTS="${TOTAL_EXPERTS:-384}"
ROUTER_TOPK="${ROUTER_TOPK:-6}"
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/deepseek_v3_shared_session_trace.csv}"
MAX_TOKENS="${MAX_TOKENS:-64}"
DECODE_CUDA_GRAPH_MODE="${DECODE_CUDA_GRAPH_MODE:-none}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
NUM_BLOCKS="${NUM_BLOCKS:-8}"
RPS_IO_MODE="${RPS_IO_MODE:-staged}"
RPS_SSDS_PER_SERVER="${RPS_SSDS_PER_SERVER:-96}"
RPS_NUM_SERVERS="${RPS_NUM_SERVERS:-1}"
RPS_PER_SSD_READ_BANDWIDTH_GBPS="${RPS_PER_SSD_READ_BANDWIDTH_GBPS:-320.0}"
RPS_PER_SSD_WRITE_BANDWIDTH_GBPS="${RPS_PER_SSD_WRITE_BANDWIDTH_GBPS:-160.0}"
L1_SWITCH_BANDWIDTH_GBPS="${L1_SWITCH_BANDWIDTH_GBPS:-32768.0}"
L1_SWITCH_EFFICIENCY="${L1_SWITCH_EFFICIENCY:-1.0}"
GPU_TO_CPU_BANDWIDTH_GBPS="${GPU_TO_CPU_BANDWIDTH_GBPS:-256.0}"
RPS_BUFFER_POOL_MB="${RPS_BUFFER_POOL_MB:-256.0}"
CACHE_DOMAINS_PER_REPLICA="${CACHE_DOMAINS_PER_REPLICA:-8}"
CACHE_DOMAIN_ASSIGNMENT="${CACHE_DOMAIN_ASSIGNMENT:-session_hash}"
LOAD_PIPELINE_DEPTH="${LOAD_PIPELINE_DEPTH:-2}"
BANDWIDTH_EFFICIENCY="${BANDWIDTH_EFFICIENCY:-0.7}"
COMPUTE_EFFICIENCY="${COMPUTE_EFFICIENCY:-0.35}"
PRECISION="${PRECISION:-fp8}"
ENABLE_STRUCTURED_TRACE="${ENABLE_STRUCTURED_TRACE:-true}"
ENABLE_TRACE_CHECK="${ENABLE_TRACE_CHECK:-true}"
METRICS_OUTPUT_DIR="${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/examples/co-location/offline}"
RUN_ID="${RUN_ID:-deepseek_v4_pro_ascend_rps}"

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
  --analytical_multi_level_cache_config_cpu_capacity_gb 0.0
  --analytical_multi_level_cache_config_ssd_capacity_gb 0.0
  --analytical_multi_level_cache_config_rps_ssds_per_server "$RPS_SSDS_PER_SERVER"
  --analytical_multi_level_cache_config_rps_num_servers "$RPS_NUM_SERVERS"
  --analytical_multi_level_cache_config_rps_per_ssd_read_bandwidth_gbps "$RPS_PER_SSD_READ_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_rps_per_ssd_write_bandwidth_gbps "$RPS_PER_SSD_WRITE_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_rps_io_mode "$RPS_IO_MODE"
  --analytical_multi_level_cache_config_l1_switch_bandwidth_gbps "$L1_SWITCH_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_l1_switch_efficiency "$L1_SWITCH_EFFICIENCY"
  --analytical_multi_level_cache_config_gpu_to_cpu_bandwidth_gbps "$GPU_TO_CPU_BANDWIDTH_GBPS"
  --analytical_multi_level_cache_config_rps_buffer_pool_mb "$RPS_BUFFER_POOL_MB"
  --analytical_multi_level_cache_config_enable_async_load
  --analytical_multi_level_cache_config_enable_layerwise_load
  --analytical_multi_level_cache_config_load_pipeline_depth "$LOAD_PIPELINE_DEPTH"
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

if [ "$ENABLE_STRUCTURED_TRACE" = "true" ]; then
  CMD+=(--metrics_config_enable_structured_trace)
fi

echo "Running DeepSeek-V4-Pro RPS simulation (rps_io_mode=$RPS_IO_MODE)..."
"${CMD[@]}"

if [ "$ENABLE_TRACE_CHECK" = "true" ]; then
  RUN_DIR="$METRICS_OUTPUT_DIR/$RUN_ID"
  if [ -f "$RUN_DIR/frontier_trace.jsonl" ]; then
    "$PYTHON_BIN" -m frontier.trace check "$RUN_DIR" || true
  fi
fi
