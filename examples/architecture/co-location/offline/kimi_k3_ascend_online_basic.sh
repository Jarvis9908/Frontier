#!/bin/bash
# =============================================================================
# Kimi-K3 x Ascend 950PR Online Numerical Simulation Recipe
# =============================================================================
# Single-engine 16-node x 8-NPU (128 NPU) co-location simulation with:
#   - Kimi-K3 official config (data/config/models) + KDA/MLA hybrid roofline
#   - Ascend 950PR device SKU (128GB HBM / 1.6TB/s / FP8 1P / FP4 2P)
#   - vLLM EP semantics: attn_tp x attn_dp = 8 x 16 = 128 (MOE_EP=128)
#   - 69 KDA layers (exact recurrent state model) + 24 Gated MLA layers
#   - Latent MoE (896 experts, top-16, latent 3584, MXFP4)
#   - astra_sim_analytical CC backend (16 servers x 8 GPUs, LingQu 2TB/s)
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

MODEL_NAME="${MODEL_NAME:-moonshotai/Kimi-K3}"
DEVICE="${DEVICE:-ascend_950pr}"
NETWORK_DEVICE="${NETWORK_DEVICE:-ascend_950pr_lingqu}"
SIMULATION_MODE="${SIMULATION_MODE:-online}"
SYS_ARCH="${SYS_ARCH:-co-location}"
CC_BACKEND="${CC_BACKEND:-astra_sim_analytical}"
INTRA_SERVER_BANDWIDTH_GBPS="${INTRA_SERVER_BANDWIDTH_GBPS:-16000}"
INTER_SERVER_BANDWIDTH_GBPS="${INTER_SERVER_BANDWIDTH_GBPS:-16000}"
NUM_REPLICAS="${NUM_REPLICAS:-1}"
ATTN_TP="${ATTN_TP:-8}"
ATTN_DP="${ATTN_DP:-16}"
MOE_TP="${MOE_TP:-1}"
MOE_EP="${MOE_EP:-128}"
PP="${PP:-1}"
TOTAL_EXPERTS="${TOTAL_EXPERTS:-896}"
ROUTER_TOPK="${ROUTER_TOPK:-16}"
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/prefix_cache_shared_session_trace.csv}"
MAX_TOKENS="${MAX_TOKENS:-64}"
DECODE_CUDA_GRAPH_MODE="${DECODE_CUDA_GRAPH_MODE:-none}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
NUM_BLOCKS="${NUM_BLOCKS:-8}"
BANDWIDTH_EFFICIENCY="${BANDWIDTH_EFFICIENCY:-0.7}"
COMPUTE_EFFICIENCY="${COMPUTE_EFFICIENCY:-0.35}"
PRECISION="${PRECISION:-fp8}"
ENABLE_STRUCTURED_TRACE="${ENABLE_STRUCTURED_TRACE:-true}"
ENABLE_TRACE_CHECK="${ENABLE_TRACE_CHECK:-true}"
METRICS_OUTPUT_DIR="${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/examples/co-location/offline}"
RUN_ID="${RUN_ID:-kimi_k3_ascend_online_basic}"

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

echo "Running Kimi-K3 128-NPU online numerical simulation..."
"${CMD[@]}"

if [ "$ENABLE_TRACE_CHECK" = "true" ]; then
  RUN_DIR="$METRICS_OUTPUT_DIR/$RUN_ID"
  if [ -f "$RUN_DIR/frontier_trace.jsonl" ]; then
    "$PYTHON_BIN" -m frontier.trace check "$RUN_DIR" || true
  fi
fi
