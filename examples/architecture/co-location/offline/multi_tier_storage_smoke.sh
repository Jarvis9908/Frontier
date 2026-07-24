#!/bin/bash
# =============================================================================
# Co-location (Monolithic) Mode - Multi-Tier KV Cache Storage Smoke Test (Phase 0)
# =============================================================================
# Phase 0 smoke: exercises the MultiTierStorageConfig schema + CLI flags under the
# deterministic baseline (enable_gc=False). Confirms the new config parses, generates
# the expected CLI flags, and does NOT perturb existing single-tier GPU KV cache
# simulation behavior (byte-level regression exit criterion for phase 0).
#
# This script runs on a small dense model in dummy_mode so it needs no profiling data.
# Phase 0-2 keep enable_gc OFF; phase 3 will flip it on. GC / mitigation fields are
# passed as placeholders here solely to exercise flag parsing.
# =============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL_NAME="${MODEL_NAME:-Llama-3.2-1B-Instruct}"
SYS_ARCH="${SYS_ARCH:-co-location}"
CC_BACKEND="${CC_BACKEND:-analytical}"
NUM_REPLICAS="${NUM_REPLICAS:-1}"
ATTN_TP="${ATTN_TP:-1}"
PP="${PP:-1}"
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/prefix_cache_shared_session_trace.csv}"
MAX_TOKENS="${MAX_TOKENS:-128}"
ENABLE_CHUNKED_PREFILL="${ENABLE_CHUNKED_PREFILL:-true}"
MAX_TOKENS_IN_BATCH="${MAX_TOKENS_IN_BATCH:-128}"
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-16}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
NUM_BLOCKS="${NUM_BLOCKS:-128}"

# --- Multi-tier storage (phase 0 deterministic baseline) ---
# Capacities/bandwidths are placeholders (0 = tier disabled); phase 2 will set real
# values. enable_gc is forced OFF to keep the deterministic baseline (regression exit).
MTS_TOPOLOGY="${MTS_TOPOLOGY:-hbm_dram_ssd}"
MTS_BLOCKS_PER_CHUNK="${MTS_BLOCKS_PER_CHUNK:-1}"
MTS_DRAM_CAPACITY_GB="${MTS_DRAM_CAPACITY_GB:-0.0}"
MTS_SSD_CAPACITY_GB="${MTS_SSD_CAPACITY_GB:-0.0}"
MTS_DRAM_TO_SSD_WRITE_BW="${MTS_DRAM_TO_SSD_WRITE_BW:-0.0}"
MTS_DRAM_TO_SSD_READ_BW="${MTS_DRAM_TO_SSD_READ_BW:-0.0}"
MTS_OFFLOAD_PROMPT_ONLY="${MTS_OFFLOAD_PROMPT_ONLY:-true}"

run_help_probe="${RUN_HELP_PROBE:-false}"

if [ "$SYS_ARCH" != "co-location" ]; then
  echo "ERROR: this example only supports SYS_ARCH=co-location; got SYS_ARCH=$SYS_ARCH" >&2
  exit 2
fi

if [ "$ENABLE_CHUNKED_PREFILL" = "false" ] && [ "$LONG_PREFILL_TOKEN_THRESHOLD" != "0" ]; then
  echo "ERROR: LONG_PREFILL_TOKEN_THRESHOLD must be 0 when ENABLE_CHUNKED_PREFILL=false" >&2
  exit 2
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "ERROR: PYTHON_BIN is not executable or not on PATH: $PYTHON_BIN" >&2
  exit 2
fi

# Optional: just probe that the new CLI flags exist (used by phase-0 flag-existence test).
if [ "$run_help_probe" = "true" ]; then
  "$PYTHON_BIN" -m frontier.main --help 2>&1 | grep -E -- "--multi_tier_storage_config_(topology|enable_gc|gds_enabled|gc_lognormal_sigma)\b" \
    && echo "HELP_PROBE_OK" || echo "HELP_PROBE_MISSING"
  exit 0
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
  --replica_config_num_pipeline_stages "$PP"
  --replica_scheduler_config_type "$REPLICA_SCHEDULER"
  --vllm_v1_scheduler_config_max_tokens_in_batch "$MAX_TOKENS_IN_BATCH"
  --vllm_v1_scheduler_config_long_prefill_token_threshold "$LONG_PREFILL_TOKEN_THRESHOLD"
  --vllm_v1_scheduler_config_block_size "$BLOCK_SIZE"
  --vllm_v1_scheduler_config_num_blocks "$NUM_BLOCKS"
  --vllm_v1_scheduler_config_enable_prefix_caching
  --request_generator_config_type trace_replay
  --trace_request_generator_config_trace_file "$TRACE_FILE"
  --trace_request_generator_config_max_tokens "$MAX_TOKENS"
  --metrics_config_output_dir "${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/examples/co-location/offline}"
  --metrics_config_run_id "${RUN_ID:-multi_tier_storage_smoke}"
  --metrics_config_write_metrics
  --metrics_config_store_request_metrics
  --no-metrics_config_store_batch_metrics
  --no-metrics_config_store_token_completion_metrics
  --no-metrics_config_store_utilization_metrics
  --no-metrics_config_store_plots
  --no-metrics_config_enable_chrome_trace
  --no-metrics_config_write_json_trace
  # --- Multi-tier storage config (phase 0 baseline; mirrored to CLI via flat_dataclass) ---
  --multi_tier_storage_config_topology "$MTS_TOPOLOGY"
  --multi_tier_storage_config_blocks_per_chunk "$MTS_BLOCKS_PER_CHUNK"
  --multi_tier_storage_config_dram_capacity_gb "$MTS_DRAM_CAPACITY_GB"
  --multi_tier_storage_config_ssd_capacity_gb "$MTS_SSD_CAPACITY_GB"
  --multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps "$MTS_DRAM_TO_SSD_WRITE_BW"
  --multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps "$MTS_DRAM_TO_SSD_READ_BW"
  --multi_tier_storage_config_offload_prompt_only
  --no-multi_tier_storage_config_enable_gc
)

if [ "$ENABLE_CHUNKED_PREFILL" = "true" ]; then
  CMD+=(--vllm_v1_scheduler_config_enable_chunked_prefill)
else
  CMD+=(--no-vllm_v1_scheduler_config_enable_chunked_prefill)
fi

# dummy mode to avoid needing profiling data
CMD+=(
  --random_forrest_execution_time_predictor_config_enable_dummy_mode
  --random_forrest_execution_time_predictor_config_dummy_execution_time_ms 1.0
)

if [ "$#" -gt 0 ]; then
  if [ "$1" = "--" ]; then
    shift
  fi
  CMD+=("$@")
fi

cat <<EOF
============================================
  Co-location - Multi-Tier Storage Smoke (Phase 0)
============================================
Model: $MODEL_NAME
Trace: $TRACE_FILE
Topology: $MTS_TOPOLOGY (DRAM=${MTS_DRAM_CAPACITY_GB}GB, SSD=${MTS_SSD_CAPACITY_GB}GB)
enable_gc: false (phase 0 deterministic baseline)
============================================
EOF

echo "Running simulation..."
if "${CMD[@]}"; then
  echo "Simulation completed successfully."
else
  exit_code=$?
  echo "Simulation failed (exit code: $exit_code)" >&2
  exit "$exit_code"
fi
