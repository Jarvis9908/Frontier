#!/bin/bash
# =============================================================================
# Enterprise Multi-Tier KV Cache Realistic Simulation (最终版)
# =============================================================================
# 企业级单机 LLM 推理服务 + 多层 KV Cache (HBM→DRAM→SSD)
#
# 场景：
#   - 大模型 (Llama-3.3-70B, 80层, 8192维, GQA) + H200 GPU (141 GB)
#   - 三层存储: HBM(256 blocks) → DRAM(200 GB) → SSD(2 TB NVMe)
#   - 企业级 PCIe Gen4 x16 (32 GB/s) + NVMe (读7/写5 GB/s)
#   - 多Agent会话 trace，prefix sharing 触发 KV eviction/reload
#   - Chunked Prefill + Prefix Caching
#   - 无 GDS / Prefetch / GC — 纯验证 KV cache 传输正确性
#   - 完整 profiling trace 输出
#
# 用法:
#   # 1. 先生成 trace (如果还没有):
#   python scripts/generate_enterprise_trace.py
#
#   # 2. 运行仿真:
#   bash examples/architecture/co-location/offline/enterprise_multi_tier_realistic.sh
#
#   # 自定义参数:
#   TRACE_FILE=my_trace.csv RUN_ID=my_run bash examples/architecture/co-location/offline/enterprise_multi_tier_realistic.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

# ============================================================
# 模型与硬件
# ============================================================
MODEL_NAME="${MODEL_NAME:-llama3.3-70b}"
DEVICE="${DEVICE:-h200}"
SYS_ARCH="${SYS_ARCH:-co-location}"
CC_BACKEND="${CC_BACKEND:-analytical}"
NUM_REPLICAS="${NUM_REPLICAS:-1}"
ATTN_TP="${ATTN_TP:-1}"
PP="${PP:-1}"

# ============================================================
# 多层 KV Cache 存储 (企业级)
# ============================================================
MTS_TOPOLOGY="${MTS_TOPOLOGY:-hbm_dram_ssd}"
MTS_DRAM_CAPACITY_GB="${MTS_DRAM_CAPACITY_GB:-200.0}"
MTS_SSD_CAPACITY_GB="${MTS_SSD_CAPACITY_GB:-2000.0}"
MTS_HOST_LINK_BW="${MTS_HOST_LINK_BW:-32.0}"
MTS_SSD_READ_BW="${MTS_SSD_READ_BW:-7.0}"
MTS_SSD_WRITE_BW="${MTS_SSD_WRITE_BW:-5.0}"

# ============================================================
# Trace 配置
# ============================================================
TRACE_FILE="${TRACE_FILE:-$REPO_ROOT/examples/fixtures/multi_tier_gc_probe_trace.csv}"
TRACE_MAX_TOKENS="${TRACE_MAX_TOKENS:-128}"

# ============================================================
# 调度器
# ============================================================
REPLICA_SCHEDULER="${REPLICA_SCHEDULER:-vllm_v1}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
# HBM 256 blocks = ~8 MB with 1B model, ~131 MB with 70B model
# 足够单个请求但不足所有 session prefix → 触发 eviction
NUM_BLOCKS="${NUM_BLOCKS:-256}"
MAX_TOKENS_IN_BATCH="${MAX_TOKENS_IN_BATCH:-4096}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-16}"

# ============================================================
# 输出
# ============================================================
METRICS_OUTPUT_DIR="${METRICS_OUTPUT_DIR:-$REPO_ROOT/outputs/enterprise_sim}"
RUN_ID="${RUN_ID:-enterprise_multi_tier_$(date +%Y%m%d_%H%M%S)}"
TRACE_OUTPUT_FILE="${TRACE_OUTPUT_FILE:-enterprise_op_traces.jsonl}"
GROUND_TRUTH_FILE="${GROUND_TRUTH_FILE:-enterprise_ground_truth.jsonl}"

# ============================================================
# 校验
# ============================================================
if [ "$SYS_ARCH" != "co-location" ]; then
  echo "ERROR: only SYS_ARCH=co-location supported" >&2
  exit 2
fi
if [ ! -f "$TRACE_FILE" ]; then
  echo "ERROR: Trace file not found: $TRACE_FILE" >&2
  echo "Available traces:" >&2
  ls examples/fixtures/*trace*.csv 2>/dev/null || echo "  (none)" >&2
  exit 2
fi

# ============================================================
# 运行
# ============================================================
cat <<EOF
================================================================================
  企业级多层 KV Cache 真实场景仿真
================================================================================
模型:    $MODEL_NAME | 设备: $DEVICE | 副本: $NUM_REPLICAS
存储:    $MTS_TOPOLOGY | DRAM=${MTS_DRAM_CAPACITY_GB}GB | SSD=${MTS_SSD_CAPACITY_GB}GB
链路:    主机=${MTS_HOST_LINK_BW}GB/s | SSD读=${MTS_SSD_READ_BW}GB/s | SSD写=${MTS_SSD_WRITE_BW}GB/s
优化:    GDS=off | Prefetch=off | AsyncLoad=off | GC=off
Trace:   $TRACE_FILE (max_tokens=$TRACE_MAX_TOKENS)
调度器:  $REPLICA_SCHEDULER | block=$BLOCK_SIZE | HBM=${NUM_BLOCKS}blocks | chunked_prefill=on | prefix_cache=on
输出:    $METRICS_OUTPUT_DIR/$RUN_ID
================================================================================
EOF

CMD=(
  "$PYTHON_BIN" -m frontier.main
  --simulation_mode offline --log_level warning
  --sys_arch "$SYS_ARCH" --cc_backend_config_type "$CC_BACKEND"
  --cluster_config_num_replicas "$NUM_REPLICAS"
  --cluster_scheduler_config_type sticky_round_robin
  --replica_config_model_name "$MODEL_NAME" --replica_config_device "$DEVICE"
  --replica_config_attn_tensor_parallel_size "$ATTN_TP"
  --replica_config_num_pipeline_stages "$PP"
  --replica_scheduler_config_type "$REPLICA_SCHEDULER"
  --vllm_v1_scheduler_config_max_tokens_in_batch "$MAX_TOKENS_IN_BATCH"
  --vllm_v1_scheduler_config_long_prefill_token_threshold "$LONG_PREFILL_THRESHOLD"
  --vllm_v1_scheduler_config_block_size "$BLOCK_SIZE"
  --vllm_v1_scheduler_config_num_blocks "$NUM_BLOCKS"
  --vllm_v1_scheduler_config_enable_prefix_caching
  --vllm_v1_scheduler_config_enable_chunked_prefill
  --request_generator_config_type trace_replay
  --trace_request_generator_config_trace_file "$TRACE_FILE"
  --trace_request_generator_config_max_tokens "$TRACE_MAX_TOKENS"
  --multi_tier_storage_config_topology "$MTS_TOPOLOGY"
  --multi_tier_storage_config_dram_capacity_gb "$MTS_DRAM_CAPACITY_GB"
  --multi_tier_storage_config_ssd_capacity_gb "$MTS_SSD_CAPACITY_GB"
  --multi_tier_storage_config_host_link_bandwidth_gbps_override "$MTS_HOST_LINK_BW"
  --multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps "$MTS_SSD_READ_BW"
  --multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps "$MTS_SSD_WRITE_BW"
  --multi_tier_storage_config_offload_prompt_only
  --no-multi_tier_storage_config_gds_enabled
  --no-multi_tier_storage_config_enable_prefetch
  --no-multi_tier_storage_config_enable_async_load
  --no-multi_tier_storage_config_enable_gc
  --metrics_config_output_dir "$METRICS_OUTPUT_DIR"
  --metrics_config_run_id "$RUN_ID"
  --metrics_config_write_metrics
  --metrics_config_store_request_metrics
  --metrics_config_store_batch_metrics
  --no-metrics_config_store_plots
  --metrics_config_enable_chrome_trace
  --metrics_config_write_json_trace
  --metrics_config_enable_op_level_tracing
  --metrics_config_trace_output_file "$TRACE_OUTPUT_FILE"
  --metrics_config_enable_metrics_ground_truth_trace
  --metrics_config_metrics_ground_truth_trace_file "$GROUND_TRUTH_FILE"
  --random_forrest_execution_time_predictor_config_enable_dummy_mode
  --random_forrest_execution_time_predictor_config_dummy_execution_time_ms 1.0
)

echo "启动仿真..."
if "${CMD[@]}"; then
  ACTUAL_DIR=$(find "$METRICS_OUTPUT_DIR" -maxdepth 3 -type d -name "$RUN_ID" 2>/dev/null | head -1)
  [ -z "$ACTUAL_DIR" ] && ACTUAL_DIR="$METRICS_OUTPUT_DIR"

  echo ""
  echo "======================================================================"
  echo "  仿真完成! 输出: $ACTUAL_DIR"
  echo "======================================================================"
  echo ""
  echo "输出文件:"
  for f in request_metrics.csv system_metrics.json chrome_trace.json cluster.json "$TRACE_OUTPUT_FILE" "$GROUND_TRUTH_FILE"; do
    [ -f "$ACTUAL_DIR/$f" ] && echo "  ✓ $f" || echo "  ✗ $f (absent)"
  done
  echo ""
  echo "结果分析:"

  # Prefix cache 统计
  .venv/Scripts/python -c "
import csv
with open('$ACTUAL_DIR/request_metrics.csv') as f:
    reader = csv.DictReader(f)
    rows = list(reader)
total = len(rows)
hits = sum(1 for r in rows if float(r.get('request_prefix_cache_hit_blocks',0)) > 0)
kv_load = sum(1 for r in rows if float(r.get('ttft_kv_tier_load',0)) > 0)
kv_store = sum(1 for r in rows if float(r.get('tpot_kv_tier_store',0)) > 0)
print(f'  总请求: {total}')
print(f'  Prefix Cache 命中 (>0 blocks): {hits}/{total}')
print(f'  KV Tier Load (>0ms): {kv_load}/{total}')
print(f'  KV Tier Store (>0ms): {kv_store}/{total}')
" 2>/dev/null

  # KV 传输事件
  .venv/Scripts/python -c "
import json
events = []
with open('$ACTUAL_DIR/$TRACE_OUTPUT_FILE') as f:
    for line in f:
        d = json.loads(line.strip())
        if 'KV' in d.get('type','') or 'kv_tier' in d.get('name',''):
            events.append(d)
total_bytes = sum(e.get('meta',{}).get('store_size_bytes',0) for e in events)
print(f'  KV Transport 事件: {len(events)}')
print(f'  总传输数据量: {total_bytes/1e6:.2f} MB')
for e in events:
    ts = e.get('ts_start',0)
    dur = e.get('duration_ms',0)
    sz = e.get('meta',{}).get('store_size_bytes',0)
    print(f'    t={ts:10.3f}ms  {e[\"name\"]:20s}  dur={dur:.3f}ms  size={sz/1e6:.2f} MB')
" 2>/dev/null

  echo ""
  echo "Chrome Trace 查看: https://ui.perfetto.dev → 加载 chrome_trace.json"
else
  exit_code=$?
  echo "仿真失败 (exit code: $exit_code)" >&2
  exit "$exit_code"
fi
