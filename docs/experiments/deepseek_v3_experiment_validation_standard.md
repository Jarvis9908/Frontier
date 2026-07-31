# DeepSeek-V3 SSD 实验标准验证输出流程

## 目的

`op_chrome_trace.json` 是本实验的强制验收产物，用于在 Chrome Trace 或
Perfetto 中观察计算、通信、KV load/store 和 SSD GC 的时间关系。指标 CSV
通过但 trace 验证失败的 run 不得进入正式统计。

该 trace 表示仿真器预测的离散事件过程，不是 NPU 或 SSD 的实测硬件 trace。

## 每个 run 的强制输出

每个正式 run 至少应生成：

- `request_metrics.csv`
- `system_metrics.json`
- `op_traces.jsonl`
- `op_chrome_trace.json`
- `op_chrome_trace_validation.json`
- `sensitivity_entry.json`（敏感性实验，记录命令指纹）

整个实验批次还应生成：

- `command_manifest.json`
- `op_chrome_trace_validation_summary.json`

`deepseek_v3_ssd_gc_experiment.py` 已固定启用：

```text
--metrics_config_enable_chrome_trace
--metrics_config_enable_op_level_tracing
```

仿真结束后脚本会立即校验 trace；任一 run 失败时停止后续实验并返回非零
退出码。

## 自动验收标准

### 文件与 Chrome Trace 结构

1. `op_chrome_trace.json` 必须存在并能解析为 JSON。
2. 根对象必须包含非空的 `traceEvents` 数组。
3. 每个事件必须包含 `name/cat/ph/ts/dur/pid/tid/args`。
4. 本实验的 op trace 使用 Chrome complete event，因此 `ph` 必须为 `X`。
5. `ts` 必须有限且非负，`dur` 必须有限且大于 0。
6. `pid/tid` 必须为非负整数。

### 事件覆盖

所有 run 默认必须包含：

- `COMPUTE`
- `KV_STORE`

GC-on run 默认额外必须包含：

- `GC`

用于验证 SSD below-hit 和 Prefix replay 的实验必须增加：

```text
--require-kv-load-event
```

从而强制包含 `KV_LOAD`。如果实验目的需要验证某种通信，还应通过
`--trace-required-categories COMPUTE,COMM,KV_STORE` 强制包含 `COMM`。

### 事件元数据

- `COMPUTE/COMM`：必须能关联 request、模型和并行上下文。
- `KV_LOAD`：必须记录请求、字节数、带宽时延、GC/队列等待、DP ID 和
  GDS 状态。
- `KV_STORE`：必须记录请求、字节数、带宽时延、GC/队列等待和 DP ID。
- `GC`：必须记录 stall、触发阈值、触发时写计数、队列深度和 DP ID。

时间戳未按数组顺序排列只产生 warning，因为 Chrome/Perfetto 支持乱序事件；
字段缺失、非法 duration 或缺少必需类别均为失败。

## 标准运行流程

1. 生成或选择带稳定 `session_id/block_hash_ids` 的 workload trace。
2. 运行实验脚本；每个 run 自动生成 `op_chrome_trace.json`。
3. 实验脚本自动生成单 run 验证报告。
4. 只有所有单 run 均通过时才生成状态为 `pass` 的批次汇总。
5. 检查 `completed_requests == total_requests`；未完成请求的 run 失败。
6. 断点续跑时检查命令指纹；参数变化后的旧结果不得复用。
7. 用 Perfetto 打开各 run 的 `op_chrome_trace.json` 做人工流程复核。
8. 人工复核通过后，才运行 TTFT/吞吐等统计分析。

独立复核已有 trace：

```powershell
.\.venv\Scripts\python.exe `
  scripts\validate_deepseek_v3_op_chrome_trace.py `
  outputs\<experiment>\deepseek_v3\online_serving\<run>\op_chrome_trace.json `
  --required-categories COMPUTE,KV_LOAD,KV_STORE,GC
```

## 人工流程复核清单

在 Perfetto 中至少检查：

1. prefill/decode 的 COMPUTE 与 COMM 顺序符合模型层执行顺序。
2. Prefix SSD below-hit 时，`KV_LOAD` 位于相关 compute batch 放行之前。
3. layer-wise on 时只掩盖正常传输部分，不掩盖 GC/media queue wait。
4. `KV_STORE` 与后续推理计算能够异步重叠，而不是阻塞计算主路径。
5. GC-on 组存在 `GC` span，并且受影响 KV I/O 的等待与 GC 窗口一致。
6. GC-off 组不存在 `GC` span。
7. `gds_enabled`、`dp_id`、request IDs 与对应实验配置一致。
8. trace 中观察到的关键等待量能与 `request_metrics.csv` 的
   `ttft_kv_tier_load_*` 分解互相解释。

人工复核应记录 run ID、复核人、日期、结论和异常截图/说明。机器校验通过
不等于事件因果一定正确，人工时间线复核仍是正式实验的必要步骤。

## 2026-07-31 验证样例

使用 17-session 确定性重放轨迹运行 SSD-A 的
`GC off/on × layer-wise off/on` 四组：

| GC | layer-wise | events | 必需事件计数 | 结果 |
|---:|---:|---:|---|---|
| off | off | 982 | COMPUTE=649, KV_STORE=17, KV_LOAD=1 | pass |
| off | on | 982 | COMPUTE=649, KV_STORE=17, KV_LOAD=1 | pass |
| on | off | 1050 | COMPUTE=649, KV_STORE=17, KV_LOAD=1, GC=68 | pass |
| on | on | 1050 | COMPUTE=649, KV_STORE=17, KV_LOAD=1, GC=68 | pass |

该样例使用缩短 GC 触发阈值和固定 30 ms stall，只用于验证输出与因果观察
流程，不属于设备性能数据。
