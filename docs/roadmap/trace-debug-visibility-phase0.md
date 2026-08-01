# Phase 0 详细设计与实施方案 —— 统一 trace 数据模型与采集增强

> 状态：已完成（2026-08-01 验收通过）  
> 日期：2026-08-01  
> 上级计划：[trace-debug-visibility-plan.md](./trace-debug-visibility-plan.md)  
> 开发模式：本阶段先按本文档实施，开发完成后按“第 7 节验收流程”逐项验收。

## 0. 验收结果（2026-08-01）

### 自动化测试

```text
tests/unit/test_trace_schema_io.py + tests/unit/test_trace_structured_run.py
6 passed in 1.40s
回归测试（kv transfer contract / pd guard / op trace utils / attention trace mapping）
59 passed in 1.27s
```

### 真实仿真验收（32 请求、真实预测器、H800/Llama-2-7B）

产物：`outputs/examples/co-location/online-prod/llama2_7b_dense_example/online_serving/structured_trace_phase0/frontier_trace.jsonl`

| 检查项 | 结果 |
|--------|------|
| 文件规模 | 74.4 MB，102,212 条记录（69,935 span + 32,276 event） |
| span 类型分布 | OP 53,829 / COMM 10,716 / STAGE 5,358 / REQUEST 32 |
| REQUEST span == 请求数 | ✅ 32 |
| STAGE 数 == ledger 行数 | ✅ 5,358 == 5,358 |
| OP/COMM 均有父 STAGE | ✅ 缺失 0 |
| STAGE dur == 子 span 之和 | ✅ 不一致 0 |
| EVENT 因果无悬空 | ✅ dangling producer 0、missing children 0 |
| 单位修正 | ✅ stage attrs `model_time_ms` 与 `dur_ms` 一致（0 处不一致） |
| 默认关闭零产物 | ✅ `trace_off` 运行不产生 trace 文件 |

### 0.1 跨架构验收矩阵（补充验收）

单模型验收只覆盖 dense 路径，无法证明 MoE / MLA / 共享专家 / FP8 等架构分支的
span 发射与事件因果正确。补充矩阵如下：

**A 组：真实预测器（non-dummy，验证训练 + 预测 + trace 全链路）**

| # | 模型 | 架构族 | 设备 | 覆盖点 |
|---|------|--------|------|--------|
| A1 | llama2_7b_dense_example | Dense Llama | h800 | 基线（已通过） |
| A2 | Llama-3.1-405B-Instruct-FP8 | Dense FP8 | h800 | FP8 量化、超大模型 |
| A3 | Phi-tiny-MoE-instruct | PhiMoE | h800 | MoE 路由/分组 GEMM |
| A4 | Qwen3-30B-A3B-tiny | Qwen3 MoE | h800 | MoE + 混合 batch attention |
| A5 | qwen3-a3b-30b-moe | Qwen3 MoE（生产规模） | a800 | 大数据量训练 + MoE |
| A6 | qwen3-next-80b-a3b-instruct-reduced-l2 | Qwen3Next（MLA） | h800 | MLA 算子族 |
| A7 | step-moe-noquant-small | Step3（共享专家） | h800 | share_expert 算子族 |

**B 组：dummy 模式（无完整 profiling 数据，验证 trace 结构跨全部注册架构）**

| # | 模型 | 架构族 | 覆盖点 |
|---|------|--------|--------|
| B1 | deepseek-v3 | DeepSeek-V3 | MLA + MoE 组合 |
| B2 | mixtral_8x7b_moe | Mixtral | 经典 MoE |
| B3 | qwen2_moe_example | Qwen2 MoE | 旧 MoE 配置兼容 |
| B4 | Qwen3-235B-A22B__layers96 | Qwen3 MoE | 超大 MoE 层数 |
| B5 | Step2Mini-tiny | Step2 | 共享专家另一族 |
| B6 | Llama-3.2-1B-Instruct | Dense Llama | 小 dense 变体 |

**每轮统一校验项**：

1. 仿真不崩溃，trace 文件存在；
2. REQUEST span == 请求数；
3. STAGE 数 == `frontier_stage_batch_ledger.jsonl` 行数；
4. OP/COMM span 的 parent 均存在；
5. EVENT 因果无悬空 producer / child；
6. 架构特有算子出现（MoE：`moe_gating_*`/`moe_grouped_gemm`；MLA：`attn_mla_*`；
   共享专家：`share_expert_*`；FP8：op attrs `precision_op` 含 FP8）。

### 0.2 跨架构验收结果（2026-08-01）

统一校验脚本：`outputs/acceptance/validate_matrix.py`（11 个运行，全部通过结构不变量：
REQUEST 数正确、STAGE == ledger 行数、OP/COMM 父 span 缺失 0、事件因果悬空 0）。

| 运行 | 结果 | 架构特有算子 |
|------|------|-------------|
| A1 llama2_7b_dense_example（real） | ✅ | 无（dense 正确） |
| A2 Llama-3.1-405B-Instruct-FP8 | ✅（dummy + h200） | 无（dense） |
| A3 Phi-tiny-MoE-instruct（real） | ✅ | moe_gating_linear / routing_topk / grouped_gemm / shuffling |
| A4 Qwen3-30B-A3B-tiny（real, EP2） | ✅ | 上述 + expert_parallel_allreduce(+wait) |
| A5 qwen3-a3b-30b-moe | ⚠️ 数据元数据缺失，未跑通 | — |
| A6 qwen3-next-80b（real） | ✅ | MoE + share_expert_act/down/up（线性注意力混合，非 MLA） |
| A7 step-moe-noquant-small | ⚠️ 数据缺 mlp_* 列，预测期 KeyError | — |
| B1 deepseek-v3（dummy） | ✅（修复配置后可实例化） | 无（回落 generic dense，见发现 2） |
| B2 mixtral_8x7b_moe（dummy） | ✅ | MoE 4 件套 + moe_tp allreduce |
| B3 qwen2_moe_example（dummy） | ✅ | MoE + share_expert |
| B4 Qwen3-235B-A22B（dummy, EP8） | ✅ | MoE + expert_parallel_alltoall_dispatch/combine |
| B5 Step2Mini-tiny（dummy） | ✅ | MoE + share_expert |
| B6 Llama-3.2-1B-Instruct（dummy） | ✅ | 无（dense） |

### 0.3 跨架构验收发现（非 trace 缺陷，属既有支持缺口）

1. **deepseek-v3.json 配置损坏**：`quantization_config` 声明 block-wise FP8 但缺少
   `is_checkpoint_fp8_serialized`，导致模型无法实例化。已补 `true`（符合
   `QuantizationConfig.__post_init__` 的 stepfun-vllm 约束）后可以运行。
2. **deepseek-v3 未激活 MoE/MLA 路径**：修复后仍以 generic dense 运行（trace 里是
   `mlp_*` 而非 `moe_*`/`attn_mla_*`），说明模型注册/解析尚未把 DeepSeek-V3 的
   MoE+MLA 字段映射到运行时配置。MLA 的 trace 发射逻辑由单元测试覆盖
   （`test_mla_stage3_online_trace_builder.py`、`test_attention_trace_mapping.py`、
   `test_op_trace_utils.py`），但缺少端到端 MLA 模型用例。
3. **qwen3-next 为线性注意力混合架构**（`linear_*` 字段），不是 MLA；无 MLA 算子属正常。
4. **a800/qwen3-a3b-30b-moe 数据缺 `model_architecture_profile` 列**，需先跑
   `python -m frontier.profiling.migrate_csv_metadata`（本阶段未迁移，避免猜元数据）。
5. **h800/step-moe-noquant-small 数据缺 `time_stats.mlp_up_proj/down_proj/act.median` 列**，
   预测时 `KeyError: 'mlp_up_proj'`；数据集契约缺口。
6. **Llama-3.1-405B-Instruct-FP8**：真实预测器训练在默认多线程下触发 loky worker OOM，
   单线程过慢；且 kv_heads=8 限制 TP 最大为 8，FP16 参数分片 100GB 超 80GB 设备，
   只能用 H200（141GB）+ dummy 完成 trace 结构验收。

## 1. 目标与范围

### 1.1 目标

1. 建立唯一的 trace 中间表示（span 树 + DES 事件因果 + 请求生命周期）；
2. 仿真运行期间产出统一 JSONL 文件 `frontier_trace.jsonl`；
3. 现有输出（`op_traces.jsonl`、`event_trace.json`、`chrome_trace.json`、ledger 等）保持完全不变；
4. 新功能默认关闭，关闭时仿真行为与性能零影响。

### 1.2 范围（做）

- 新增 `frontier/trace/` 包：schema / io / recorder；
- 采集点：stage/op span、DES 事件因果、请求生命周期 span、KV transfer span；
- `MetricsConfig` 新增两个配置项；
- `ClusterEventLogger` 日志补充仿真时间（小改）；
- 单元测试 + 集成测试 + 真实仿真验收。

### 1.3 非目标（本阶段不做）

- 标准格式导出（Phase 1）；
- HTML 报告与回放（Phase 2）；
- query / check / diff CLI（Phase 3）；
- 动态断点调试（Phase 4）；
- BATCH 独立 span 与 REQUEST 的 prefill/decode 子阶段 span（数据已进 attrs，结构留待后续阶段）。

## 2. 数据模型（v1）

### 2.1 文件结构

`frontier_trace.jsonl`，每行一个 JSON 对象，首行为 meta：

```jsonc
// 第一行
{"type":"meta","version":1,"simulation_info":{...},"created_at":123.4}
// 之后每行是 span 或 event
{"type":"span","span":{...}}
{"type":"event","event":{...}}
```

### 2.2 SpanRecord

| 字段 | 类型 | 说明 |
|------|------|------|
| `span_id` | str | 全局唯一，规则见 2.4 |
| `parent_span_id` | str \| null | 父 span |
| `kind` | str | `REQUEST` / `STAGE` / `OP` / `COMM` / `TRANSFER` |
| `name` | str | 算子名或阶段名 |
| `ts` | float | 仿真时间起点（秒） |
| `dur_ms` | float | 时长（毫秒） |
| `cluster` | str \| null | 集群名（MONOLITHIC/PREFILL/...） |
| `replica_id` | int \| null | 副本 |
| `stage_id` | int \| null | 流水线阶段 |
| `layer_id` | int \| null | 层（per-layer 展开时有效） |
| `batch_id` | int \| null | 批次 |
| `request_ids` | list[str] \| null | 关联请求 |
| `target_cluster` | str \| null | 仅 TRANSFER |
| `attrs` | dict | 元数据（token/shape/并行上下文/请求状态等） |
| `status` | str | 固定 `complete`（本阶段所有 span 均为完成后落盘） |

### 2.3 EventRecord

| 字段 | 类型 | 说明 |
|------|------|------|
| `event_id` | int | BaseEvent.id |
| `time` | float | 仿真时间 |
| `event_type` | str | 事件类名（如 `RequestArrivalEvent`） |
| `producer_event_id` | int \| null | 产生本事件的父事件 id（初始事件为 null） |
| `produced_event_ids` | list[int] | 本次处理产生的新事件 id |
| `handle_duration_ms` | float | 事件处理 wall-clock 耗时（毫秒） |
| `attrs` | dict | `event.to_dict()` 全量字段 |

### 2.4 span_id 规则

| span | 规则 | 示例 |
|------|------|------|
| REQUEST | `req:{request_id}` | `req:42` |
| STAGE | `stage:{cluster}:{replica}:{batch_id}:{stage_id}` | `stage:MONOLITHIC:0:123:0` |
| OP / COMM | `op:{cluster}:{replica}:{batch_id}:{stage_id}:{seq}` | `op:MONOLITHIC:0:123:0:7` |
| TRANSFER | `transfer:{source_cluster}:{batch_id}:{seq}` | `transfer:PREFILL:55:0` |

`seq` 为 stage 内发射序号（从 0 递增，与 cursor 顺序一致）。

### 2.5 时间语义

- OP/COMM span 的时间与现有 `op_traces.jsonl` 完全一致：cursor 串行排布（预测语义，非真实并行）；
- STAGE span 的 `dur_ms` = 其子 OP/COMM span 时长之和（保证 Phase 3 不变量 #1 自洽）；
  `attrs` 中另存 `model_time_ms` / `total_time_ms` 供对照；
- REQUEST span：`ts` = `arrived_at`，`dur_ms` = `e2e_time * 1000`，attrs 含 prefill/decode/ttft/tpot 关键时间点。

## 3. 采集点设计

| 采集点 | 位置 | 时机 | 产出 |
|--------|------|------|------|
| STAGE + OP/COMM span | `MetricsStore.on_replica_stage_schedule` → `_emit_op_level_traces` | 每个 batch-stage 调度执行时 | STAGE 1 个 + 子 OP/COMM 若干（保留 cursor 语义与 per-layer 展开） |
| REQUEST span | `MetricsStore.on_request_arrival`（缓存起点）+ `_on_request_end`（落盘） | 请求完成时写完整 span | REQUEST 1 个/请求 |
| EVENT record | `Simulator._run_sequential` 事件循环 | 每个事件处理完成时 | EVENT 1 条/事件，含因果链 |
| TRANSFER span | `MetricsStore.on_kv_cache_transfer_start` | KV 传输开始时 | TRANSFER 1 个/次传输 |
| ClusterEventLogger | `Simulator._run_sequential` 日志调用点 | 事件起止 | 日志行补充 `sim_time`/`event_time` |

### 3.1 stage/op 采集（复用现有发射循环）

`_emit_op_level_traces` 现有循环不动；在其 `emit()` 闭包内增加分支：

- 若 `self._trace_recorder` 存在 → 同时发射 OP/COMM span（`parent_span_id` = 本 stage span id）；
- 循环结束后若 recorder 存在 → 发射 STAGE span（`dur_ms` = cursor 增量，attrs 带 model/total time）。

`stage_id` 取 `batch_stage.pipeline_stage`；`request_ids` 沿用现有参数。

### 3.2 事件因果

`Simulator` 维护 `self._event_producer_map: Dict[int, Optional[int]]`：

- 初始事件（`_init_event_queue` / `_add_event` 的其他调用）：无 producer（null）；
- `_run_sequential` 中：`new_events = event.handle_event(...)` 后，对每个新事件记录
  `producer = event.id`，并随 EVENT record 写入 `produced_event_ids`；
- 事件被弹出处理时：从 map 取 producer 写入 EVENT record，然后 `handle_duration_ms` 记录处理耗时。

并行集群路径（`enable_parallel_clusters` + PDD）仍被 release guard 挡住，本阶段只接入顺序事件循环；
未来并行路径启用时按同样模式接入。

### 3.3 请求生命周期

REQUEST span 在 `_on_request_end` 落盘，字段从 `request` 对象读取：
`arrived_at`、`prefill_completed_at`、`decode_first_token_completed_at`、`completed_at`、
`ttft`、`tpot`、`e2e_time`、token 数、等待时间。幂等：与 `_end_metrics_recorded` 同路径，天然去重。

## 4. 配置项

`MetricsConfig` 新增：

```python
enable_structured_trace: bool = field(
    default=False,
    metadata={"help": "Write unified structured trace (spans + events)."},
)
structured_trace_output_file: str = field(
    default="frontier_trace.jsonl",
    metadata={"help": "Output filename for the unified structured trace."},
)
```

`structured_trace_output_file` 在 `MetricsConfig.__post_init__` 用 `validate_output_filename` 校验。
CLI 形态：`--metrics_config_enable_structured_trace`、
`--metrics_config_structured_trace_output_file <name>`。

## 5. 文件改动清单

### 新增

| 文件 | 内容 |
|------|------|
| `frontier/trace/__init__.py` | 包导出 |
| `frontier/trace/schema.py` | `TraceHeader` / `SpanRecord` / `EventRecord` + `to_dict` |
| `frontier/trace/io.py` | `TraceFileWriter`（缓冲/批量写/线程安全）、`TraceFileReader`（迭代解析） |
| `frontier/trace/recorder.py` | `TraceRecorder`（统一入口：`record_span` / `record_event` / `flush` / `close`） |
| `tests/unit/test_trace_schema_io.py` | schema/io 单测 |
| `tests/unit/test_trace_structured_run.py` | dummy 小仿真端到端结构验证 |

### 修改

| 文件 | 改动 |
|------|------|
| `frontier/config/config.py` | MetricsConfig 两个新字段 + `__post_init__` 校验 |
| `frontier/metrics/metrics_store.py` | `__init__` 增 `trace_recorder` 参数；`_emit_op_level_traces` 增结构化分支；`_on_request_end` 写 REQUEST span；`on_kv_cache_transfer_start` 写 TRANSFER span |
| `frontier/simulator.py` | 初始化/关闭 recorder；事件因果 map；EVENT record 写入；ClusterEventLogger 日志补 sim_time |

## 6. 实施步骤

| # | 任务 | 完成标志 |
|---|------|---------|
| 1 | `frontier/trace/` 包：schema / io / recorder | 单测通过（round-trip、flush、reader） |
| 2 | MetricsConfig 新字段 + 校验 | 配置可解析、非法文件名报错 |
| 3 | metrics_store 接入 recorder 参数与 stage/op 发射 | 开启后生成 STAGE/OP span |
| 4 | simulator 事件因果 + EVENT record + recorder 生命周期 | EVENT 链完整、无泄漏（close 一次） |
| 5 | REQUEST span + TRANSFER span | 请求/传输 span 落盘 |
| 6 | ClusterEventLogger 时间补全 | 日志行含 sim_time |
| 7 | 单元 + 集成测试 | pytest 全绿 |
| 8 | 真实仿真验收（第 7 节） | 验收清单全过 |

## 7. 验收流程

### 7.1 自动化

```bash
python -m pytest tests/unit/test_trace_schema_io.py tests/unit/test_trace_structured_run.py -q
```

集成测试内容（dummy 小仿真，2 请求）：
- 产出 `frontier_trace.jsonl`，首行是 meta；
- REQUEST span 数 = 请求数；
- STAGE span 数 > 0 且每个 STAGE 有 ≥1 个子 OP/COMM span；
- 每个 EVENT 的 `producer_event_id` 要么为 null 要么在文件中存在；
- 关闭开关时目录不产生该文件。

### 7.2 真实仿真验收（手工执行）

1. 用现有生产仿真配置（dummy 关闭、真实预测器）加 `--metrics_config_enable_structured_trace`，
   关 plots，跑 32 请求；
2. 用 Python 脚本统计：
   - 行数、span 类型分布；
   - REQUEST span == 32；
   - STAGE 数量与 `frontier_stage_batch_ledger.jsonl` 行数一致（同一次运行）；
   - 事件因果：抽查一个 `RequestArrivalEvent` 的 produced 链；
3. 对比开启/关闭开关两次运行的 `system_metrics.json` 关键指标一致（验证零行为影响）。

### 7.3 验收清单（DoD）

- [ ] 统一 JSONL 结构符合 2.1–2.5；
- [ ] OP span 均有父 STAGE span；
- [ ] STAGE 数量与 ledger 行数一致；
- [ ] REQUEST span 完整（arrival→completion 时间单调）；
- [ ] EVENT 因果无悬空 producer；
- [ ] 默认关闭时无任何新文件、行为不变；
- [ ] 旧输出文件（op_traces/event_trace/chrome_trace/ledger）格式不变；
- [ ] 自动化测试全绿。

## 8. 风险与回滚

| 风险 | 缓解 |
|------|------|
| 侵入核心路径 | 全部改造挂在 `enable_structured_trace=False` 默认分支后；开关关闭时代码路径仅多一次布尔判断 |
| 大仿真内存/IO 开销 | recorder 缓冲 + 批量写；REQUEST span 仅完成时落盘；后续可加采样 |
| 事件因果漏记 | 初始事件 producer 为 null 合法；`_add_events` 仅在事件循环一处接因果 |
| 与现有 op trace 语义漂移 | OP span 直接复用现有 cursor/emit 数据，不改预测语义 |

回滚：删除 `frontier/trace/` 包并还原三个修改文件即可；无迁移成本。
