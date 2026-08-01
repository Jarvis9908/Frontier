# Frontier 仿真 Trace 可观测 / 回放 / 调试体系 —— 实施规划

> 状态：已完成（2026-08-01 收尾）  
> 日期：2026-08-01  
> 定位：`docs/roadmap/README.md` 下的专项实施计划，作为本功能开发的唯一追踪文档。

> **完成情况**：Phase 0/1/3 已完成并验收；Phase 2（静态 HTML 报告）已实现但交互
> 体验未达预期，暂搁置待改进（Perfetto 为主力查看方式）；Phase 4（动态重放与步进
> 调试）为远期项，未启动。

## 1. 最终目标

把 Frontier 的仿真执行过程变成 **“可观察、可回放、可查询、可校验”** 的开发调试平台，
对标 PyTorch Profiler / Perfetto 的体验：

1. 一次仿真产生**统一的结构化 trace**：span 树（请求 → batch → stage → 算子）+ DES 事件因果链 + 请求生命周期；
2. 一键导出**标准格式**（Perfetto / Speedscope / Chrome Trace），无需自研 viewer 即可看时间线；
3. 一键生成**自包含 HTML 报告**：时间轴回放、火焰图、筛选、请求下钻、事件因果视图；
4. 提供 **query / check / diff** CLI：按任意维度查询、自动校验仿真不变量、对比两次运行定位行为差异；
5. （远期）**动态步进调试**：断点、单步、确定性重放，像调试器一样检查仿真中间状态。

最终用户故事：开发者在 Frontier 上加了一个新功能 → 跑一次仿真 → 一条命令打开
交互式时间线确认行为正确；发现可疑时用 `check` 验证不变量、用 `diff` 对比改动前后两次运行，
直接定位到具体事件或算子。

## 2. 目标验证效果（最终验收）

在现有生产仿真配置（`prod_like_dense_online`，128 请求）上开启 trace 后，以下主路径全部可用：

| # | 验收动作 | 预期结果 |
|---|---------|---------|
| V1 | 运行仿真并开启 trace | 输出统一 `frontier_trace.jsonl`（span 树 + 事件因果 + 请求生命周期） |
| V2 | `python -m frontier.trace export` | 生成 Perfetto/Speedscope 文件，浏览器打开可见完整层级时间线、可搜索算子 |
| V3 | `python -m frontier.trace report` | 生成自包含 HTML：时间轴可拖动回放、可按请求/批/算子族筛选、可下钻单个请求的 span 链 |
| V4 | `python -m frontier.trace check` | 不变量全部通过（见 Phase 3 清单）；人为破坏 trace 时必须报错 |
| V5 | `python -m frontier.trace diff runA runB` | 输出两次运行的算子/事件/延迟差异摘要，能直接指出行为变化点 |
| V6 | 性能 | 关闭 trace 时零额外开销；开启时 wall-clock 开销可接受（目标 < 20%，可采样降档） |

## 3. 总体分阶段

| 阶段 | 名称 | 阶段性目标 | 阶段性效果 | 预估工作量 |
|------|------|-----------|-----------|-----------|
| 0 | 统一 trace 数据模型与采集增强 | 建立 span 树 + 事件因果 + 请求生命周期，输出统一 JSONL | 一次仿真产出**一份**结构完整、层级明确的 trace | 3–5 天 |
| 1 | 标准格式导出 | Perfetto / Speedscope / Chrome Trace 导出 + CLI | 浏览器直接查看可交互时间线，零 viewer 开发 | 1–2 天 |
| 2 | 静态 HTML 报告与时间轴回放 | 自包含 HTML 报告（火焰图、时间轴、回放滑块、筛选） | PyTorch Profiler 式体验，不依赖外部服务 | 5–8 天 |
| 3 | 查询 / 校验 / diff CLI | SQLite 查询、不变量检查、两次运行 diff | 自动定位仿真逻辑回归与不变量破坏 | 3–5 天 |
| 4 | 动态重放与步进调试（远期） | 断点、单步、确定性重放 | 像 debugger 一样检查仿真中间状态 | 10+ 天 |

阶段 0 是其余所有阶段的地基；阶段 1、3 收益最高且互相独立；阶段 2 依赖 0 + 1；阶段 4 依赖 0。

## 4. 现状基线（已有资产，尽量复用）

| 现有能力 | 位置 | 复用价值 |
|---------|------|---------|
| `TraceEvent`（type/name/ts/dur/cluster/replica/batch/layer/meta） | `frontier/metrics/trace_store.py` | 已是接近 span 的模型，补 parent/trace_id 即可 |
| `OpTraceContext` / `compute_op_trace_meta` / `build_parallel_context` | `frontier/metrics/op_trace_utils.py` | 算子元数据（shape、token、并行上下文）直接复用 |
| op 级发射逻辑 `_emit_op_level_traces`（cursor 语义、per-layer 展开） | `frontier/metrics/metrics_store.py:447` | 保留，包一层 span 树构建 |
| DES 事件流 `event_trace` + `to_chrome_trace` | `frontier/simulator.py` | 补因果链（producer → produced）与统一事件 span |
| batch-stage 汇总 ledger | `frontier_stage_batch_ledger.jsonl` | 作为 stage span 的对照/校验数据 |
| 请求生命周期 ground truth | `metrics_ground_truth.jsonl`（opt-in） | 构建 REQUEST span 的现成事件 |
| 确定性种子 + checkpoint 基建 | `seed`、`sequential_checkpoint_*` | Phase 4 确定性重放的基础 |

## 5. 阶段详细实施计划

### Phase 0 —— 统一 trace 数据模型与采集增强

**目标**：建立唯一 trace 中间表示；仿真期间产出带层级、因果、请求生命周期的统一 trace 文件；
现有 `op_traces.jsonl` / `event_trace.json` 等旧输出保持不变（向后兼容）。

**交付物**：
- `frontier/trace/` 新包：
  - `schema.py`：`TraceHeader` / `SpanRecord` / `EventRecord` 数据模型（字段：`trace_id`、`span_id`、
    `parent_span_id`、`kind`（REQUEST/BATCH/STAGE/OP/COMM/EVENT/TRANSFER）、`name`、`ts`、`dur_ms`、
    `pid`（replica）、`tid`（stage/layer）、`attrs`、`status`、`causal_parent_event_id`），版本号 v1；
  - `io.py`：JSONL 读写（首行 meta，缓冲 + 批量 flush，线程安全）；
  - `recorder.py`：`TraceRecorder`（统一入口，替代/包装 TraceStore）。
- 采集改造：
  - stage/op span：`_emit_op_level_traces` 中为每个 batch-stage 生成 STAGE span，
    其下挂 COMPUTE/COMM 子 span；span_id 规则 `stage:{cluster}:{replica}:{batch_id}:{stage_id}`；
  - DES 事件因果：simulator 事件循环记录每个事件（id、time、type、`producer_event_id`、
    `produced_event_ids`、处理耗时），EVENT 记录进入同一 trace；
  - 请求生命周期：由 `on_request_arrival` / completion 钩子生成 REQUEST span，
    prefill/decode 阶段作为子 span（复用 ground truth 数据）；
  - KV transfer 事件接入 TRANSFER span；
  - `ClusterEventLogger` 时间戳修复为仿真时间 + event id（或标注 deprecate，统一走 recorder）。
- 配置：`MetricsConfig.enable_structured_trace`（默认 False）+ `structured_trace_output_file`。

**实施步骤**：
1. 新建 `frontier/trace/` 包与 schema/io/recorder；
2. 单测：schema 序列化往返、recorder 缓冲/flush、span 树构建；
3. 在 metrics_store 接入 stage/op span 发射（保留 cursor 语义与 per-layer 展开）；
4. 在 simulator 事件循环接入事件因果记录；
5. 接入请求生命周期 span 与 TRANSFER span；
6. 加配置项并接通 `frontier.main`；
7. 用生产仿真配置跑一次，验证输出结构。

**完成定义（DoD）**：
- 一次仿真产出 `frontier_trace.jsonl`，其中：每个 OP span 有父 STAGE span；
  STAGE 数量与 ledger 行数一致；REQUEST span 生命周期完整；EVENT 因果链无悬空 producer；
- 关闭开关时行为与现在完全一致（旧输出不变）；
- `tests/unit/test_trace_*.py` 通过。

**风险**：侵入 metrics_store/simulator 核心路径 → 所有改造默认关闭，开启时才走新路径；
用现有生产仿真回归验证。

### Phase 1 —— 标准格式导出

**目标**：一行命令把统一 trace 导出为业界标准 viewer 可直接打开的格式。

**交付物**：
- `frontier/trace/export/`：
  - `perfetto.py`：Chrome Trace Format v2（STAGE/OP → `ph:"X"`，pid=replica、tid=stage/layer、
    `cat`=算子族；EVENT → `ph:"i"` 瞬时事件，args 带事件 id/type/producer；REQUEST → async span）；
  - `speedscope.py`：Speedscope JSON（火焰图，frames 带算子名与 meta）；
  - `csv.py`：span 明细表（便于 Excel/脚本继续处理）。
- CLI：`python -m frontier.trace export <run_dir> [--format perfetto|speedscope|csv|all] [--output dir]`。

**实施步骤**：
1. 实现三个 exporter（只读统一 trace，纯函数，便于测试）；
2. `frontier/trace/__main__.py`（argparse 子命令 export）；
3. 单元测试：合成 trace fixture → 导出 → 结构断言（spans 数量、层级、字段类型）；
4. 文档：`docs/cli/README.md` 增加 trace 章节。

**完成定义（DoD）**：
- Perfetto 打开导出文件可见完整层级并可按名字搜索算子；
- Speedscope 火焰图正确反映热点算子；
- 导出过程不修改原 trace 文件。

### Phase 2 —— 静态 HTML 报告与时间轴回放

**目标**：生成自包含 HTML 报告（单文件、无外部 CDN），提供 PyTorch Profiler 式交互。

**交付物**：
- `frontier/trace/report/`：
  - `builder.py`：读统一 trace → 构建内存索引（按时间 / 请求 / batch / 算子族 / 事件）→ 序列化为页面内 JSON；
  - `template.html`：单文件模板（内嵌 CSS/JS，数据由 builder 注入）。
- 报告视图：
  - 概览：请求数、仿真时长、吞吐、算子族耗时占比；
  - 请求表：搜索、排序、点击下钻单个请求的完整 span 链；
  - 火焰图（canvas 自绘或轻量 d3 本地实现）；
  - 时间轴：按 replica/stage 分轨，缩放/平移；
  - 筛选器：request_id / batch_id / 算子族 / span 类型 / 时间范围；
  - 回放滑块：拖动仿真时间，高亮活跃 span 与事件，右侧显示该时刻事件/队列摘要；
  - 事件因果视图：某事件由谁产生、产生了哪些后续事件（树/图）。
- CLI：`python -m frontier.trace report <run_dir> -o frontier_trace_report.html`。

**实施步骤**：
1. 定义报告数据 JSON 结构（indexes + spans + events + requests）；
2. 实现 builder；
3. 实现 HTML 模板（先 Plotly 时间轴 + 原生 JS 回放滑块，再补火焰图/因果视图）；
4. CLI 接入；
5. 用生产仿真 trace 生成报告，按人工验收清单检查。

**完成定义（DoD）**：
- 单文件 HTML，浏览器直接打开（无网络）即可用；
- 回放滑块可完整扫过仿真时间线；
- 按 request_id 下钻可看到该请求的请求→阶段→算子 span 链；
- 生成耗时对 21k span 级 trace 可接受（目标 < 30s）。

**风险**：前端工作量最大 → 分视图迭代；先交付时间轴 + 回放滑块 + 请求表，
火焰图与因果视图作为增强项。

### Phase 3 —— 查询 / 校验 / diff CLI

**目标**：把 trace 变成可编程查询、可自动校验、可比对的数据，服务日常开发回归定位。

**交付物**：
- `frontier/trace/store.py`：SQLite 后端（标准库 `sqlite3`；表 `spans` / `events` / `requests`；
  索引：time、request_id、batch_id、op family；导入命令）。
- `frontier/trace/query.py`：`query` 子命令：按时间区间 / request / batch / 算子族 / 类型过滤，
  聚合（count / mean / p90 按算子族），输出 table / csv。
- `frontier/trace/check.py`：`check` 子命令，不变量清单：
  1. STAGE 时长 ≈ 子 OP 时长之和（容差 1% + 1µs）；
  2. 同一 replica/stage 的 OP span 不重叠（cursor 语义下应无缝衔接）；
  3. 请求生命周期顺序存在且时间单调（arrival → prefill → decode → complete）；
  4. 事件因果无悬空：每个 `producer_event_id` 都存在，事件链无环；
  5. batch 一致性：STAGE 的 request_ids 与 batch/ledger 记录一致。
- `frontier/trace/diff.py`：`diff` 子命令：按 (cluster, replica, stage, batch, op) 对齐两次运行，
  输出：算子耗时变化 top-N、新增/缺失 span、事件序列差异（LCS）、请求延迟差异 top-N；
  同时输出摘要文本 + 明细 CSV。

**实施步骤**：
1. 实现 SQLite 导入与查询；
2. 实现 check 五个不变量（每个独立函数，便于单测）；
3. 实现 diff 对齐与输出；
4. 单测：人为构造断链/重叠/乱序 fixture，check 必须失败；
  构造两组语义差异 fixture，diff 必须指出差异；
5. 用真实两次运行（如开/关 chunked prefill）做演示验证。

**完成定义（DoD）**：
- check 对生产 trace 秒级通过；对注入错误的 fixture 逐一失败且报错信息可定位；
- diff 对真实两组运行输出能直接指出行为差异点。

### Phase 4 —— 动态重放与步进调试（远期，默认不排期）

**目标**：像调试器一样调试仿真。

**交付物**：
- `frontier/debug/journal.py`：事件日志增强（因果链 + 队列状态采样）；
- `frontier/debug/debugger.py`：Simulator 调试控制器：谓词断点
  （time / event_type / request_id / batch_id）、单步（step / step-over）、状态检查
  （scheduler / replica / request 快照）、continue；
- 确定性重放：利用 seed 重执行到目标时间/事件，复用现有 `sequential_checkpoint_*` 基建；
- 可选：live 模式复用 Phase 2 视图实时展示断点状态。

**启动条件**：Phase 0–3 全部稳定后另行立项；本规划中不做详细排期。

## 6. 横切设计决策

| 决策点 | 决定 | 理由 |
|-------|------|------|
| 新 trace 格式 | 统一 JSONL（`frontier_trace.jsonl`） | 与现有输出风格一致，流式可写 |
| 查询后端 | SQLite（标准库） | 零新依赖；45MB 级数据足够；DuckDB 暂不引入 |
| 报告前端 | 单文件 HTML + 原生 JS/Canvas + Plotly | 已有 plotly 依赖；避免前端构建链 |
| 默认开关 | 全部默认关闭 | 不改变现有仿真行为与性能 |
| 旧输出兼容 | `op_traces.jsonl` 等保留 | 已有用户/脚本不受影响 |
| CLI 入口 | `python -m frontier.trace`（export/report/query/check/diff） | 与 `frontier.main` 解耦，独立可测 |
| 测试策略 | `tests/unit/test_trace_*.py` + 合成 fixture + 真实运行冒烟 | 不依赖 GPU/大文件 |
| 性能 | 缓冲批量写、span 采样/子集（后续可加 `trace_subsample`） | 开启时开销可控 |

## 7. 变更记录

- 2026-08-01：创建 v1 规划（待批准）。
