# Phase 2：静态 HTML 报告与时间轴回放 — 详细设计与实施方案

> 状态：已实施，但交互体验未达预期（评审：不如 Perfetto），**暂搁置待改进**
> （2026-08-01）。功能与代码保留，后续如要重做交互层，以此文档为基线。
> 日期：2026-08-01
> 上游依赖：Phase 0（统一 trace 数据模型与采集）、Phase 1（标准格式导出）

## 1. 阶段目标

新增 `python -m frontier.trace report <run_dir>`，一键生成**自包含 HTML 报告**
（不依赖网络/CDN，双击即可打开），提供 PyTorch Profiler 式的体验：

1. **概览区**：运行元信息、请求数、TTFT/TPOT/E2E 统计、span/事件规模。
2. **时间轴**：按 cluster/replica 分 lane 展示 stage/op/comm span，DES 事件 tick，
   请求生命周期条；支持缩放、平移、hover 详情、点击下钻。
3. **回放**：时间滑块 + 播放/暂停 + 倍速 + 上一步/下一步 DES 事件，播放游标与
   当前活跃 span 高亮。
4. **火焰图**：按算子名聚合（次数、总时长），点击过滤时间轴。
5. **筛选**：算子名搜索、span 类型、cluster/replica、请求 ID。
6. **请求下钻**：请求级 TTFT/TPOT/token 数表格，可跳转对应 span。
7. **事件因果**：DES 事件表 + producer/produced 链式跳转，用于定位仿真逻辑正确性。

## 2. 目标验证效果（本阶段验收）

| # | 验收动作 | 预期结果 |
|---|---------|---------|
| V1 | 对现有 prod-like 在线 dense 运行（32 请求、74MB trace）生成报告 | 生成 < 40MB 的自包含 HTML；浏览器离线打开正常渲染 |
| V2 | 时间轴交互 | 缩放/平移流畅；hover 显示 span 详情；点击后在详情面板展示 attrs |
| V3 | 回放 | 滑块、播放/暂停、倍速、事件步进可用；游标处活跃 span 高亮 |
| V4 | 火焰图/筛选/请求/事件页 | 各 tab 数据与 JSONL 一致；过滤后时间轴正确 |
| V5 | 数据一致性 | 报告中 span 数、事件数、时间范围、算子聚合时长与 `frontier_trace.jsonl` 完全一致 |
| V6 | 多模型/多模式覆盖 | dense/MoE/PDD/online/offline 等代表性运行的 trace 均能生成并打开报告；TRANSFER span、多 cluster、多 replica 均正确渲染 |
| V7 | 构建性能 | 74MB trace → 报告生成 ≤ 2 分钟（本机） |

## 3. 数据模型设计（紧凑编码）

一次生产规模 trace 原始 JSONL 约 74MB，其中 span attrs 约 39MB，不能直接内嵌。
报告内嵌数据采用**列式数组 + 字符串池 + attrs 摘要（可选完整）**编码：

```text
{
  "version": 1,
  "meta": { ... },                       # 运行元信息
  "strings": [...],                      # 全局字符串池
  "requests": [[nameIdx, tsMs, durMs, attrsIdx], ...],
  "spans": [
    # [kindIdx, nameIdx, clusterIdx, replica, batch, stage, layer,
    #  tsMs, durMs, parentIdx, reqStart, reqEnd, attrsIdx]
  ],
  "events": [
    # [eventId, tsMs, typeIdx, producerIdx, producedStart, producedEnd, handleUs, attrsIdx]
  ],
  "attrs": [...],                        # JSON 字符串（去重池）
  "stats": { ... },                      # 预聚合概览统计
  "topOps": [[nameIdx, count, totalMs], ...]
}
```

### attrs 策略

- 默认 `--attrs summary`：OP/COMM 仅保留 `op_type / precision_op / num_tokens /
  dtype / tensor_size_bytes / parallel_context`；REQUEST/STAGE/TRANSFER 保留完整 attrs。
- 可选 `--attrs full`：所有 span 保留完整 attrs（HTML 会显著变大，用于深度调试）。
- 相同 attrs JSON 字符串进入去重池，仅存索引。

### 事件因果

事件保留 `event_id` 与 `producer_event_id` / `produced_event_ids`；JS 端建
`eventId → index` 映射，详情面板可点击跳转上下游事件并自动居中。

## 4. 前端交互设计

### 布局

```text
+------------------------------------------------------------------+
| 工具栏：标题 | 搜索框 | 类型/副本过滤 | 播放控制(滑块/播放/倍速)   |
+------------------------------------------------------------------+
| 左侧 tab:                                                          |
| [时间轴] [火焰图] [请求] [事件]      +-----------------------------+
|                                     | 详情面板（选中项 attrs）     |
| 时间轴 Canvas（多 lane，左列标签）    |                             |
|   Requests / DES Events /           | 统计卡（该 lane / 选中项）   |
|   cluster:replicaN（stage+op+comm） |                             |
+------------------------------------------------------------------+
```

### 时间轴

- Canvas 渲染（64k+ span 级别 SVG 会卡顿）；固定左侧标签栏，右侧可缩放画布。
- 视口 `[viewStart, viewEnd]`；滚轮以鼠标位置为中心缩放；拖拽平移；
  `+/-` 缩放、方向键平移；双击复位。
- lane 顺序：Requests → DES Events → 各 (cluster, replica)（按 cluster 名/编号）。
- span 颜色按算子族：`attn_*` 蓝、`mlp_*` 绿、norm/其他紫、`*allreduce` 灰红、
  stage 半透明浅灰（作为容器）、TRANSFER 橙。
- hover 命中：每个 lane 维护按 ts 排序的数组，二分查找鼠标所在 x 的区间，
  优先命中最内层 op/comm；事件 lane 命中最近 tick。tooltip 展示名称/类型/时间/tokens。
- 点击：选中 span/事件 → 详情面板；选中后再次点击取消。

### 回放

- 滑块范围为仿真时间 `[0, maxTs]`；播放用 `requestAnimationFrame` 按倍速推进。
- 游标垂直线 + 当前活跃 span 高亮（每个 lane 二分查找包含 t 的 span）。
- “事件步进”按钮：跳到上一个/下一个 DES 事件时间点；播放到事件点时暂停。
- 播放时视口自动跟随（游标超出视口 10% 时滚动）。

### 火焰图 / 筛选 / 请求 / 事件

- 火焰图：仅聚合 OP/COMM（自时间=耗时，父 stage 不参与），按总耗时降序；
  点击行把该算子名写入搜索框并切换到时间轴。
- 筛选：搜索框（子串匹配 span 名，实时生效）；类型复选框；cluster/replica 复选框；
  请求 ID 多选下拉。过滤结果同步到时间轴、统计卡与火焰图。
- 请求 tab：表格（arrived/completed/TTFT/TPOT/prefill/decode/preemption），
  点击选中请求 → 时间轴高亮该请求的 span。
- 事件 tab：表格（时间/类型/event_id/producer/produced/handle_duration_ms），
  点击查看 attrs，可跳转上下游。

## 5. CLI 与文件结构

```text
frontier/trace/
  report/
    __init__.py            # build_report() / ReportBuilder 入口
    data.py                # 紧凑数据编码 + 统计聚合
    report_template.html   # 自包含 HTML/CSS/JS 模板（占位符替换）
  __main__.py              # 新增 report 子命令
tests/unit/test_trace_report.py
docs/roadmap/trace-debug-visibility-phase2.md
```

CLI：

```bash
python -m frontier.trace report <run_dir|trace_file> \
    [--output trace_report.html] [--attrs summary|full]
```

默认输出到 `<trace_dir>/export/trace_report.html`。

## 6. 实施计划与子阶段验收

| 子阶段 | 内容 | 验收 |
|-------|------|------|
| 2.1 | `report/data.py`：紧凑编码 + 统计 | 单测：样本记录编码后与源数据一致；74MB trace 编码耗时 < 60s |
| 2.2 | `report_template.html`：静态骨架 + 数据注入 + 概览 | 生成的 HTML 无占位符残留；内嵌 JSON 可 parse；浏览器打开显示概览 |
| 2.3 | 时间轴渲染 + 缩放/平移/hover/选中 | 浏览器实测 64k span 交互流畅，详情面板正确 |
| 2.4 | 回放（滑块/播放/步进/高亮）+ 火焰图 + 筛选 | 交互验收 + 聚合数据与 JSONL 一致 |
| 2.5 | 请求/事件 tab + 因果跳转 | 事件链可逐级跳转 |
| 2.6 | CLI + 文档 + 全量测试 | `report` 命令可用；单测全绿 |
| 2.7 | 多模型/多模式验收矩阵 | 见 §7 |

## 7. 多模型/多模式验收矩阵

报告生成器必须覆盖项目支持的架构与模式，不能只验证 llama2 dense：

| 场景 | 覆盖点 | 验收 |
|------|-------|------|
| co-location dense offline | 基础 span 树 | 报告可打开，stage/op 树正确 |
| co-location dense online（prod-like 32 请求） | 多 replica、在线调度、大 trace | 主验收场景 V1-V5 |
| co-location MoE offline | MoE 算子/EP comm、不同算子集 | 报告可打开，op 集合正确 |
| co-location spec-decode / prefix-caching | 扩展算子与缓存 span | 报告可打开（跑 smoke） |
| PDD dense offline | 多 cluster（PREFILL/DECODE）、TRANSFER span | 报告可打开，TRANSFER 正确渲染 |
| PDD MoE offline | PDD + MoE 组合 | 报告可打开 |

任何场景失败时先判定是数据问题还是渲染问题，修复后回归主验收场景。

## 8. 风险与对策

| 风险 | 对策 |
|------|------|
| HTML 过大（> 40MB） | 默认 summary attrs；列式编码；必要时分片/提示 |
| file:// 下浏览器限制 | 全部内嵌，不使用 fetch/外部资源 |
| 64k span 渲染卡顿 | Canvas + 视口裁剪 + 二分命中；不用 DOM 逐 span 渲染 |
| 不同架构 span 形状差异（PDD/MoE） | 数据模型按 kind/cluster 通用化；验收矩阵覆盖 |

## 9. 验收结果（2026-08-01）

| # | 验收动作 | 结果 |
|---|---------|------|
| V1 | prod-like 在线 dense（32 请求、74MB trace） | 通过：HTML 11.7MB（summary attrs），构建 2.1s |
| V2 | 时间轴交互（缩放/平移/hover/选中/详情） | 通过：jsdom 功能验收 + 浏览器人工确认 |
| V3 | 回放（滑块/播放/倍速/事件步进/活跃高亮） | 通过：jsdom 功能验收 |
| V4 | 火焰图/筛选/请求/事件页 | 通过：火焰图点击过滤、请求下钻、事件分页与因果跳转 |
| V5 | 数据一致性 | 通过：16/16 报告 span/event 计数与 JSONL 完全一致 |
| V6 | 多模型/多模式覆盖 | 通过：dense/MoE co-location offline、dense/MoE PDD（PREFILL+DECODE 双 cluster、TRANSFER span）、11 个模型矩阵（deepseek_v3/llama-405b/mixtral/qwen2_moe/qwen3 系列/step2mini 等）、空 trace 边界 |
| V7 | 构建性能 | 通过：16 个 trace 共约 5s 生成全部报告；29MB trace → 19.7MB HTML |

### 已实现命令

```bash
python -m frontier.trace report <run_dir|trace_file> [--output trace_report.html] [--attrs summary|full]
```

默认输出 `<trace_dir>/export/trace_report.html`，自包含、无外部依赖，浏览器直接打开。

## 10. v2 交互升级（2026-08-01，评审后迭代）

评审反馈：时间轴回放只是“移动的线”，概览/请求/事件页是静态数字表，HTML 的交互
优势没有发挥。v2 升级如下：

| 功能 | 说明 |
|------|------|
| 事件驱动回放 | 播放/步进时实时显示“当前事件卡”（类型、event_id、producer/produced、handle、关键 attrs），底部横向事件日志（点击跳转并暂停）；回放跨过事件时事件卡自动更新（33ms 节流防抖） |
| 时间轴增强 | 请求 lane 按 prefill/decode 分段着色；播放时非活跃 span 变暗、活跃 span 高亮；底部 minimap 总览条（点击/拖动跳转）；“聚焦选中”“复位”按钮 |
| 概览图表 | TTFT/TPOT/E2E 分布直方图、请求完成数与累计曲线、各 replica 忙碌度曲线（Canvas 自绘） |
| 请求 span 链 | 请求详情展示 REQUEST→stage→算子完整链，逐条点击跳到时间轴并缩放定位 |
| 事件聚合图 | 事件页顶部按类型聚合次数与总 handle 耗时的条形图，点击类型过滤事件表 |

验收：jsdom 回归覆盖事件卡/日志、步进、播放、图表 canvas、span 链、聚焦按钮；
生产规模（74MB trace）、PDD MoE、空 trace 均通过；16 个验收报告数据一致性保持 PASS。
