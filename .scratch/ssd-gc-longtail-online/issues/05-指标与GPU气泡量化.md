# 指标与 GPU 气泡量化

Type: grilling
Status: resolved
Blocked by:

## Question

如何定量刻画“GPU bubble / 计算等待”？在现有指标基础上需要新增哪些派生指标与 trace 后处理？

## 背景

- 现状：没有 bubble / GPU 空闲率指标；有 per-request TTFT 分解、TRANSFER span（`gc_wait_ms` / `planned_dur_ms`）、REQUEST span attrs。
- 候选口径：exposed load time（TTFT − 纯 prefill − 流水线填充）、层级 compute wait（`PrefillLayerEndEvent` 等待 load）、服务器 I/O 队列深度峰值、store 阻塞对后续命中请求的传导。
- 需决定指标口径、聚合方式（CDF / 分位数 / 时间线）与报告呈现。

## Comments

- 2026-08-05：已认领本票，展开 bubble 指标定义与派生指标集讨论（per-layer compute wait 口径、GC 归因、聚合层级、store 传导）。待用户确认后正式关闭。

## Answer

（2026-08-05，用户确认）

1. **bubble 正式定义**：逐层 compute wait，`exposed_load_ms = Σ_i max(0, L_i − T_i)`，从 `frontier_trace.jsonl` 后处理派生，不改仿真。
2. **聚合层级**：请求级 → 场景级分位数（p50/p95/p99）→ 系统级 `bubble_rate`（replica-seconds 主口径 + NPU-seconds × ranks）。
3. **GC 归因**：直接归因（关键路径 `gc_wait`）+ 配对差值（GC on − GC off 的 exposed load）两者都报告。
4. **store 传导**：v1 只报告 `gc_store_wait_ms` 存量指标，不做 HIT_PENDING 传导分析。
5. **额外输出**：每 server GC 热力图（时间 × server，stall/blocked 着色）+ 请求级时间线缩略图（compute / load / GC 分层甘特，关键请求放大）。
