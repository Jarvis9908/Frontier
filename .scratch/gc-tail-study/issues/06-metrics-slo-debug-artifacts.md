# 指标、SLO 与 debug 产物决策

Status: resolved
Type: grilling
Blocked by: 03-workload-and-hit-rate-matrix, 04-gc-parameter-matrix

## Question

锁定全实验统一的指标字典、SLO 定义与 debug/可视化产物，保证“可定位、可描述仿真过程”：

- 请求级：TTFT（p50/p90/p95/p99/p99.9）、TTFT 分解（prefill、KV transfer、multi-level load、layerwise total/overlap/serial）、
  TPOT、E2E；按 prompt 长度档分组；
- 系统级：吞吐（req/s、token/s）、SLO 达标率、队列深度、cluster/replica/stage 利用率（`store_utilization_metrics`）、
  GC 统计（`rps_gc`：pass 数、stall p50/p99、blocked load/store、extra ms、audit）；
- GPU bubble 的可操作定义：例如 prefill 关键路径中因 load 等待造成的计算空闲比例（从 trace span 推导），需明确计算脚本；
- SLO：按长度档定义（如 TTFT p95 预算随 prompt 长度缩放），给出建议值待确认；
- debug 产物清单：`config.json`、`request_metrics.csv`、`system_metrics.json`、`frontier_trace.jsonl`、
  `frontier.trace check`（R1–R26）、`export`（HTML/SQLite）、perfetto/speedscope 时间线、stage batch ledger、run log；
- 图清单：TTFT CDF/分位曲线、TTFT vs GC 频率/幅度、SLO 达标率热图（幅度 x 概率）、GPU bubble 对比、代表性请求 waterfall、GC 事件时间线。

决策输出：指标字典 + SLO 表 + 图/文件清单（写入地图 Decisions-so-far 的 gist + 本票 Resolution 全文）。

## Deliverable

指标字典与产物清单；汇总分析脚本的接口约定（每 run 输出哪些字段）。

## Answer

指标/SLO/debug 产物已锁定（完整字典见 `docs/gc_potim.md` §10）：

- 请求级：TTFT 分位（p50/p90/p95/p99/p99.9，按长度档分组）、TTFT 分解
  （prefill / multi_level_load / layerwise total / overlap / serial）、TPOT、
  E2E、`gc_wait_ms` / `gc_load_wait_ms` / `gc_store_wait_ms`；
- 系统级：吞吐（req/s、token/s）、SLO 达标率、`rps_gc` 统计
  （pass 数、stall 分位、blocked load/store、extra ms、audit）、per-tier
  lookup/hit/evict、利用率 busy_time_percent、队列/账本峰值；
- GPU bubble 操作定义：请求级 = `gc_load_wait_ms` 中落在 prefill 关键路径的
  部分；批/副本级 = trace 中 `prefill_layer` 链因 `gc_blocked` load span 造成的
  计算间隙之和；`bubble_ratio = 暴露间隙 / (makespan × lanes)`，
  由 `scripts/analyze_gc_tail.py` 从 `frontier_trace.jsonl` + metrics 推导；
- SLO：按长度档 TTFT p95（32K=2s … 1M=30s，沿用票 02 调研），TPOT p95<150ms，
  总体达标阈值 95%；「不可用」判据 = 达标率 <90% 或相对 GC-off 的 goodput 降幅
  ≥50%；
- 产物：config.json / system_metrics.json / request_metrics.csv / batch_metrics.csv /
  utilization CSVs / frontier_trace.jsonl / trace check 报告 / Perfetto+Speedscope+CSV
  导出 / SQLite / summary plots / run log；汇总宽表 `summary_wide.csv`；
- 图清单：TTFT CDF、TTFT p99 vs p 曲线、SLO 热图（A×p）、bubble 对比、
  代表性请求 waterfall、GC 事件时间线（Perfetto）。
