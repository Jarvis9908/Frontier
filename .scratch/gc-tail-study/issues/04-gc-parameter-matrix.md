# GC 参数矩阵决策

Status: resolved
Type: grilling
Blocked by: 01-ssd-gc-tail-latency-parameters

## Question

基于票 01 的调研结果，锁定 GC 因素矩阵，分别服务 Q1（频率劣化）与 Q2（幅度/概率优化收益 + 优化地板）：

- 幅度档：极端 stall（如 100ms）、降幅（30/10/3ms）、地板（1ms，对应 ZNS/host-aware 等缓解后量级）；
- 频率/概率档：每 I/O 极端概率（如 5e-4/1e-4/1e-5/0）与 Frontier 触发机制（write_volume 阈值 / periodic 间隔 / occupancy）的等价换算；
- 分布档：lognormal sigma（0.5/1.0/1.5）与 structured_jitter 参数；
- 服务策略：degraded_bandwidth vs full_block x reads_first（与现有 GC 机制对应）；
- 对照：`enable_rps_gc=False`（GC off）、CPU(DRAM) 介质对照组；
- Q1 频率阶梯（固定幅度、概率递增到不可用）与 Q2 2x2 矩阵（幅度 x 概率）+ 优化地板档的 run 清单。

决策输出：GC 参数表 + run 清单（run_id、每档 flags 值），供票 05/06/07 引用。

## Deliverable

参数表与 run 清单（写入地图 Decisions-so-far 的 gist + 本票 Resolution 全文）。

## Answer

GC 因素矩阵（完整规格见 `docs/gc_potim.md` §8；档位依据见研究 01）：

- 幅度 A ∈ {100, 30, 10, 3, 1} ms；概率 p ∈ {0, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2}；
  σ ∈ {0.5, 1.0, 1.5}；服务策略 full_block（主）+ degraded_bandwidth（对照）；
  触发 periodic（控制变量）+ write_volume/occupancy（负载耦合真实档）+ theory 自洽档。
- 换算定稿：A = **p99 stall 目标**，`gc_lognormal_mu = ln(A) − 2.326σ`（σ 默认 1.0）；
  `gc_interval_sec = E[stall]/p`，`E[stall] = exp(mu + σ²/2)`；σ=1.0 时
  100ms/5e-4 → 32.2s、100ms/1e-4 → 161.1s、10ms/1e-4 → 16.1s。
- Q1 频率阶梯：A=100ms 固定，p 从 0 递增到 5e-2（8 档），观察 TTFT/SLO/bubble 拐点。
- Q2 2×2+地板：A ∈ {100, 10} × p ∈ {5e-4, 1e-4} 四格 + 地板 10ms/1e-4（即
  `docs/gc_potim.md` 原 6 行表：baseline / 幅度优化 / 概率优化 / 概率+重算 /
  整体优化 / 整体优化+重算）+ 3ms/1ms 下探。
- σ 敏感性单独扫描（0.5/1.0/1.5）。
- 对照：`enable_rps_gc=False`（GC off）与 CPU(DRAM) 介质（无 GC）双对照。
- run_id 约定：`gc_A{p}_{A}ms_p{p}_{sigma}_policy_{wait|recompute|threshold}`，
  GC-off 前缀 `gc_off`；CPU 介质前缀 `cpu_`，RPS 前缀 `rps_rdma_` / `rps_staged_`。
