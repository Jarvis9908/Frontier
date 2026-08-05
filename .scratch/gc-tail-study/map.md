# GC 长尾时延 x RPS + Layerwise 在线推理服务影响研究（地图）

## Destination

交付一份可执行、可评审的《SSD GC 长尾时延对 RPS + layerwise 异步 KV load 在线推理服务影响》实验方案与最终研究报告：
回答 Q1（频繁 GC 长尾是否把服务劣化到不可用）与 Q2（降低极端时延幅度/GC 概率带来多少收益；优化地板下等待/重算决策能否补回损失），
基于 DeepSeek-V4-Pro（64 NPU）与 Kimi-K3（128 NPU）x Ascend 950PR 配平集群、co-location + vllm_v1 + prefix caching + RPS 多级缓存 + layerwise 异步 load，
32K–1M prompt 的真实感在线负载，CPU(DRAM) 对照组；输出定性与定量结果、数据、图/表/可定位 debug 产物与实验报告。

## Notes

- 领域：Frontier 多级 KV 缓存（co-location + `vllm_v1` + `enable_prefix_caching=True`）；RPS 为最低层共享存储池；
  layerwise load 只掩盖带宽传输、不掩盖 GC 排队等待（见 `docs/roadmap/ssd-gc-long-tail-latency-design.md` §2.2）。
- 技能：/grilling（HITL 决策票 03–06）、/domain-modeling、/research（票 01、02 由子代理解决）、/prototype（票 05 实现面验证）。
- 偏好：无实测数据 → theory-only 参数 + 机制/趋势结论，禁止外推真实硬件分位数；确定性（固定 seed、重复 3 次）；
  沿用 `docs/roadmap/rps-numerical-acceptance.md` 已验收的 V4/K3 配平参数与 rdma/staged A/B；文档与报告用中文；
  运行产物统一放 `outputs/gc_tail_study/`，方案报告落 `docs/gc_potim.md`（当前为 6 行初步表格，需扩成完整方案+报告）。
- 假设（Destination 由用户给定范围推导，无需再确认）：在线模式、co-location、单引擎集群（V4 8 机 x 8 卡、K3 16 机 x 8 卡）、
  RPS-only 或 RPS + 低容量 CPU 暂存；CPU(DRAM) 对照 = `cpu_capacity_gb>0`、SSD/RPS 关闭、同容量同 layerwise 语义。
- 执行风险已在仓库留下痕迹：`gc_err.log` / `outputs/rps_diag.log` 显示在线模式曾以
  “Sequential simulation ended with non-empty scheduler state” 终止失败；票 07 必须包含终止/死锁回归门。

## Decisions so far

<!-- 每张已关闭票一行：名字（链接）+ 一句话结论 -->

- [01 SSD GC 长尾参数调研](issues/01-ssd-gc-tail-latency-parameters.md) — 三档+地板参数集：
  baseline 100ms/5e-4/σ1.0 → 优化 30/10ms、p=1e-4 → 地板 10ms/1e-4 → 理论极限 1ms/1e-5；
  换算定稿：A=p99 目标、mu=ln(A)−2.326σ、interval=E[stall]/p 解耦 A 与 p；
  theory/write_volume/occupancy 作负载耦合档；
  CPU(DRAM) 对照无 GC（findings：research/01）。
- [02 在线长上下文工作负载调研](issues/02-online-long-context-workload.md) — 六档重尾长度
  （32K–1M，30/25/20/12/8/5%）、Poisson 到达按 GC-off 利用率标定（40/70/90/110%）、
  SHARED/SESSION/INDEP 三 locality、命中率目标 0.4/0.7/0.9、长度缩放 SLO
  （32K=2s … 1M=30s）、block_size=128（findings：research/02）。
- [03 工作负载与命中率矩阵](issues/03-workload-and-hit-rate-matrix.md) — 锁定 W1 主场景、
  W2 命中率/介质扫描、W3 负载敏感性、W4 机制验证；trace seed 101/202/303，
  预热+测量 cohort 分离，per-tier 计数审计命中。
- [04 GC 参数矩阵](issues/04-gc-parameter-matrix.md) — A∈{100,30,10,3,1}ms ×
  p∈{0..5e-2} 8 档 × σ{0.5,1.0,1.5} × full_block/degraded × periodic/write_volume/
  occupancy/theory；Q1 频率阶梯与 Q2 2×2+地板 run 清单（对应 gc_potim 6 行表）。
- [05 等待/重算决策](issues/05-wait-vs-recompute-policy.md) — 层粒度决策三档
  always_wait / oracle_recompute / threshold(α)；重算成本=未缓存 token prefill 计算；
  先 trace 反事实上界、后 scheduler 钩子实现；新增 gc_wait_policy 配置面。
- [06 指标/SLO/debug 产物](issues/06-metrics-slo-debug-artifacts.md) — 指标字典、
  长度缩放 SLO 表、GPU bubble 操作定义（trace 推导 + bubble_ratio）、产物/图清单
  （含 Perfetto、trace check R1–R26、summary_wide.csv）。
- [07 执行与验证计划](issues/07-execution-and-verification-plan.md) — P0–P3 约 550 run
  （P0≈12 + P1≈270 + P2≈270；首批 P0+P1 ≈280 覆盖 RQ1/RQ2 主体）、matched seeds、
  trace check/回归/死锁门禁、
  `outputs/gc_tail_study/` 目录布局与 4 个脚本交付。

## Not yet specified

- 等待/重算策略的 scheduler 分支是否落地、粒度（逐层 vs 整请求）以 prototype
  验证结果为准（票 05 已给规格，待实现）。
- 1M prompt 的 layerwise 事件量（~7812 块 × 61/93 层/请求）与单次运行时长：
  主矩阵用 64K/128K，512K/1M 只做低请求数抽查；若需全量需“按层合并多块”事件优化。
- 多服务器（rps_num_servers>1）与 GC 相位错相的聚合平滑效应（v1 单服务器主实验）。
- K3 的 KDA/MLA 逐层字节非均匀传输表（当前均匀近似 ±11%+）。
- 实测数据源到位后，把 theory-only 档位切换为标定档并重跑关键 cell。

## Out of scope

- 真实 FTL / NAND 物理 GC 仿真或实测标定：沿用 theory-only 边界。
- `pd-disaggregation` / `sglang` / AFD 等非 co-location 架构（沿用 release guard）。
- 本地 SSD tier 的 GC 参数调优：`scripts/sweep_ssd_gc.py` 已覆盖本地 SSD GC 机制，本研究聚焦 RPS + CPU(DRAM) 对照。
- 多租户 SLA、计费与调度策略。
- V4/K3 数值模型与配平参数本身的修正（沿用 `docs/roadmap/rps-numerical-acceptance.md` 验收结论）。

## Deliverables

- 本地图与决策票：`.scratch/gc-tail-study/`
- 调研 findings：`.scratch/gc-tail-study/research/01-*.md`、`02-*.md`
- 最终实验方案 + 研究报告：`docs/gc_potim.md`
- 运行数据与图：`outputs/gc_tail_study/`
- 执行脚本与汇总分析脚本（票 07 交付）
