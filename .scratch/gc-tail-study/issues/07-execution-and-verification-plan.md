# 执行与验证计划

Status: resolved
Type: task
Blocked by: 03-workload-and-hit-rate-matrix, 04-gc-parameter-matrix, 05-wait-vs-recompute-policy, 06-metrics-slo-debug-artifacts

## Question

把票 03–06 的决策落成可执行、可验证的跑批计划：

- 阶段划分：P0 机制冒烟（小 trace/缩样模型，验证 GC 事件与 layerwise 交互）→ P1 单因素扫描（幅度/频率/命中率）
  → P2 全矩阵（V4/K3 正式场景）→ P3 重复种子统计（≥3 seed）；
- 运行矩阵规模与时长预算（V4/K3 roofline 单次运行量级、并发策略、超时与失败重试）；
- 确定性：固定 `gc_random_seed`、trace 生成 seed、每场景重复；
- 验证门：`enable_rps_gc=False` 与现有输出零 diff 回归、`frontier.trace check` R1–R26 全绿、
  在线模式终止/死锁修复（引用 `gc_err.log` / `outputs/rps_diag.log` 的 non-empty scheduler state 问题及其复现脚本
  `outputs/debug_ssd_deadlock.py`）、无挂起请求泄漏；
- 输出目录布局：`outputs/gc_tail_study/{model}/{scenario}/{run_id}/` 与汇总表（所有 run 的关键指标宽表）；
- 执行脚本与汇总分析脚本的验收标准。

决策输出：阶段计划 + 门禁清单 + 脚本/目录规范（写入地图 Decisions-so-far 的 gist + 本票 Resolution 全文）。

## Deliverable

执行计划全文（`docs/gc_potim.md` 的“实验执行”章素材）+ 脚本清单。

## Answer

执行计划（完整版见 `docs/gc_potim.md` §12）：

- 阶段：P0 机制冒烟与门禁（小 trace、V4，~12 run）→ P1 单因素（Q1 频率阶梯
  ~96 run、幅度扫描 ~30 run、命中率/介质主扫 ~144 run）→ P2 全矩阵（Q2 2×2+地板
  ~144 run、threshold 扫描 ~18 run、staged/rdma A/B ~24 run、theory 耦合 ~36 run、
  负载敏感性 ~48 run、256K/1M 抽查与 σ 敏感性）→ P3 统计汇总与报告；
  总预算约 550 run（P0≈12 + P1≈270 + P2≈270），首批（P0+P1）≈280 run 即可覆盖
  Q1/Q2 主体；
- 确定性：trace seed 101/202/303 × `gc_random_seed` 固定，matched seeds 配对；
- 门禁：`frontier.trace check` R1–R26 全绿（代表性 run）；`enable_rps_gc=False`
  相对基线零 diff；GC 因果断言 ΔTTFT ≥ gc_wait；layerwise 掩不掉 GC 等待；
- 终止/死锁回归：复用 `outputs/debug_ssd_deadlock.py` 与
  `outputs/rps_diag.log` 的「Sequential simulation ended with non-empty scheduler
  state」复现，P0 必须修复或绕过后方可进入 P1；
- 目录：`outputs/gc_tail_study/{model}/{scenario}/{run_id}/`；
  汇总宽表 `outputs/gc_tail_study/summary_wide.csv`；
- 脚本：`scripts/gen_gc_tail_trace.py`、`scripts/run_gc_tail_study.py`
  （封装 frontier.main）、`scripts/sweep_gc_tail_study.py`（矩阵编排）、
  `scripts/analyze_gc_tail.py`（bubble/分位/图/报告片段）；
- 成本控制：批量 run 仅开 metrics（不开 trace），每 (model, media, GC 档) 单元
  选 1 run 开结构化 trace + check，另选 ~10 个代表 run 导出 Perfetto。
