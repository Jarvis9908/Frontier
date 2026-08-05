# 研究报告结构与交付

Status: open
Type: task
Blocked by: 07-execution-and-verification-plan

## Question

把票 03–07 的决策与运行结果组织成最终交付物 `docs/gc_potim.md`（替换现有 6 行初步表格）：

- 报告结构：摘要 → 背景与动机（存算权衡、layerwise 掩盖、GC 长尾暴露 GPU bubble）→ 模型与验证（V4/K3 + Ascend 950PR 配平、
  RPS/GC/layerwise 机制、trace check）→ 实验设计（工作负载、GC 矩阵、对照、指标）→ Q1 结果（定性机制 + 定量表图）→
  Q2 结果（幅度/概率优化收益、地板下等待/重算补回）→ CPU(DRAM) 对照 → 结论与理论边界 → 复现说明（命令/配置/seed）→ 附录；
- 每章验收标准：Q1 必须回答“劣化曲线形态 + 是否达到不可用（SLO 达标率阈值）”；Q2 必须给出收益百分比表与地板行为分析；
- 图/表编号与 `outputs/gc_tail_study/` 产物的交叉引用；
- 定性与定量并重：每个结论配机制解释 + 数据支撑。

决策输出：报告大纲 + 每章验收清单（写入地图 Decisions-so-far 的 gist + 本票 Resolution 全文）。

## Deliverable

`docs/gc_potim.md` 完整实验方案 + 研究报告（本 effort 的最终交付物）。

## Comments

- 2026-08-05：实验方案（含报告大纲与每章验收清单）已写入 `docs/gc_potim.md`；
  本票保持 open，待 P0–P3 运行与汇总数据就绪后填充结果章节并收口。
