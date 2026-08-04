# 05 - RPS 设计规格与实施路线图

Status: resolved
Type: task
Blocked by: 01, 02, 03, 04

## Question

汇总已决决策（map.md Decisions-so-far）与 01–04 结论，产出可评审、可实施的规格：

- `docs/roadmap/rps-multi-level-cache-design.md`（格式沿用 multi-level-kv-cache / layerwise / GDS 设计文档，含数据模型、事件流、状态机、配置表、指标/trace、实施里程碑 M0–M6、验证设计）；
- `.scratch/rps-tier/spec.md`（评审用浓缩规格：范围、决策、配置面、guard、验收清单）；
- 实施路线图：里程碑划分与验收标准（单元/集成/V4-K3 端到端）、依赖顺序。

## Resolution

已交付。

### Answer

- 完整规格 + 路线图：`docs/roadmap/rps-multi-level-cache-design.md`（数据模型、事件流、状态机、配置表、guard、指标/trace、验收、M0-M6 里程碑、风险、变更清单）；
- 评审浓缩版：`.scratch/rps-tier/spec.md`；
- 调研 findings：`.scratch/rps-tier/research/01-lmcache-remote-pool-research.md`、`02-frontier-integration-inventory.md`；
- 本票 resolved；实施由后续会话按 M0-M6 执行，评审通过后先做票 06（release 文档更新）。

## Deliverable

上述两份文档 + 路线图；可独立评审，评审通过后实现会话按票执行。
