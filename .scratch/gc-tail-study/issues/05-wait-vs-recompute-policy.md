# 等待/重算决策策略决策

Status: resolved
Type: grilling
Blocked by: 04-gc-parameter-matrix

## Question

为 Q2 的“优化地板下能否通过等待/重算决策补回损失”锁定策略规格：

- 决策点与粒度：RPS load 进入 prefill 关键路径时，按请求 / block / token 段决策；
- 决策信息：Oracle（剩余 GC stall 已知）vs 实用阈值策略（预测 load 剩余时间 vs 重算成本 x 系数 α）；
- 成本模型：等待 = TTFT 上升 + 队列占位；重算 = 占用 GPU prefill compute 时间（机会成本）；
- 与 layerwise 的交互：重算是逐层放弃 load、按已到层继续计算，还是整请求回退；
- Frontier 实现面：vllm_v1 replica scheduler 的 load 准入/计划分支需要新增什么（决策策略类、配置面、trace span）；
- 默认策略（始终等待）作为 baseline，与理想 token 段决策作为上界（用户 `docs/gc_potim.md` 已有 6 行初步表格）。

决策输出：策略规格 + 实现面清单（是否需要 /prototype 验证）。

## Deliverable

策略规格与实现/配置面清单（写入地图 Decisions-so-far 的 gist + 本票 Resolution 全文）。

## Answer

决策规格（完整实现面见 `docs/gc_potim.md` §9）：

- 决策点：layerwise load 的**层粒度**（`KVCacheLoadStartEvent(layer_i)` 发出前）；
- 策略三档：`always_wait`（现行为，baseline）/ `oracle_recompute`（理想上界，
  已知剩余 GC stall 与重算成本）/ `threshold(α)`（预测等待 > α×重算成本时放弃 load）；
- 重算成本 = 未缓存 token 的 prefill 计算时间（Frontier 已跟踪
  `num_prefill_tokens_cached` / `num_computed_tokens`；P0 必须验证命中 prefill
  计算是否按未缓存 token 缩减，否则策略退化为「始终重算」并作为发现报告）；
- 粒度：v1 实现「逐层放弃 + 保留已加载层」（需要小扩展），回退方案为
  整请求放弃（复用现有 load 失败 recompute path）；
- Frontier 实现面：`SsdGcState.plan_io` 已返回 `gc_wait_ms`，在 scheduler 发
  load start 前加决策钩子；新增配置 `gc_wait_policy` / `gc_wait_recompute_ratio`；
  trace attrs 增加 `decision=wait|recompute`、`predicted_wait_ms`、
  `recompute_cost_ms`；实现前先用 trace 后处理做反事实上界（不改代码即可估
  oracle 收益），确认收益显著后再落 scheduler 分支。
