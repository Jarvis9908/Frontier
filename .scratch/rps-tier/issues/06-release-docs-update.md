# 06 - Release 文档与 V4/K3 接入节更新

Status: resolved
Type: task
Blocked by: 05

## Question

规格定稿后更新发布面文档：

- `docs/cli/README.md`：`--analytical_multi_level_cache_config_rps_*` / `l1_switch_*` 旗标与语义说明；
- `AGENTS.md`：release surface 增加 RPS tier（co-location + vllm_v1 + prefix caching）；
- `docs/roadmap/deepseek-v4-kimi-k3-simulation-design.md`：新增「RPS 接入与验收」节（8×8 / 128 卡推荐配置、staged/rdma 验收）。

## Deliverable

三处文档更新，与规格一致。

## Answer

已完成（2026-08-04）：

- `docs/cli/README.md`：多级缓存 flags 表新增 17 个 `rps_*` / `l1_switch_*` 条目与
  A' 字节口径说明；部署映射段落改为「本地层跨域不可见 + RPS 为跨域共享层」；
- `AGENTS.md`：Multi-level KV Cache 节新增 RPS tier bullet、release 约束
  （同架构 guard、RPS-only 允许、per-server 容量语义）与配置/设计文档引用；
- `docs/roadmap/deepseek-v4-kimi-k3-simulation-design.md`：新增 §9 RPS 接入与验收
  （推荐配置、单盘锚点、V4/K3 四个变体验收口径），参考来源顺延为 §10。
