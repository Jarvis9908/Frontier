# 04 - RPS 指标、trace 与验收契约

Status: resolved
Type: grilling
Blocked by: 01, 02

## Question

确定 RPS 的指标、trace 与验收契约（与用户逐项确认，每项给出推荐答案）：

- 指标：per-server（lookup/hit/evict/used/capacity、store/load 次数与字节、GC 长尾计数）、L1 switch 并发峰值、rdma buffer pool 利用率、写放大口径（RPS store bytes 是否计入 `total_store_bytes`，推荐：计入）；
- TTFT 分解：新增 `TTFT_RPS_LOAD`（staged 串行等待 / layerwise serial 语义沿用现有分解）；
- trace span：`tier=rps` + `transport=staged|rdma` + `server_id` + `segment`；span 命名沿用 `kv_cache_load` / `kv_cache_store`；
- trace check 不变量：建议新增 R14（同服务器传输按服务器账本串行/并发一致）、R15（switch 并发峰值与 span 一致性）；
- 验收契约：单元测试（配置/guard、字节口径、双层账本、RPS 状态机、GC、rdma 预算）、集成示例（RPS-only 与 CPU/SSD+RPS 同开、dense/MoE）、V4/K3 端到端变体（staged/rdma 各一组，复用现有 ascend 脚本）、`trace check` 全绿、配平带宽下 A/B 数值 sanity。

## Resolution

已定稿（对话逐项确认）。

### Answer

- 指标：per-server（lookup/hit/evict/used/capacity、store/load 次数与字节、GC 计数）、L1 switch 并发峰值、rdma 缓冲池利用率与排队、`total_store_bytes` 计入 RPS store 字节；`per_server` 统计块进 `multi_level_kv_cache_statistics`；
- TTFT 分解：请求级新增 `rps_load_time_ms`（staged 两段之和 / rdma 单段），`multi_level_cache_load_time` 语义不变；
- trace span：`tier=rps` + `transport=staged|rdma` + `server_id` + `segment`；span 命名沿用 `kv_cache_load` / `kv_cache_store`；
- trace check 新增 R25（RPS layerwise load before compute）、R26（RPS GC blocked transfer end >= GC end）；
- 验收：单元（配置/guard/字节口径/双层账本/状态机/GC/预算）+ 通用集成（RPS-only 与 CPU/SSD+RPS，dense/MoE）+ V4/K3 四个端到端变体 + trace check 全绿 + 配平带宽 staged/rdma A/B 数值 sanity；详见规格第 10 节。

## Deliverable

在票内 `## Answer` 记录每项定稿结论；作为 05 写规格的输入。
