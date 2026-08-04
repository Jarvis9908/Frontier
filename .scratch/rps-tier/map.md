# RPS Tier 地图

## Destination

交付一份可评审、可实施的《远端池化存储（RPS）tier 设计规格》+ 实施路线图：覆盖拓扑、传输、存储服务器数值建模、L1 switch 网络、tier 泛化、配置与 guard、GC 长尾、指标/trace、V4/K3 端到端验收；实现由后续会话按票执行。

## Notes

- 领域：Frontier 多级 KV 缓存（co-location + `vllm_v1` + `enable_prefix_caching=True`）；RPS 为跨域共享的最低层。
- 技能：/grilling、/domain-modeling、/research；实施阶段参考仓库既有 phase 文档模式（multi-level-kv-cache / layerwise / GDS）。
- 偏好：无实测数据 → 理论峰值参数 + 数值模型 + 敏感性分析；新功能默认关闭、零行为变化；沿用 analytical 后端与现有 release guard；文档先行、阶段验证。
- 本 effort 为规划型：交付规格与路线图；实现不在地图内。

## Decisions so far

- 目的地与交付形态 — 设计规格 + 实施路线图；V4/K3 端到端验收脚本纳入（V4/K3 模型 P8–P11 已完成）。
- 拓扑与归属 — RPS 为跨域共享「存储池」；服务器数与每台 SSD 数可配置；多服务器按 `domain`（默认）/ `session_hash` / `round_robin` 分片。
- 传输模式 — `rps_io_mode`：`staged`（默认，两段读写 + CPU 副本提升）| `rdma`（单段直读直写、零 CPU 副本）。
- 存储服务器模型 — 单盘参数 × 盘数 + `pooling_efficiency`（默认 1.0）；容量 = N × 单盘容量；服务器级池带宽账本。
- 网络模型 — 服务器池 + L1 switch 双层账本；固定网络延迟；配平场景下 switch 是安全约束而非研究现象。
- 提升语义 — `staged` 提升 CPU、`rdma` 不提升、任何模式不回填 SSD。
- 状态机架构 — tier 枚举参数化轻度泛化；RPS 私有物：服务器路由、双层账本、I/O 模式。
- 配置面 — 并入 `AnalyticalMultiLevelCacheConfig`（`rps_*` / `l1_switch_*`），扁平 CLI，不新建 poly 类型。
- 组合与 guard — 允许 RPS-only；`rdma` 要求异步；`staged` 兼容同步近似；架构 guard 不变。
- RPS GC — 长尾时延建模纳入 v1（复用 SSD GC 机制，per-server 粒度，默认关）。
- 字节口径 A' — 节点链路记「本机 rank 数 × per-rank 块字节」；共享池/switch 记整 replica 字节；per-rank KV 分片列为后续项。
- 验收边界 — 通用 dense/MoE 示例 + V4/K3 端到端 RPS 变体（staged/rdma 各一组）+ trace check + 数值 sanity。
- 参数锚点与 ranks_per_node — 单盘 40 GB/s 读 / 20 GB/s 写 / 64 TB（GiB 折算 65,536）；`l1_switch_bandwidth_gbps` 默认 30,000（配平需 >= 池聚合读带宽）；`ranks_per_node = world_size // (num_replicas × cache_domains_per_replica)`，vLLM 式拓扑推导，不设独立配置。
- 06 Release 文档与 V4/K3 接入节更新 — `docs/cli/README.md` 增 17 个 RPS flags + A' 说明；AGENTS.md 增 RPS release surface；V4/K3 设计文档新增 §9 RPS 接入与验收（4 个端到端变体）。

## Not yet specified

- 同步近似路径（`enable_async_load=False` + `staged`）下 RPS 时延的计入方式（沿用 CPU/SSD 同步近似模式，待 03 确认）。
- RPS 与 chunked prefill / K3 state cache 粒度的交互细节（沿用 layerwise / P11 语义，实施时确认）。
- `rps_server_assignment` 与 `cache_domain_assignment` 联动的映射表。
- 异构服务器 / 异构盘数（v1 同构假设，后续项）。

## Deliverables

- 设计规格与路线图：[docs/roadmap/rps-multi-level-cache-design.md](../../docs/roadmap/rps-multi-level-cache-design.md)
- 评审浓缩版：[spec.md](./spec.md)
- 调研 findings：`research/01-lmcache-remote-pool-research.md`、`research/02-frontier-integration-inventory.md`
- 拓扑修正说明：V4（64 NPU = 8 机 x 8 卡）与 K3（128 NPU = 16 机 x 8 卡）均为 TP8 机内、DP 跨机，每 domain 8 rank；A' 的示例数值按 `8 x per-rank` 计（决策 A' 本身不变）。

## Out of scope

- CC backend 集成（astra / collective-sim）：RPS 网络用独立双层账本，不与其他 collective 流量叠加。
- 跨服务器副本复制 / 高可用：每块 KV 在所属服务器只有一份。
- 对象存储或更深的第四层：RPS 是 v1 最低层。
- per-rank KV 块分片：由 A' 字节口径修正替代，独立后续项。
- RPS store 的 layerwise：store 保持 batch-end 全块写穿，只有 load 支持逐层流水。
- `pd-disaggregation` / `sglang` / DECODE cluster 支持（沿用现有 guard）。
- V4/K3 模型数值建模本身（P8–P11 已完成）。
- 真实 profiling 标定：无实测数据，用理论值 + 敏感性分析。
