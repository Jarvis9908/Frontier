# 03 - RPS 传输语义细节定稿

Status: resolved
Type: grilling
Blocked by: 01, 02

## Question

把 RPS 传输语义细化到可直接写规格的粒度（与用户逐项确认，每项给出推荐答案）：

- store 段数：`staged` 与 `rdma` 的 store 是否都按单段建模（推荐：是，与 SSD staged 的 `gpu→ssd` 单段一致，隐含 CPU 暂存，不产生独立 CPU 事件）；
- layerwise 流水线：`staged` 按 `rps→cpu` + `cpu→gpu` 双链路逐层并行（复用 SSD staged 模式）；`rdma` 单链路逐层串行 + 与计算重叠；
- A' 字节口径在 layerwise 下的逐层应用（节点链路记 rank 数 × per-rank 单层字节；共享账本记整 replica 单层字节）；
- 同步近似路径（`enable_async_load=False` + `staged`）的时延计入方式；
- compression 复用（全局 `enable_compression` / `compression_ratio` 是否作用于 RPS 传输，推荐：是）；
- `rdma` 的注册缓冲池预算（`rps_buffer_pool_mb`、chunking、并发在途字节上限，参考 `GdsIoBudget`）；
- RPS GC 与传输的交互（degraded/full_block 只影响服务器侧 I/O；staged 与 rdma 都经过服务器；switch 不受 GC 影响）；
- 默认理论参数清单（由 01 调研提供候选：单盘带宽/容量、L1 switch 带宽、RDMA 网卡带宽、延迟）。

## Resolution

已定稿（对话逐项确认）。

### Answer

- store 段数：staged 与 rdma 均按单段建模（隐含 CPU 暂存，不产生独立 CPU 事件）；
- layerwise：rps_staged 双链（rps->cpu + cpu->gpu 逐层并行流水），rps_rdma 单链（直读逐层 + 计算重叠）；
- A' 字节口径：节点链路 = `ranks_per_node x per-rank`（拓扑推导），共享池/switch = 整 replica 字节；
- 同步近似（`enable_async_load=False` + staged）：沿现有同步路径计三段时长；
- 压缩：复用 `enable_compression` / `compression_ratio`；
- rdma 缓冲：`RpsIoBudget`（per domain，`rps_buffer_pool_mb`、切块、排队）；
- GC 交互：degraded/full_block 只影响服务器池账本，switch 不受 GC 影响；
- 默认参数：见 `docs/roadmap/rps-multi-level-cache-design.md` 第 6 节。

## 评审确认（2026-08-04）

需求方在规格评审中确认以上预填答案，并追加修正：

- 单盘参数锚点：读 40 GB/s、写 20 GB/s（B 非 b）、容量 64 TB（字段按 GiB 折算 65,536）；
- 删除 `rps_ranks_per_node` 独立配置：沿用 vLLM 式拓扑推导
  `ranks_per_node = world_size // (num_replicas * cache_domains_per_replica)`；
- `l1_switch_bandwidth_gbps` 默认调为 30,000（配平需 >= 池聚合读带宽，按部署调整）。

## Deliverable

在票内 `## Answer` 记录每项定稿结论；作为 05 写规格的输入。
