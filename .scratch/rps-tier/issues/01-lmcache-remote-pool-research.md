# 01 - LMCache / Mooncake 远端池化实现调研

Status: resolved
Type: research
Blocked by:

## Question

从 LMCache 与 Mooncake 的参考实现中提取对 Frontier RPS tier 建模有借鉴意义的语义与机制，逐项给出源代码/文档位置引用：

- `RemoteBackend` / `RemoteConnector` 的连接与异步读写模型（`lmcache/v1/storage_backend/remote_backend.py`）；
- L2 adapter 接口与 Store/Prefetch 控制器（lookup-and-lock、prefix-only 加载、锁不变量；`docs/design/v1/distributed/l2_adapters/overall.md`）；
- transfer channel（NIXL / RDMA / UCX）的直读语义与注册缓冲（`docs/design/v1/distributed/transfer_channel/overall.md`）；
- Mooncake 分布式 KV 池（`mooncake_lookup_client.py`、`csrc/storage_backends/`）的池化/分片/lookup 语义；
- per-rank KV key 组织、chunk/对象粒度、eviction、pin/lock、layerwise retrieve（`CacheEngineKey.split_layers`、`layerwise_batched_get` 等）；
- 网络与缓冲池假设：带宽/延迟参数、buffer pool 大小、chunking、并发上限。

## Deliverable

单一 Markdown 文件 `.scratch/rps-tier/research/01-lmcache-remote-pool-research.md`，每条结论标注来源（本地仓库 `file:line` 或官方文档 URL）。

## Resolution

已解决。findings 落盘：`.scratch/rps-tier/research/01-lmcache-remote-pool-research.md`。

### Answer

核心结论：`RemoteBackend.get_blocking` 必须经本地 CPU 分配器（远端读 = 两段式 staged 的参考）；`MLA worker-id-as-0` 让远端只存一份整块 KV（支撑 A' 整 replica 字节口径）；L2 adapter 的 `lookup_and_lock` 对应 Frontier 的 LOADING pin（v1 不做远端锁）；transfer channel（NIXL/RDMA）的注册缓冲与对齐契约对应 rdma 模式与 `rps_buffer_pool_mb`；`CacheEngineKey.split_layers` / `layerwise_batched_get` 对应 layerwise 逐层门闩；Mooncake 的 master + 分片路由对应服务器路由（不建模 master）。

由 /research 子代理在 charting 会话中解决：claim → 调研 → 写 findings 文件 → 在票内追加 `## Answer`（gist + 链接）→ `Status: resolved` → 在 map.md 的 Decisions-so-far 追加一行上下文指针。
