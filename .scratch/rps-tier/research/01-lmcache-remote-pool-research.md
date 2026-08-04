# 01 - LMCache / Mooncake 远端池化实现调研

Status: resolved
Type: research

## Answer（gist）

以下是 LMCache/Mooncake 中对 Frontier RPS（远端池化存储）tier 建模有直接借鉴意义的语义与机制。所有结论均带本地仓库 `file:line` 引用。

## 1. RemoteBackend / RemoteConnector：连接与异步读写模型

`lmcache/v1/storage_backend/remote_backend.py` 是远端池化存储的参考后端：

- **连接生命周期**：`RemoteBackend.__init__` 通过 `CreateConnector(url, loop, local_cpu_backend, config, metadata)` 建立连接；连接失败后按 `min_reconnect_interval = 10s` 重连（`init_connection`，`remote_backend.py:93-140`）。
- **异步写（put）**：`submit_put_task` / `batched_submit_put_task` 把写任务提交到事件循环（`connection.put`），返回 `Future`，完成回调里计数 `put_failed_count`；`put_tasks` 集合去重（`remote_backend.py:158-265`）。
- **读（get）**：`get_blocking` / `batched_get_blocking` 是阻塞语义，`batched_get_non_blocking` 是异步语义，均有 `blocking_timeout_secs` 超时（默认 10s，`config.py:386`）。
- **远端读必须经过 CPU 内存**：`get_blocking` 要求 `local_cpu_backend` 非空（`remote_backend.py:212-216`），远端数据先落到本地 CPU 分配器，反序列化后再进入 GPU——即**两段式 staged 语义**（remote -> CPU -> GPU），这正是 Frontier RPS `staged` 模式的参考来源。
- **pin/unpin 是 no-op**：`RemoteBackend.pin/unpin` 直接返回 True（`remote_backend.py:470-478`）——远端池不做本进程内的 pin 语义，锁由 L2 adapter 的 `lookup_and_lock` 负责。
- **MLA worker-id-as-0 模式**：`remote_enable_mla_worker_id_as0` 开启后，非 worker 0 的 rank 不做 put，读时把 key 改写为 worker 0（`remote_backend.py:48-57, 107-110`）——即**远端只存一份整块 KV，各 rank 共享**。这与 Frontier RPS 的「整 replica 字节过共享账本」口径一致（A'）。
- **序列化/压缩**：远端路径经 `CreateSerde(config.remote_serde, ...)` 序列化（`remote_backend.py:60-63`），对应 Frontier 的 `enable_compression` 复用。

## 2. L2 adapter：Store/Prefetch 控制器与 lookup-and-lock

`docs/design/v1/distributed/l2_adapters/overall.md`：

- 每个 L2 adapter 暴露三根 eventfd：`store_efd`、`lookup_efd`、`load_efd`（`overall.md:52-62`），控制器按 fd 分发完成事件。
- `StoreController`：L1Manager `finish_write()` 触发 -> `StorePolicy.select_store_targets` -> `adapter.submit_store_task(keys, objs)` -> 完成后 `L2StoreResult(success, bytes_transferred)` 回填（`overall.md:129-196`）。
- `PrefetchController`：`lookup_and_lock` 原子检查存在性并加锁，防止 lookup 与 load 之间被驱逐（`overall.md:86-105`）；`submit_unlock` 为 fire-and-forget。
- **load 写目标缓冲区**：adapter 直接把数据写入调用方提供的缓冲区（`overall.md:107-115`）——对应 Frontier staged 的 CPU 暂存与 rdma 的 GPU 直写两种目标。
- 任务 ID 只在单 adapter 内唯一，跨 adapter 用 `(adapter_index, task_id)`（`overall.md:124-128`）——对应 Frontier 的 per-server 记账隔离。

## 3. transfer channel：NIXL / RDMA 直读与注册缓冲

`docs/design/v1/distributed/transfer_channel/overall.md`：

- transfer channel 提供 **peer-to-peer 读**：peer 把 L1 buffer 注册一次、交换元数据，之后从远端 peer 的 L1 buffer 直接读到本地（`overall.md:10-20`）；目前只支持 reads。
- `nixl` 实现基于 NIXL 绑定（RDMA/UCX），注册整块 L1 buffer，按页粒度构建 transfer descriptor（`overall.md:136-145`）。
- **对齐契约**：对象偏移需对齐注册区页粒度，页索引数学依赖对齐（`overall.md:128-135`）——对应 Frontier GDS 的 `gds_alignment_bytes`，RPS rdma 复用同款对齐量化。
- 配置面：`transfer_channel`、`nixl_backends`、`nixl_buffer_size`、`nixl_buffer_device`（cpu/cuda，`config.py:314-335`）；CPU 模式下 NIXL 共享 LocalCPUBackend 的 pinned pool（`config.py:795-810`），cuda 模式需要独立 `nixl_buffer_size`——对应 Frontier `rps_buffer_pool_mb`（rdma 注册缓冲预算）。

## 4. Mooncake 分布式 KV 池

- 客户端：`lmcache/v1/lookup_client/mooncake_lookup_client.py` —— `MooncakeLookupClient` 实现 `LookupClientInterface`，`setup_mooncake_store` + `MooncakeStoreConfig`（`master_server_address`、`metadata_server="P2PHANDSHAKE"`），`lookup` 逻辑与 cache engine 的 lookup 一致（`mooncake_lookup_client.py:22-88`）。
- 池化/分片在 C++ 层：`csrc/storage_backends/mooncake/connector.h/cpp`（连接管理、分片路由、lookup），`pybind.cpp` 暴露给 Python。
- 对 Frontier 的启示：Mooncake 的「master 元数据 + 分片路由」对应 RPS 的「server 路由（domain/session_hash/round_robin）+ per-server 容量账本」；v1 不需要建模 master 元数据服务本身。

## 5. per-rank key 组织、chunk 粒度、eviction、pin/lock、layerwise retrieve

- **per-rank key**：`CacheEngineKey` 含 `worker_id`（`lmcache/utils.py:400-457`），即 KV 对象天然带 rank 维度；`with_new_worker_id` 支持改写（`utils.py:536-542`）。
- **chunk 粒度**：`chunk_hash` 是对象粒度标识（`utils.py:410`），一个 chunk 可含多个 token。
- **逐层拆分**：`CacheEngineKey.split_layers(num_layers)` 生成 `LayerCacheEngineKey(layer_id=...)`（`utils.py:459-466, 587-600`）——对应 Frontier layerwise load 的逐层传输；Frontier 的 `TierBlockRecord.layer_progress` 是其 DES 等价物。
- **layerwise 批量取**：`storage_manager.layerwise_batched_get(keys[layers][chunks])` 按层产出 Future 生成器（`storage_manager.py:515-535`），每层取齐该层所有 chunk 才推进——对应 Frontier layerwise 的「逐层门闩 + pipeline_depth 预取」。
- **eviction/pin**：L2 侧由 `lookup_and_lock` 防驱逐；远端层 pin 为 no-op（见 §1）——RPS v1 沿用「LRU 驱逐 + LOADING pin」即可，不需要远端锁。

## 6. 网络与缓存池假设（参数）

| LMCache 参数 | 默认 | 语义 | Frontier RPS 对应 |
| --- | --- | --- | --- |
| `remote_url` | None | 远端存储地址 | `rps_num_servers` + 路由（不建模 URL） |
| `blocking_timeout_secs` | 10 | 远端读写超时 | 不建模（v1 不做故障注入） |
| `remote_serde` | naive | 远端序列化 | `enable_compression`/`compression_ratio` |
| `transfer_channel` / `nixl_backends` | None / ["UCX"] | 传输通道 | `rps_io_mode="rdma"` |
| `nixl_buffer_size` / `nixl_buffer_device` | None / cpu | 注册缓冲 | `rps_buffer_pool_mb` |
| `gds_buffer_size` | 128 MiB（文档） | GDS 注册池 | `rps_buffer_pool_mb` 默认 128.0 |

## 7. 对 Frontier RPS v1 建模的启示与不做清单

- `staged` 两段读（remote->CPU->GPU + CPU 副本提升）与 `RemoteBackend.get_blocking` + 自动写 LocalCPUBackend 完全对应（`storage_manager.py:478-497` 的 "auto-write remote data to local CPU cache" 即 read-through promotion）。
- `rdma` 单段直读与 transfer channel / NIXL 对应。
- 整块单副本（MLA worker-id-as-0、远端 pin no-op）支撑 A' 字节口径：共享账本记整 replica 字节。
- **v1 不做**：远端复制/HA、故障转移与超时重试、master 元数据服务、per-rank 分片对象级命中（保留整块命中近似）、L2 锁协议（用 LOADING pin 等价替代）。
