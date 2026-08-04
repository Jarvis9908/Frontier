# 02 - Frontier 接入点与 tier 泛化改造盘点

Status: resolved
Type: research
Blocked by:

## Question

盘点 Frontier 多级 KV cache 现有实现的接入点，输出 RPS 第三层与「tier 泛化」改造的函数级清单：

- `TieredCacheManager` / `TierBlockRecord` / `KVCacheTier` / 状态机与 LRU/容量记账（`frontier/kv_cache/`）；
- load/store 事件类与 segment 语义（`frontier/events/kv_cache_load_*`、`kv_cache_store_*`）；
- `AnalyticalTierTransferPredictor` / `TransferBandwidthLedger` / `GdsIoBudget` / `SsdGcState`（`frontier/kv_cache_transfer/`）；
- `AnalyticalMultiLevelCacheConfig` 与 guard 校验、`SimulationConfig` 挂载、flat CLI（`frontier/config/`）；
- `vllm_v1_engine_replica_scheduler` 的 admission / store 扇出 / load 链 / layerwise 计划（`frontier/scheduler/`）；
- metrics / trace / Perfetto / trace check 不变量（`frontier/metrics/`、`frontier/trace/`）；
- 示例与测试基线（`examples/architecture/co-location/offline/`、`tests/unit/`）；
- 「tier 枚举参数化」的最小改造面：哪些硬编码 CPU/SSD 的分支要参数化，哪些可保持（GPU block pool、调度语义、事件类不变）。

## Deliverable

单一 Markdown 文件 `.scratch/rps-tier/research/02-frontier-integration-inventory.md`，含文件级/函数级接入点与改造范围评估（小/中/大）。

## Resolution

已解决。findings 落盘：`.scratch/rps-tier/research/02-frontier-integration-inventory.md`。

### Answer

核心结论：`TieredCacheManager` 的容量/LRU/计数/store/load 分支需按 `KVCacheTier` 枚举参数化（中量级改造，默认关闭零 diff）；load/store 事件类只需增量字段与分支；`TransferBandwidthLedger` 为字符串键账本可直接新增 `rps_*` 链路；`GdsIoBudget` / `SsdGcState` 可直接复用为 `RpsIoBudget` / per-server GC；guard 在 `frontier/config/config.py:6137`；A' 需要 `rps_ranks_per_node` 乘数（`bytes_per_block` 是 per-rank 字节，`vllm_v1_engine_replica_scheduler.py:369`）。

由 /research 子代理在 charting 会话中解决：claim → 调研 → 写 findings 文件 → 在票内追加 `## Answer`（gist + 链接）→ `Status: resolved` → 在 map.md 的 Decisions-so-far 追加一行上下文指针。
