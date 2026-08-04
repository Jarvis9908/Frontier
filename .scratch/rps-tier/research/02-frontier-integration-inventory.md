# 02 - Frontier 接入点与 tier 泛化改造盘点

Status: resolved
Type: research

## Answer（gist）

以下是 Frontier 多级 KV cache 的接入点清单与「新增 RPS 第三层 + tier 枚举参数化」的最小改造面评估。所有引用均为 `file:line`。

## 1. TieredCacheManager / TierBlockRecord / KVCacheTier

`frontier/kv_cache/tiered_cache_manager.py`：

- `KVCacheTier` 枚举：`GPU/CPU/SSD`（`:23-26`）；`TierBlockState`：`ABSENT/READY/WRITING/LOADING`（`:29-33`）；`TierLookupResult`：`HIT/MISS/HIT_PENDING/RETRY`（`:35-39`）。
- `TierBlockRecord`：`block_hash/tier/state/ref_cnt/last_access/size_bytes/num_layers/layer_progress/cpu_gpu_in_flight`（`:41-53`）——layerwise 进度已内建。
- **硬编码点（必须参数化）**：
  - 容量/账本：`_num_cpu_blocks`、`_num_ssd_blocks`、`_cpu_lru`、`_ssd_lru`、`_num_cpu_used_blocks`、`_num_ssd_used_blocks`、`_cpu_write_pending`、`_ssd_write_pending`（`:54-85`）→ 改为按 tier 的 dict。
  - 查询：`lookup()` 顺序写死 CPU->SSD（`:126-132`）；`lookup_tier()` 内 CPU/SSD 计数分支（`:134-158`）。
  - store：`begin_store` 的容量/evict/write_pending 分支（`:180-247`）；`complete_store`（`:250-284`）。
  - load：`begin_cpu_load`/`begin_ssd_load` 两个方法（`:302-378`）、`on_ssd_to_cpu_complete`（`:386-482`，含 SSD-only 瞬态暂存分支）、`on_cpu_load_complete`（`:485-540`）、`on_gds_load_complete`（`:543-578`，无 CPU 副本）、`on_ssd_load_failed`（`:581-600`）。
  - eviction：`_evict_lru_block` 的 per-tier 分支与计数（`:605-633`）；`make_stats` 输出（`:660-684`）。
- **保持不动**：`GPU block pool`（`frontier/kv_cache/replica_kv_cache_manager.py`）、`PrefixLookupResult`（`frontier/kv_cache/types.py:15-27`，需加 `rps_tokens/rps_hashes`）、调度语义、事件类形态。

## 2. load/store 事件类与 segment 语义

`frontier/events/kv_cache_load_start_event.py`：

- 已携带 `tier/segment/hashes/size_bytes/transfer_time_ms/request_ids/first_segment/domain_id/layer_id/num_layers`（`:30-76`）。
- `segment` 现为 `"ssd_to_cpu"` / `"cpu_to_gpu"` / `"ssd_to_gpu"`（GDS）；RPS 新增 `"rps_to_cpu"` / `"rps_to_gpu"`。
- GC 分支：`segment in ("ssd_to_cpu", "ssd_to_gpu")` 时查 `get_ssd_gc_state(domain_id)`（`:83-94`）；RPS 分支改为 `get_rps_gc_state(server_id)`。
- `to_dict()` 输出（`:158-178`）需加 `server_id`。

`frontier/events/kv_cache_store_start_event.py`：

- 已携带 `tier/transport/domain_id`（`:30-47`）；`handle_event` 中 `tier == SSD` 时走 GC（`:72-79`）；RPS 分支按 server_id 走 RPS GC。

## 3. 传输预测器与账本

`frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py`：

- 基础公式 `time = latency + size / (bw * efficiency / concurrency)`（`:25-44`）；压缩复用 `_effective_size_bytes`（`:46-53`）。
- 已有：`get_load_time_ms`（CPU->GPU）、`get_ssd_store_time_ms`、`get_ssd_to_cpu_load_time_ms`、GDS 族 `is_gds_mode/_gds_aligned_size_bytes/_gds_chunk_spec/_gds_transfer_time_ms/get_gds_*_time_ms`（`:126-238`）。
- RPS 新增：`get_rps_store_time_ms`、`get_rps_to_cpu_load_time_ms`、`get_rps_load_time_ms`（rdma 单段）、`get_rps_*_layer_load_time_ms`；对齐量化与 chunk 化复用 GDS 模式。

`frontier/kv_cache_transfer/bandwidth_ledger.py`：

- `TransferBandwidthLedger` 是字符串键账本（`begin/end/concurrency/make_stats`，`:9-40`），链接现为 `cpu` / `ssd_write` / `ssd_read`（+ `gds_read/gds_write` 运行时键）。
- RPS 新增运行时键：`rps_read` / `rps_write`（per-server 账本实例）与 `rps_switch_read` / `rps_switch_write`（全局 L1 switch 账本实例）。

`frontier/kv_cache_transfer/gds_io_budget.py`：

- `GdsIoBudget`：per-domain 注册池字节预算，`try_reserve/release`，FIFO 排队计数（`:16-67`）；RPS rdma 模式新增 `RpsIoBudget` 同构组件（或泛化复用），per-domain 实例，预留整 replica 字节。

`frontier/kv_cache_transfer/ssd_gc_state.py`：

- `SsdGcState.plan_io(direction, emit_at, duration_ms, build_end)` 返回 `(queued, end_time, gc_wait_ms, fired_pass)`（设计文档 `docs/roadmap/ssd-gc-long-tail-latency-design.md:219-260`）；RPS GC 复用该状态机，per-server 实例，seed = 42 + server_id。

## 4. 配置与 guard

`frontier/config/multi_level_cache_config.py`：

- `AnalyticalMultiLevelCacheConfig` 字段族：`cpu_capacity_gb/ssd_capacity_gb`、`enable_async_load/enable_layerwise_load/load_pipeline_depth/load_compute_interference_factor`、`enable_bandwidth_contention/cache_domains_per_replica/cache_domain_assignment`、`bandwidth_efficiency/store_threshold/blocks_per_transfer`、PCIe/SSD 带宽延迟、`ssd_io_mode` + `gds_*` 族、`enable_compression/compression_ratio`、`enable_ssd_gc` + `gc_*` 族（`:21-435`）。
- RPS 新增 `rps_*` / `l1_switch_*` 字段族 + `__post_init__` 校验（`:437-...`）。

`frontier/config/config.py`：

- `SimulationConfig._validate_multi_level_cache_config`（`:6137-6185`）：要求 `sys_arch == "co-location"`、`vllm_v1`、`enable_prefix_caching=True`，且 `cpu_capacity_gb > 0` 或 `ssd_capacity_gb > 0`；RPS 扩展为「CPU/SSD/RPS 至少一层 > 0」。

## 5. vllm_v1_engine_replica_scheduler 接入点

`frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py`：

- 初始化：per-domain `TieredCacheManager`（`:402-437`）、per-domain `_tier_bandwidth_ledgers`（`:416-418`）、`GdsIoBudget`（`:419-423`）、`SsdGcState`（`:425-435`）；RPS 新增 per-server `TieredCacheManager`（RPS-only 模式）、per-server 账本、全局 switch 账本、`RpsIoBudget`、per-server `SsdGcState`。
- 共享上下文：`frontier/kv_cache/shared_multi_level_cache.py`（`:285-307` 引用 `_shared_multi_level_cache_contexts`）。
- store fan-out：`on_cluster_stage_end`（`:2317-2412`）——store_entries 三元组 `(tier, link, duration_fn, transport)`；RPS 追加 RPS 条目并按 server 路由；`take_pending_multi_level_store_events`（`:2415-2453`）加 rdma 预算预留；`on_multi_level_cache_store_complete`（`:2456-2490`）按 tier/transport 释放账本与预算。
- load 链：`_record_multi_level_cache_load`（同步近似，`:1684-1742`）；异步 load 发放在 `take_pending_multi_level_load_events` 附近（`:2500-2770`，含 GDS/SSD 分支与 GC 槽位）；`on_multi_level_cache_load_segment_end` 的 `segment == "ssd_to_gpu"` 分支（GDS 等价物）。
- layerwise：`LayerwiseLoadPlan`（`frontier/scheduler/replica_scheduler/layerwise_load_plan.py`）已有 `transport: "staged" | "gds"`、`ssd_loaded_upto/loaded_upto`、`promoted_hashes`（`:34-108`）；RPS 增加 `transport="rps_staged"|"rps_rdma"` 与 `rps_loaded_upto` 链。
- 字节口径：`bytes_per_block = self._memory_planner.get_kv_cache_bytes_per_block(...)`（`:369`）为 **per-rank 字节**；A' 需要 `rps_ranks_per_node` 乘数（节点链路）与整 replica 乘数（共享账本）。

## 6. metrics / trace

`frontier/metrics/metrics_store.py`：

- `_multi_level_cache_metrics` 键族（`:363-377`）：`store_count/store_bytes/store_time_ms/load_count/load_bytes/load_time_ms/ssd_*` + `gds_*`。
- 事件回调：`on_multi_level_cache_store`（`:4757-...`，`transport` 入参）、`on_multi_level_cache_load_start`（`:4821-...`，`segment/tier/transport`）；RPS 新增 `rps_*` 计数与 per-server 统计。
- 最终统计：`make_multi_level_cache_stats`（`:2278-2330`）输出 `per_tier` / `per_node`；RPS 增加 `per_server` 与 switch/预算统计。

`frontier/trace/check.py`：

- 现有不变量 R1-R24（`:532-555`），其中 R16-R19 layerwise、R20-R24 GC；RPS 新增 R25（RPS layerwise load before compute）、R26（RPS GC blocked transfer end >= GC end）。

## 7. 示例与测试基线

- 示例：`examples/architecture/co-location/offline/` 下 `dense/moe_prefix_caching`、`deepseek_v4_pro_ascend_*`、`kimi_k3_ascend_*` 均通过 `--analytical_multi_level_cache_config_*` flags 配置；RPS 变体脚本沿用同款模板。
- 测试：`tests/unit/` 下 `test_multi_level_cache_config.py`、`test_multi_level_cache_lookup.py`、`test_ssd_gc_e2e.py`、`test_gds_multilevel_cache.py` 等；RPS 新增 `test_rps_multilevel_cache.py`，并保持「默认关闭 → 既有测试零 diff」。

## 8. 最小改造面评估

| 改造 | 量级 | 说明 |
| --- | --- | --- |
| `TieredCacheManager` tier 枚举参数化（容量/LRU/计数/store 分支） | 中 | 机械重构，默认 RPS 关闭时行为不变 |
| load 链参数化（`begin_<tier>_load`/`on_<tier>_complete`） | 中 | 保留 CPU/SSD 专用方法做兼容壳 |
| RPS per-server 注册表 + 路由 + 双层账本 + 预算 + GC | 中 | 新组件但复用现有账本/预算/GC 类 |
| 配置字段 + 校验 + guard | 小 | 沿 GDS 先例 |
| 事件类 segment/tier 扩展 + server_id | 小 | 增量字段与分支 |
| layerwise plan 扩展 | 小 | transport 枚举扩展 + 一条新进度链 |
| metrics/trace/check | 小 | 计数与两个新不变量 |
| V4/K3 示例脚本 + 测试 | 中 | 复制 GDS 脚本模板改 flags |
