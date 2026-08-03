# GDS 多级 KV Cache — 阶段 1：核心直读路径与组合特性（设计与验证）

> 规则：每个阶段先完成架构设计与验证设计，再开发；开发后回审视结构，再跑验证。
> 完整设计见 [gds-multi-level-cache-design.md](./gds-multi-level-cache-design.md)；
> 配置骨架见 [gds-multi-level-cache-phase0.md](./gds-multi-level-cache-phase0.md)。

## 1. 阶段目标

在阶段 0 的配置骨架上实现 GDS 传输路径（对应设计文档 M1-M3）：

1. **M1 核心路径**：SSD tier 的 store 走 `gds_write` 直写、load 走单段
   `ssd_to_gpu` 直读；无 CPU 副本提升；GC 服务模型覆盖 GDS 读写；
2. **M2 组合特性**：layerwise GDS 单链路逐层流水线、回退计数、
   metrics/trace（`transport` attr）、两个一键示例脚本；
3. **M3 保真度**：`GdsIoBudget`（注册 GPU 池字节预算/切块/排队统计）、
   `gds_share_pcie_with_cpu`（GDS 与 CPU↔GPU 共享 PCIe 链路）。

## 2. 架构设计

### 2.1 核心路径

```text
staged（现状）: SSD READY --ssd_to_cpu--> SSD LOADING -> CPU 提升 -> cpu_to_gpu -> GPU
gds（新增）  : SSD READY --ssd_to_gpu--> SSD LOADING -------------------------> GPU
```

- 事件复用 `KV_CACHE_LOAD_START/END`，`segment="ssd_to_gpu"` 单段完成即
  `on_gds_load_complete` + `KVCacheManager.on_load_complete` + 重新调度；
- `KVCacheLoadStartEvent.handle_event` 的 GC 分支条件扩展为
  `segment in ("ssd_to_cpu", "ssd_to_gpu")`，同一 `SsdGcState` 服务；
- store 事件新增 `transport` 字段（默认 `"staged"`），透传到指标与 trace；
- 带宽账本新增链路键 `gds_read` / `gds_write`；`gds_share_pcie_with_cpu=True`
  时并入 `cpu` 链路键。

### 2.2 Layerwise GDS

`LayerwiseLoadPlan` 新增 `transport` 字段与 `ready_upto()` 进度模型：

- 纯 SSD 命中：计算门闩 = 直读链进度（`ssd_loaded_upto`）；
- 混合 CPU+SSD 命中：CPU→GPU 链仍是滞后写入方，门闩 = `loaded_upto`，
  CPU 链按 `ssd_loaded_upto` 门控（与 staged 语义一致）；
- 直读链严格串行（单 DMA 流），每层完成推进 `ssd_loaded_upto` 并恢复
  `PrefillLayerEndEvent` 等待批；
- `gds_in_flight_layers` 跟踪在飞层数，计划取消时归还池预算。

### 2.3 GdsIoBudget 与切块

- 每 domain 一个 `GdsIoBudget(pool_bytes = gds_buffer_pool_mb * MiB)`；
- 签发前 `try_reserve(size)`（超池传输按 `min(size, pool)` 预留，因为已在
  predictor 层按池切块串行化）；池满则 defer，`ReplicaScheduleEvent` 与
  batch end 都会重试 drain；
- `AnalyticalTierTransferPredictor.get_gds_*_time_ms` 做 4KB 对齐量化与
  串行切块（显式 `gds_chunk_size_mb` 或池大小），每块支付固定延迟；
- 统计：`pool_bytes / in_flight / peak / queued_attempts / admitted_transfers`。

## 3. 代码改动清单

| 文件 | 改动 |
| --- | --- |
| `frontier/config/multi_level_cache_config.py` | `ssd_io_mode` + `gds_*` 字段与校验（阶段 0） |
| `frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py` | GDS 时间模型（对齐/切块/单层变体） |
| `frontier/kv_cache_transfer/gds_io_budget.py`（新） | 池预算/排队统计 |
| `frontier/kv_cache/tiered_cache_manager.py` | `on_gds_load_complete`（无 CPU 提升） |
| `frontier/events/kv_cache_load_start_event.py` | GC 分支覆盖 `ssd_to_gpu` |
| `frontier/events/kv_cache_store_start_event.py` / `kv_cache_store_end_event.py` | `transport` 字段透传 |
| `frontier/events/replica_schedule_event.py` | 每次调度事件 drain deferred store |
| `frontier/scheduler/replica_scheduler/layerwise_load_plan.py` | `transport` / `ready_upto()` / `gds_in_flight_layers` |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | 传输解析、事件签发、段完成分支、layerwise 分支、预算咨询、stats |
| `frontier/metrics/metrics_store.py` | `gds_*` 计数与 span `transport` attr |
| `frontier/simulator.py` | per-node GDS 字段与 fallback 聚合 |
| `docs/cli/README.md`、`AGENTS.md` | release surface |
| `examples/architecture/co-location/offline/dense_gds_prefix_caching.sh`（新） | CPU+GDS 一键示例 |
| `examples/architecture/co-location/offline/dense_gds_only_prefix_caching.sh`（新） | GDS-only 一键示例 |
| `tests/unit/test_gds_multilevel_cache.py`（新） | 19 个 GDS 单元测试 |

## 4. 验证设计

### 4.1 单元测试

- 配置校验全分支（容量/异步/回退/对齐/参数）；
- predictor：对齐量化、池切块串行、并发均分、单层变体；
- 状态机：单段 `READY->LOADING->READY`、无 CPU 副本、layerwise pin、
  失败回滚；
- `GdsIoBudget`：预留/释放、超池预留 `min(size,pool)`、排队计数、峰值；
- flat CLI 生成全部 `gds_*` 参数。

### 4.2 端到端

- GDS-only / CPU+GDS / layerwise / 回退 / PCIe 共享 五类场景（dummy 模式）；
- trace check 全绿；Perfetto span 为单段 `ssd_to_gpu` + `transport=gds`；
- staged 基线零回归（全量 tests/unit 失败清单与 HEAD 逐条一致）。

## 5. 验证结果（2026-08-03）

### 5.1 测试结果

```text
pytest tests/unit/test_gds_multilevel_cache.py + 多级缓存相关套件
-> 68 passed

全量 tests/unit（排除 torch 缺失 3 个收集错误）：
基线（HEAD）: 55 failed / 953 passed / 8 skipped
改动后      : 55 failed / 974 passed / 6 skipped
失败清单 diff 为空 -> 零回归
```

### 5.2 端到端冒烟结论

1. GDS-only：store 直写（`gds_store_count=1`）、`gds_write` 链路峰值；
2. eviction trace：SSD 命中 → 单段 `ssd_to_gpu` load（`gds_load_count=1`），
   span 携带 `transport=gds`，时长含 4KB 对齐 + efficiency 0.8；
3. CPU+GDS：CPU 层优先命中，SSD store 仍走 GDS 直写；
4. layerwise：2 层直读、计算重叠、trace 全绿；
5. 回退：`gds_supported=False` → staged 两段 + `gds_fallback_count=4`；
6. `gds_share_pcie_with_cpu`：GDS 流量并入 `cpu` 链路峰值。

### 5.3 结论

M1-M3 验收通过：核心直读/直写路径、layerwise 流水线、池预算与回退语义全部
落地，默认 `staged` 行为零变化，示例脚本与文档就位。下一步按需校准 GDS
带宽参数（真实 gdsbench / nvbandwidth 数据）并做多域并发压力验证。
