# GDS（GPUDirect Storage）多级 KV Cache 设计

> 状态：设计稿（待评审）
> 适用范围：`co-location`（MONOLITHIC）+ `vllm_v1` replica scheduler +
> `enable_prefix_caching=True` + `analytical` 多级缓存后端
> 参考实现：LMCache `GdsBackend` / `CuFileMemoryAllocator`、
> vLLM NIXL GDS backend、NVIDIA cuFile（GPUDirect Storage）语义

## 1. 背景与目标

### 1.1 现状

当前多级 KV Cache 支持两种低层组合：**CPU + SSD**（写穿 fan-out 到两层）与
**SSD-only**（`cpu_capacity_gb=0`，SSD 读仍分 `SSD->CPU->GPU` 两段，CPU 仅作
瞬时暂存，不保留持久副本）。所有 SSD I/O 在语义上都经过主机内存 / 页缓存：

- store：`GPU -> SSD`（`ssd_write` 链路，实际经 CPU 页缓存写盘）；
- load：`SSD -> CPU`（`ssd_read`）+ `CPU -> GPU`（`cpu` 链路）两段，且
  SSD 命中会附带把 CPU 副本提升为 READY（LMCache read-through 语义）。

### 1.2 GDS 是什么

GPUDirect Storage（GDS）通过 NVIDIA `cuFile` 驱动让 NVMe 控制器直接把数据
DMA 到 GPU 显存（读）或从 GPU 显存 DMA 写盘（写），绕过 CPU 内存与页缓存，
即"零拷贝"路径。它的关键物理/工程约束：

- 依赖文件系统支持（`nvidia-fs`；ext4/xfs 等），不支持时回退 POSIX I/O；
- 使用 `O_DIRECT`，要求 4KB 对齐的偏移、长度与 GPU 缓冲；
- 需要一块预先 `cuFileBufRegister` 的 GPU 内存池（LMCache 默认
  `gds_buffer_size=128MiB`），传输经该池（或用户注册的 KV tensor）进行；
- 读是**单段** `SSD -> GPU`，写是**单段** `GPU -> SSD`，没有 CPU 暂存、
  没有 CPU 副本提升副作用。

### 1.3 目标

1. 在现有 analytical 多级缓存中新增 **GDS 传输模式**：SSD tier 的 I/O
   路径可在 `staged`（现状）与 `gds`（直连 DMA）之间切换；
2. GDS 读 = 单段 `ssd_to_gpu`，GDS 写 = 单段直写（新链路 `gds_read` /
   `gds_write`）；GDS 命中不产生 CPU 副本提升；
3. 支持 **CPU + GDS** 与 **GDS-only** 两种组合（沿用现有容量字段语义）；
4. 与既有增强共存：`enable_bandwidth_contention`、layerwise load 流水线、
   SSD GC 长尾延迟、cache domain 多机多卡、structured trace / Perfetto；
5. 默认关闭：`ssd_io_mode="staged"` 时行为零变化。

### 1.4 非目标（本期明确不做）

- 把 GDS 建模成新的物理 tier（新容量/新副本池）——理由见第 2 节；
- 真实调用 cuFile / 模拟设备寄存器与 DMA 引擎细节；
- 多 GPU 与多 NVMe 的非对称亲和性矩阵（per-domain 单一带宽参数）；
- 压缩精细化、网络层（远程共享）——沿用现有"不做"边界；
- 修改 `pd-disaggregation`、`sglang` 等现有 guard。

## 2. 关键架构决策：GDS 是 SSD tier 的传输模式，而不是新 tier

### 2.1 候选方案对比

| 维度 | A：新增 `KVCacheTier.GDS` | B：新增 `MultiLevelCacheType.GDS` 配置类型 | **C：`ssd_io_mode` 传输模式（本设计）** |
| --- | --- | --- | --- |
| 物理语义 | 不准确：GDS 与 SSD 是同一块盘、同一份副本 | 不必要：与 analytical 共用全部字段 | 准确：同容量、同副本，仅 I/O 路径不同 |
| 容量记账 | 需 guard 禁止 GDS 与 SSD 同时开启，否则双算 | 同左 | 天然单一份容量 |
| 状态机/LRU | 复制一份 SSD 状态机与 LRU | 复用 SSD tier | 完全复用 SSD tier 状态机/LRU |
| 命中语义 | GPU→CPU→GDS 与 GPU→CPU→SSD 并存反而失真 | 同左 | 查找顺序不变（GPU→CPU→SSD） |
| 指标/trace | 需要 tier 与介质双重维度 | 同左 | `tier=ssd` + `transport=gds` 一个属性即可 |
| 实现成本 | 高（重复状态机） | 中（字段重复） | 低（只改传输路径选择） |

### 2.2 结论

采用方案 C：在 `AnalyticalMultiLevelCacheConfig` 上新增 `ssd_io_mode`，
`"staged"` 为现状、`"gds"` 为 GPUDirect Storage。这与 LMCache
（`local_disk` 与 `gds` 是同一文件系统上的不同 I/O 后端）和 vLLM NIXL
（GDS 作为传输 backend 挂在存储层下）的抽象一致，也与本仓库"增强以配置字段
演进、默认关闭零行为变化"的既有模式一致（如 `enable_ssd_gc`）。

## 3. 语义对比：staged vs gds

| 维度 | staged（现状） | gds（新增） |
| --- | --- | --- |
| store 链路 | `gpu_to_ssd`（`ssd_write`） | `gds_write`（O_DIRECT 直写 DMA） |
| load 段数 | 2 段：`ssd_to_cpu` + `cpu_to_gpu` | 1 段：`ssd_to_gpu` |
| CPU 副本提升 | 有（SSD 命中后 CPU WRITING→READY） | 无 |
| SSD-only 暂存 | 瞬时 CPU 暂存（LMCache 语义） | 无（零拷贝直达 GPU） |
| 带宽/延迟参数 | `cpu_to_ssd_*` + `gpu_to_cpu_*` | `gds_read_*` / `gds_write_*` |
| 对齐量化 | 无 | 4KB（可配）对齐尺寸取整，只影响时长 |
| 并发模型 | 同链路均分带宽 | 同链路均分带宽 + 注册 GPU 池字节预算/切块 |
| layerwise | 跨链路流水线（SSD 读与 PCIe 拷贝重叠） | 单链路逐层流水线（直读串行 + 计算重叠） |
| SSD GC 交互 | `ssd_read`/`ssd_write` 受 GC 服务模型影响 | `gds_read`/`gds_write` 同一物理设备，同样受 GC 影响 |
| 回退 | — | 文件系统不支持 GDS 时按 staged 两段执行并计数 |

## 4. 总体架构

```mermaid
flowchart LR
    subgraph Replica["vllm_v1 ReplicaScheduler"]
        A[admission/lookup] --> B[KVCacheManager]
        B --> C[GPU BlockPool]
        B --> D[TieredCacheManager]
        D --> E[SSD Tier 副本池/LRU<br/>(tier 不变)]
        E --> F[TierTransferPredictor<br/>gds_read/gds_write 参数]
        E --> G[GdsIoBudget<br/>池预算/切块/队列]
        E --> H[SsdGcState<br/>物理设备服务模型]
        E --> I[TransferBandwidthLedger<br/>gds_read/gds_write 链路]
    end
    F <--> J[Load/Store 事件<br/>segment=ssd_to_gpu]
    J --> K[DES 事件循环]
    K --> L[ReplicaScheduleEvent]
    L --> A
```

关键分层原则：

1. **tier 层不变**：`TierBlockRecord` 仍以 `tier=SSD` 记录副本；GDS 只改变
   该 tier 的传输路径，不改变容量、查找顺序、驱逐与 pin 语义；
2. **事件层扩展而非新增**：复用 `KV_CACHE_LOAD_START/END`，load segment
   枚举新增 `ssd_to_gpu`；不新增 `EventType`，trace schema 不变；
3. **传输层新增两个组件**：predictor 新增 `get_gds_*_time_ms`（含对齐量化），
   `GdsIoBudget`（per-domain 注册池字节预算）在事件签发前咨询；
4. **GC 面向物理设备**：`SsdGcState.plan_io(direction=read/write)` 对
   `gds_read`/`gds_write` 同样生效，无需改 GC 状态机；
5. **回退是运行时属性**：`ssd_io_mode="gds"` 且某 domain 的
   `gds_supported=False` 时，该 domain 的 SSD 传输自动走 staged 语义并计
   `gds_fallback_count`。

## 5. 配置设计

在 `AnalyticalMultiLevelCacheConfig`（`frontier/config/multi_level_cache_config.py`）
新增字段（全部默认保持现状）：

```python
ssd_io_mode: str = "staged"          # "staged" | "gds"
gds_read_bandwidth_gbps: float = 56.0   # NVMe Gen4 直读典型峰值（需校准）
gds_write_bandwidth_gbps: float = 28.0  # 直写典型峰值
gds_read_latency_ms: float = 0.02       # cuFile 固定开销量级
gds_write_latency_ms: float = 0.05
gds_alignment_bytes: int = 4096         # O_DIRECT 对齐
gds_buffer_pool_mb: float = 128.0       # 每 domain 注册 GPU 池（LMCache 默认）
gds_chunk_size_mb: float = 0.0          # 0 = 不主动切块（超过池容量时按池切）
gds_fallback_to_staged: bool = True     # 运行时 gds_supported=False 时回退
gds_share_pcie_with_cpu: bool = False   # 高级：与 cpu 链路共享 PCIe 带宽
```

`__post_init__` 校验：

- `ssd_io_mode == "gds"` 时要求 `ssd_capacity_gb > 0`（GDS 是 SSD tier 的模式）；
- `ssd_io_mode == "gds"` 时要求 `enable_async_load=True`（DMA 异步事件语义，
  同步近似路径不支持）；
- `gds_alignment_bytes` 为 2 的幂且 ≥ 512（NVMe 扇区/4KB 页约束）；
- `gds_buffer_pool_mb > 0`，`gds_chunk_size_mb >= 0`（0 = 不主动切块）；
- `gds_fallback_to_staged=True` 时不额外校验（staged 参数必须仍有效）；
- `gds_share_pcie_with_cpu=True` 时，`gds_read/gds_write` 在账本中合并到
  `cpu` 链路键（与 CPU↔GPU 传输共享 PCIe 带宽）。

扁平 CLI：

```text
--analytical_multi_level_cache_config_ssd_io_mode gds
--analytical_multi_level_cache_config_gds_read_bandwidth_gbps 56.0
--analytical_multi_level_cache_config_gds_write_bandwidth_gbps 28.0
--analytical_multi_level_cache_config_gds_buffer_pool_mb 128.0
```

Release guard 沿用现有 `_validate_multi_level_cache_config()`（co-location +
`vllm_v1` + prefix caching + 至少一层容量 > 0），不新增架构 guard。

## 6. 数据模型与状态机

### 6.1 常量/枚举

- load segment 常量：`"ssd_to_gpu"`（与现有 `"ssd_to_cpu"`、`"cpu_to_gpu"`
  并列，放在事件与调度器共享的常量处）；
- 带宽链路键：`"gds_read"`、`"gds_write"`（`TransferBandwidthLedger` 本身是
  字符串键，无需硬编码；文档与指标统一命名）；
- `TierBlockRecord`、`KVCacheTier`、`TierLookupResult` 均不变。

### 6.2 状态转移（GDS 路径）

| 事件 | 前置状态 | 后置状态 | 说明 |
| --- | --- | --- | --- |
| StoreStart（GPU→SSD 直写） | SSD ABSENT | SSD WRITING | 与 staged 完全一致 |
| StoreEnd 成功 | SSD WRITING | SSD READY | 复用 `complete_store(SSD)` |
| LoadStart（ssd_to_gpu） | SSD READY | SSD LOADING | 复用 `begin_ssd_load` |
| LoadEnd 成功 | SSD LOADING | SSD READY | 新增 `on_gds_load_complete`，无 CPU 副本 |
| Load 失败 | SSD LOADING | SSD READY | 复用 `on_ssd_load_failed` |

`on_gds_load_complete(hashes, layer_id=0, num_layers=1)`：把 SSD LOADING 副本
置回 READY、解 pin、刷 LRU；layerwise 时按 `layer_progress` 推进，全部层完成
才解 pin（与现有 layerwise 记账一致）。**不调用**
`on_ssd_to_cpu_complete` / `on_cpu_load_complete`，因此不产生 CPU 副本。

## 7. 事件与调度集成

### 7.1 事件类（改动很小）

- `KVCacheLoadStartEvent` / `KVCacheLoadEndEvent`：无需改字段，`segment`
  透传 `"ssd_to_gpu"`；
- `KVCacheLoadStartEvent.handle_event()`：GC 分支条件从
  `segment == "ssd_to_cpu"` 扩展为 `segment in ("ssd_to_cpu", "ssd_to_gpu")`，
  使 GDS 直读也经过 `SsdGcState.plan_io(direction="read")`；
- `KVCacheStoreStartEvent.handle_event()`：tier==SSD 时已走 GC，无需改动。

### 7.2 调度器（`vllm_v1_engine_replica_scheduler.py`）

**store 扇出（`on_cluster_stage_end`）**：按 `ssd_io_mode` 选择
`(link, duration_fn)`：staged 用 `("ssd_write", get_ssd_store_time_ms)`，
gds 用 `("gds_write", get_gds_store_time_ms)`；池预算咨询 `GdsIoBudget`。

**async load 签发（`take_pending_multi_level_load_events`）**：GDS 模式下
`ssd_hashes` 只发一个 `KVCacheLoadStartEvent(tier=SSD, segment="ssd_to_gpu",
first_segment=True)`，链路 `gds_read`；CPU 命中部分仍按 `cpu_to_gpu` 与
其并行。CPU+GDS 混合命中时两链路并发（与现状 CPU+SSD 并行语义一致）。

**段完成（`on_multi_level_cache_load_segment_end`）**：新增
`segment == "ssd_to_gpu"` 分支，等价于现状 `cpu_to_gpu` 终段：

```text
on_gds_load_complete(hashes)
kv_cache_manager.on_load_complete(hashes, success=True)
ledger.end("gds_read")
移出 _pending_multi_level_load_requests
→ ReplicaScheduleEvent 重新调度
```

**同步近似路径（`_record_multi_level_cache_load`）**：GDS 模式不进入
（配置校验已要求 `enable_async_load=True`），函数内按模式分支防御即可。

**layerwise（`take_pending_layerwise_load_events` / `_on_layerwise_load_segment_end`）**：

- `LayerwiseLoadPlan` 增加 `transport: str`（`"staged" | "gds"`），创建时按
  domain 的 `gds_supported` 决定；GDS 模式下 `promoted_hashes` 机制闲置，
  `ssd_loaded_upto` / `next_ssd_load_layer` 复用作直读链进度；
- GDS 分支：逐层发 `ssd_to_gpu`（同一 `gds_read` 链路串行），按
  `pipeline_depth` 预取；段完成推进 `loaded_upto`（计算门闩），链下一层，
  恢复 prefill 计算链（复用现有 `PrefillLayerEndEvent` 门闩机制）；
- 回退域（`gds_supported=False`）的 plan 保持 staged 语义，避免运行时切换。

### 7.3 `GdsIoBudget`（新组件，per domain）

模拟"注册 GPU 池"的有限并发语义，与 `TransferBandwidthLedger`（带宽均分）正交：

- 每 domain 一个实例（生命周期与 `_ssd_gc_states` 相同，调度器 `__init__`
  创建，挂在 `_gds_io_budgets: Dict[int, GdsIoBudget]`）；
- 签发 transfer 前 `reserve(bytes)`：池满则放入 FIFO 队列（不新增 EventType，
  事件延后到 `ReplicaScheduleEvent` 下一次签发循环再取）；
- 单次 transfer 超过可用池时按 `gds_chunk_size_mb`（0 则按池大小）切块，
  块之间串行，且每块仍参与同链路带宽均分；
- `end()` 释放并唤醒队列；统计 `pool_peak_usage_mb`、`chunk_count`、
  `queued_transfer_count`。

### 7.4 SSD GC 集成

`SsdGcState` 不改：`plan_io(direction="read"|"write")` 按物理设备服务模型
（`degraded_bandwidth` / `full_block`）作用于 GDS 事件；GC 触发计数仍由
SSD store 完成量驱动（GDS 直写同样计入）。GDS 事件排队时与 staged 事件共用
同一 `release_ssd_io_slot` 队列语义（按 direction 分队列，不按传输模式分）。

## 8. 时间模型

`AnalyticalTierTransferPredictor` 新增：

```text
aligned_size = ceil(size_bytes / gds_alignment_bytes) * gds_alignment_bytes

get_gds_load_time_ms(num_blocks, bytes_per_block, concurrency=1)
  = gds_read_latency_ms + aligned_size / (gds_read_bw * efficiency / concurrency)

get_gds_store_time_ms(...) 同理用 gds_write_* 参数
get_gds_layer_load_time_ms(num_blocks, bytes_per_block, num_layers, ...)
  = 单层字节按层均分后应用对齐量化
```

- 对齐只影响时长，不影响 `size_bytes` 容量记账与字节统计；
- `gds_share_pcie_with_cpu=True` 时，账本层把 `gds_read/gds_write` 合并到
  `cpu` 链路键（concurrency 与 CPU↔GPU 传输合并计算）；
- 回退：transfer 走 `get_ssd_to_cpu_load_time_ms` + `get_load_time_ms`
  （staged 两段），store 走 `get_ssd_store_time_ms`，并计 fallback 计数。

## 9. 指标与 trace

### 9.1 指标

- `multi_level_cache_metrics` 新增：`gds_load_count`（segment=ssd_to_gpu 的
  首段）、`gds_store_count`（transport=gds 的 SSD store）、
  `gds_fallback_count`、`gds_pool_peak_usage_mb` / `gds_chunk_count` /
  `gds_queued_transfer_count`（M3 池实现后）；
- 现有 `ssd_*` 计数保留（tier 级口径，不因传输模式变化）；
- `system_metrics["multi_level_kv_cache_statistics"]` 增加 `gds` 小节，
  `make_multi_level_cache_stats()` 每个 domain 输出
  `ssd_io_mode` / `gds_supported`；
- 请求级 TTFT 分解不变：`multi_level_cache_load_time` 累加单段时长，GDS
  单段自然小于 staged 两段。

### 9.2 trace / Perfetto

- `kv_cache_load` span attrs 增加 `transport: "gds"|"staged"`（store 同理）；
- `segment=ssd_to_gpu` 的 span 单段可见；layerwise 时 `layer_id` 沿用现有
  Perfetto 层 lane 导出，无需改导出器；
- trace check 不变量不变（R1-R9），无需扩展 schema。

## 10. 代码改动清单

| 文件/模块 | 改动 |
| --- | --- |
| `frontier/config/multi_level_cache_config.py` | `ssd_io_mode` + `gds_*` 字段与校验 |
| `frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py` | `get_gds_*_time_ms`（含对齐量化、单层变体） |
| `frontier/kv_cache/tiered_cache_manager.py` | `on_gds_load_complete`；stats 可选加 `gds_*` 计数 |
| `frontier/kv_cache_transfer/gds_io_budget.py`（新） | 注册池预算、切块、FIFO 队列、统计 |
| `frontier/events/kv_cache_load_start_event.py` | GC 分支条件扩展 `ssd_to_gpu` |
| `frontier/scheduler/replica_scheduler/layerwise_load_plan.py` | `transport` 字段与 GDS 进度语义 |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | 模式判定、store/load 签发、段完成分支、layerwise 分支、`GdsIoBudget` 实例化与咨询、stats |
| `frontier/metrics/metrics_store.py` | `gds_*` 计数、span `transport` attr、最终统计块 |
| `docs/cli/README.md`、`AGENTS.md` | release surface 与 CLI 表格 |
| `examples/architecture/co-location/offline/dense_gds_prefix_caching.sh`（新） | CPU+GDS 一键示例（复用 prefix fixture） |
| `examples/architecture/co-location/offline/dense_gds_only_prefix_caching.sh`（新） | GDS-only 一键示例 |
| `tests/unit/test_gds_multilevel_cache.py`（新） | GDS 单元测试（见第 11 节） |
| `tests/unit/test_multi_level_cache_config.py` | 配置校验分支扩展 |

## 11. 测试计划

### 11.1 单元测试

- 配置：`gds` 要求 `ssd_capacity_gb>0`、要求 `enable_async_load=True`；
  对齐参数非法值报错；默认 `staged` 零行为变化；
- predictor：对齐量化（非 4KB 倍数尺寸时长取整）、并发均分、单层变体；
- 状态机：GDS 单段 `READY→LOADING→READY`、失败回滚、**不产生 CPU 副本**
  （`num_cpu_used_blocks` 不变）、LOADING pin 不可驱逐；
- 池预算：切块串行、池满排队、峰值统计；
- 回退：`gds_supported=False` 时走 staged 两段、`gds_fallback_count` 递增；
- GC：GDS 读写受 `degraded_bandwidth` / `full_block` 服务模型影响；
- layerwise：GDS 直读链串行 + 计算重叠，关键路径
  `TTFT ≈ max(总直读, 总计算) + 首层填充` 与解析解对照；
- 混合命中：CPU+GDS 两链路并发、顺序完成互不依赖。

### 11.2 集成测试

- 共享 prefix fixture：CPU+GDS 与 GDS-only 各跑一轮，`gpu/cpu/gds` hit
  数与 store/load 事件数一致；
- 对比 staged：同参数下 GDS 请求 TTFT 增量 ≈ 单段直读时长，小于 staged
  两段之和；SSD-only 场景无 CPU 暂存（无 CPU 副本写入）；
- Perfetto：`kv_cache_load` span 为单段 `segment=ssd_to_gpu` +
  `transport=gds`；layerwise 时 span 分布在层 lane 上；
- 回归：`ssd_io_mode=staged` 下全量现有测试零 diff（含
  `test_multi_level_cache_lookup.py`、`test_ssd_gc_e2e.py`）。

## 12. 实施里程碑

| 里程碑 | 内容 | 验收 |
| --- | --- | --- |
| M0 骨架 | 配置字段+校验、predictor `gds_*` 方法、链路键、`on_gds_load_complete` 空实现 | 默认 `staged` 全量现有测试通过 |
| M1 核心路径 | 单段 load/store 事件签发与段完成分支、GC 条件扩展、状态机落地 | CPU+GDS 与 GDS-only 集成场景跑通；staged 回归零 diff |
| M2 组合特性 | layerwise 直读流水线、回退计数、metrics/trace（`transport` attr）、示例脚本 | layerwise 解析解对照、Perfetto 可见 `ssd_to_gpu` 单段 span |
| M3 保真度 | `GdsIoBudget` 池/切块/队列、`gds_share_pcie_with_cpu`、文档与 e2e 验证 | 池峰值/排队统计正确；全套单元+集成+回归通过 |

## 13. 风险与开放问题

1. **带宽参数校准**：GDS 默认值（读 56 Gbps / 写 28 Gbps）仅为 NVMe Gen4
   直读峰值量级，需用真实 GDS 环境（gdsbench / nvbandwidth）校准后再发布；
2. **PCIe 共享建模**：GDS DMA 与 CPU↔GPU 拷贝共享 root complex，默认不合并
   链路偏乐观；`gds_share_pcie_with_cpu` 提供显式开关，默认 False 保持现状；
3. **直读并发粒度**：`blocks_per_transfer` 在 GDS 模式下按"一个请求一个
   DMA 流"处理，多块并发 vs 单流合并的粒度选择需要与真实 cuFile 行为对照；
4. **回退与 layerwise 交互**：回退域 plan 固定 staged 语义避免运行时切换，
   但混合域部署（部分机器支持 GDS）的指标解释需文档化；
5. **异构 NVMe-GPU 亲和性**：非对称 PCIe 拓扑（GPU 与 NVMe 不在同一
   switch）暂以 per-domain 单一带宽参数近似，后续可扩展亲和性矩阵。
