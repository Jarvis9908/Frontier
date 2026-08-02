# 多级 KV Cache — 阶段 1：CPU-only 写穿 + 同步近似（设计与验证）

> 规则：每阶段先设计后开发；开发后回审视结构，再跑验证。

## 1. 阶段目标

阶段 1 只实现 **CPU 层**，并采用**同步近似**（不引入异步事件与等待状态）：

1. `TieredCacheManager`：CPU 副本池（容量、LRU 驱逐、READY/WRITING 状态、去重写穿）；
2. 写穿 store：batch 结束时把新完整块的 hash 写入 CPU 层（同步完成，不计仿真时间）；
3. 读取：admission 时 GPU → CPU → miss 三级查找；CPU 命中按外部 token 分配 GPU block，
   load 时间**计入请求 TTFT 分解**（同步近似，不移动事件时间线）；
4. 指标与 trace：新增 per-tier store/load 计数与 `kv_cache_store` / `kv_cache_load` span；
5. 全程默认关闭，不改变现有调度事件流。

## 2. 架构设计

### 2.1 同步近似模型（本阶段核心取舍）

阶段 1 **不创建 load/store 事件、不引入 `WAITING_FOR_KV_LOAD`**：

- store：batch 结束时在调度器内同步完成状态转移（WRITING → READY），
  用 predictor 计算 store 耗时只用于 span/指标展示；
- load：admission 时 CPU 命中块立即“视为已加载”（GPU block 直接分配并挂 hash），
  load 耗时累加到 `request.multi_level_cache_load_time`，TTFT 导出时加上该值；
- 事件时间线不动，避免影响现有全部时序测试；阶段 2 再用真实异步事件替换。

### 2.2 数据模型（`frontier/kv_cache/`）

```python
class KVCacheTier(str, Enum): GPU="gpu"; CPU="cpu"; SSD="ssd"
class TierBlockState(str, Enum): ABSENT; READY; WRITING; LOADING
class TierLookupResult(Enum): HIT; MISS; HIT_PENDING; RETRY   # 阶段1只用 HIT/MISS

@dataclass TierBlockRecord:
    block_hash; tier; state; ref_cnt; last_access; size_bytes

@dataclass PrefixLookupResult:
    gpu_blocks: list[KVCacheBlock]
    gpu_tokens: int
    cpu_tokens: int
    ssd_tokens: int      # 阶段1恒为0
    pending_tokens: int  # 阶段1恒为0
    cpu_hashes: list[Hashable]
```

`TieredCacheManager` 内部：

- `_records: dict[hash, dict[tier, TierBlockRecord]]`（每层独立副本）；
- `_cpu_lru: OrderedDict`（READY 块按 LRU 排序）；
- `begin_store(hashes)`：去重（已有 READY/WRITING 跳过）→ 容量满先 LRU 驱逐 → 标记 WRITING；
- `complete_store(hashes)`：WRITING → READY；
- `lookup(hash)`：READY → HIT 并 touch；WRITING → HIT_PENDING；无 → MISS。

### 2.3 KVCacheManager 扩展

- 构造参数增加 `multi_level_cache: TieredCacheManager | None = None`；
- `lookup_prefix_blocks(request) -> PrefixLookupResult`：沿 block hash 顺序查找，
  GPU 连续命中进 `gpu_blocks`，之后 CPU 连续命中进 `cpu_hashes`，首个全 miss 处停止；
- `allocate_slots(..., num_external_computed_tokens=0)`：外部 token 计入所需 block 数；
  block 顺序与 hash 顺序对齐，`cache_full_blocks` 会给外部 block 正确挂 hash；
- `_newly_cached_block_hashes[request.id]`：`cache_full_blocks` 首次挂 hash 的块记录到该集合；
- `take_newly_cached_block_hashes(request)`：batch 结束时 drain，供写穿 store。

### 2.4 容量换算

- `MemoryPlanner.get_kv_cache_bytes_per_block(block_size)`（新增公开方法）：
  `per_layer_per_block_bytes * num_layers`；
- `num_cpu_blocks = cpu_capacity_gb * 1024^3 // bytes_per_block`；
- `BaseReplicaScheduler` 保存 `self._memory_planner` 供 vllm_v1 scheduler 使用。

### 2.5 配置流（从 SimulationConfig 到 replica scheduler）

```text
Simulator --multi_level_cache_config--> BaseGlobalScheduler
  --> BaseClusterScheduler --> ReplicaSchedulerRegistry
  --> BaseReplicaScheduler(multi_level_cache_config=...) --> VLLMv1EngineReplicaScheduler
```

所有新参数默认 `None`，不改变其他 scheduler 的构造。

### 2.6 调度器接入（仅 MONOLITHIC + vllm_v1 + prefix caching）

- `__init__`：创建 `TieredCacheManager` 并传入 `ReplicaKVCacheManager`；
- admission（`_prepare_prefix_cache_admission` + 调度循环）：
  - 三级查找 → `prefix_cached_tokens = gpu_tokens + cpu_tokens`；
  - `allocate_slots(..., num_external_computed_tokens=cpu_tokens)`；
  - `request.on_multi_level_cache_load(load_time)`，记录 `load_start_time`；
- batch 结束（`on_cluster_stage_end`）：drain 新完整块 hash → `begin_store` + `complete_store`，
  把 store span 信息挂到 batch 上供 `GlobalBatchEndEvent` 记录；
- 保持现有 `on_cache_hit(prefix_cached_tokens)` 语义不变。

### 2.7 指标与 trace

- Request 新增 `multi_level_cache_load_time` / `multi_level_cache_load_start_time`；
- `TTFT_MULTI_LEVEL_LOAD` 分布；`_get_ttft_export_value` 返回
  `request.ttft + multi_level_cache_load_time`（同步近似）；
- `MetricsStore.on_multi_level_cache_batch_store(batch, ...)`：store 计数 + span；
- 请求完成时从 request 字段记录 load 计数 + span；
- span 命名：`kv_cache_store` / `kv_cache_load`，复用 TRANSFER kind，
  attrs 带 `tier` / `direction` / `bytes` / `transfer_time_ms`。

## 3. 代码改动清单

| 文件 | 改动 |
| --- | --- |
| `frontier/kv_cache/tiered_cache_manager.py`（新） | 分层数据模型 + CPU 副本池 |
| `frontier/kv_cache/types.py`（新） | `PrefixLookupResult` |
| `frontier/kv_cache/base_kv_cache_manager.py` | 三级查找、external tokens、新块 hash 跟踪 |
| `frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py`（新） | CPU store/load 耗时 |
| `frontier/scheduler/utils/memory_planner.py` | `get_kv_cache_bytes_per_block` |
| `frontier/scheduler/replica_scheduler/base_replica_scheduler.py` | 保存 memory_planner + 新参数 |
| `frontier/scheduler/cluster_scheduler/base_cluster_scheduler.py` | 透传参数 |
| `frontier/scheduler/global_scheduler/base_global_scheduler.py` | 透传参数 |
| `frontier/simulator.py` | 传入配置 |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | 接入查找/分配/batch-end store |
| `frontier/entities/request.py` | load 时间字段 |
| `frontier/metrics/constants.py` + `metrics_store.py` | TTFT 分解 + store/load 指标与 span |
| `frontier/events/global_batch_end_event.py` | 触发 batch store 指标 |
| `tests/unit/test_tiered_cache_manager.py`（新） | 分层单元测试 |
| `tests/unit/test_multi_level_cache_lookup.py`（新） | 三级查找/外部 token 分配集成测试 |

## 4. 验证设计

### 4.1 单元测试

- `TieredCacheManager`：lookup HIT/MISS、begin_store 去重、容量满 LRU 驱逐、
  WRITING 不可驱逐、complete_store 状态转移、stats 计数；
- `KVCacheManager`：GPU 命中 + CPU 命中的连续前缀、首个 miss 停止、
  `allocate_slots` external tokens 的 block 数与 hash 对齐、`take_newly_cached_block_hashes`；
- 关闭多级缓存时 `lookup_prefix_blocks` 与旧 `get_computed_blocks` 等价；
- 配置透传：默认 `None` 时其他 scheduler 构造不受影响。

### 4.2 集成验证

- 回归：`test_multi_level_cache_config.py`、`test_prefix_cache_cluster_validation.py`、
  `test_kv_transfer_completion_contract.py`、trace 三件套；
- 端到端冒烟：`moe_prefix_caching.sh` 基础上加 CPU 层参数跑 2 请求 fixture，
  验证仿真跑通且 metrics 中出现 store/load 计数、TTFT 增加 ≈ load 时间；
- trace：导出 Perfetto，出现 `kv_cache_store` span（batch 结束处）与
  `kv_cache_load` span（命中请求的 admission 处）。

### 4.3 通过标准

1. 全部单元/回归测试通过；
2. 关闭功能时 `lookup_prefix_blocks` 行为与旧路径一致（回归为零）；
3. 端到端冒烟跑通，metrics/trace 出现预期 store/load 记录；
4. 本阶段不引入新事件类型处理、不改变现有事件时间线。

## 5. 验证结果（2026-08-02）

### 5.1 结构审视

- `TieredCacheManager` / `KVCacheManager` / predictor / 配置流 / 指标均按第 2 节设计实现；
- 阶段 1 明确采用“记账级同步近似”：store/load 不建事件、不移时间线，
  load 时间通过 `_get_ttft_export_value` 计入 TTFT 分解（阶段 2 换成真实等待状态）；
- 非多级路径：`_prepare_prefix_cache_admission` 返回相同的 5 元组语义
  （cpu_hashes/cpu_tokens 恒为空），`lookup_prefix_blocks` 与旧 `get_computed_blocks` 等价；
- `on_cluster_stage_end` 基础签名增加可选 `_time` 参数，向后兼容。

### 5.2 测试结果

```text
pytest tests/unit/test_tiered_cache_manager.py \
      tests/unit/test_multi_level_cache_lookup.py -q
-> 12 passed

回归（配置/prefix 契约/KV transfer 契约/trace 三件套/PDD guard/缓存契约）：
-> 82 passed
```

### 5.3 端到端冒烟（dummy 模式 + 3 请求自造 trace）

场景：req0(t=0, hash 11|22) → 计算并写穿 CPU；req1(t=0.05, hash 33|44) 占满 4 个 GPU block
并逐出 req0 的 GPU 副本；req2(t=10, hash 11|22) → GPU miss、CPU hit。

```text
system_metrics.multi_level_kv_cache_statistics:
  store_count=2, store_bytes=33554432, load_count=1,
  load_bytes=8388608, load_time_ms=1.0986

request_metrics（TTFT 分解，ms）:
  req0: ttft=456.0, prefill=456.0, load=0
  req1: ttft=1318.0, prefill=456.0, load=0
  req2: ttft=457.0986, prefill=456.0, load=1.0986   # TTFT = prefill + load ✓

Perfetto 导出（python -m frontier.trace export <run_dir> --format perfetto）:
  kv_cache_store span x2（batch 结束处，blocks=2, bytes=16MiB）
  kv_cache_load span x1（t=10.0 admission 处，blocks=1, bytes=8MiB, dur=1.0986ms）
```

### 5.4 结论

阶段 1 验收通过：CPU-only 写穿 + 三级查找 + 同步 load 记账全部生效，
指标与 Perfetto span 可直观看到 store/load 流程；功能关闭时行为零变化。

下一阶段：阶段 2（异步状态机 + SSD + 真实等待时间线）的架构设计与验证设计。
