# 多级 KV Cache — 阶段 2：异步状态机 + SSD 双层（设计与验证）

> 规则：每阶段先设计后开发；开发后回审视结构，再跑验证。

## 1. 阶段目标

阶段 1 的 store/load 是“记账级同步近似”。阶段 2 把它们变成**真实的事件驱动异步流程**：

1. **M1：异步状态机 + 事件（CPU 层）**
   - 新增 `KVCacheStoreStart/EndEvent`、`KVCacheLoadStart/EndEvent`；
   - store：batch 结束时发事件，WRITING →（事件完成）→ READY；
   - load：admission 命中 CPU 后分配 GPU block、发起 load 事件，请求进入
     `WAITING_FOR_KV_LOAD`，load 完成才重新调度计算；
2. **M2：SSD 层 + 两段式 load**
   - SSD 副本池（容量/LRU/状态，与 CPU 层独立）；
   - 写穿 fan-out：batch 结束时同时向 CPU、SSD 各发 store 事件；
   - 读取顺序 GPU → CPU → SSD；SSD 命中走 `SSD→CPU→GPU` 两段事件，
     段 1 完成时在 CPU 层顺带建立副本（提升副作用）；
3. TTFT 变为真实时间线（prefill 实际等待 load 完成），并保留指标分解。

## 2. 架构设计

### 2.1 事件驱动的 store（M1）

```text
ClusterBatchEndEvent（MONOLITHIC）
  -> replica_scheduler.on_cluster_stage_end(batch, time)
     - drain 新完整块 hashes
     - TieredCacheManager.begin_store(hashes, tier)   # WRITING + pin
     - 生成 pending store 描述（tier、hashes、bytes、duration_ms）
  -> replica_scheduler.take_pending_multi_level_store_events(time, ...)
     - 返回 KVCacheStoreStartEvent 列表（每层一个事件，fan-out 并行）
  -> KVCacheStoreStartEvent.handle
     - metrics/trace span（ts=事件时间，dur=预测耗时）
     - 生成 KVCacheStoreEndEvent(time + dur)
  -> KVCacheStoreEndEvent.handle
     - TieredCacheManager.complete_store(hashes, tier)
     - 不阻塞任何请求，无需重新调度
```

`enable_async_load=False`（同步近似）时保留阶段 1 的即时记账路径，不产生 store 事件。

### 2.2 事件驱动的 load（M1）

```text
ReplicaScheduleEvent（admission）
  -> lookup_prefix_blocks(): GPU hits + CPU hits（+ SSD hits in M2）
  -> allocate_slots(num_external_computed_tokens=...)
     - GPU block 仍立即挂 hash，但 hash 加入 _pending_load_hashes（门控查找）
  -> 请求加入 _pending_multi_level_load_requests，不弹出等待队列
  -> take_pending_multi_level_load_events(time, ...)
     - 返回 KVCacheLoadStartEvent(cpu->gpu, hashes)
  -> LoadStartEvent.handle
     - TieredCacheManager.begin_cpu_load(hashes)  # CPU READY -> LOADING + pin
     - 生成 LoadEndEvent(time + dur)
  -> LoadEndEvent.handle
     - on_cpu_load_complete: CPU LOADING -> READY（副本保留）
     - KVCacheManager.on_load_complete: 移除 _pending_load_hashes
     - 请求移出等待集合；request.on_multi_level_cache_load(累计时长)
     - 生成 ReplicaScheduleEvent -> 重新 admission，GPU 直接命中
```

关键语义（对齐 vLLM `WAITING_FOR_REMOTE_KVS`）：

- 等待加载的请求**留在等待队列**（不占 token budget、不参与 preemption）；
- 其已分配 GPU block 计入占用，天然形成背压；
- 其他请求查找同一 hash 时，若 hash 在 `_pending_load_hashes` 中 →
  视为 HIT_PENDING（本次跳过，下个调度再试），避免读到未就绪数据；
- admission 循环对 pending 请求直接跳过（防止重复分配）。

### 2.3 SSD 层与两段式 load（M2）

数据模型扩展（`TieredCacheManager`）：

```python
# 每层独立：num_cpu_blocks/_cpu_lru 与 num_ssd_blocks/_ssd_lru
# 每层独立状态：READY / WRITING / LOADING / ABSENT
begin_store(hashes, tier)      # 按层去重 + 按层 LRU 驱逐 + WRITING
complete_store(hashes, tier, success)
begin_cpu_load(hashes)         # CPU READY -> LOADING（pin）
begin_ssd_load(hashes)         # SSD READY -> LOADING（pin）
on_ssd_to_cpu_complete(hashes) # SSD LOADING->READY；CPU 建立 WRITING->READY 副本
on_cpu_load_complete(hashes)   # CPU LOADING->READY（副本保留）
```

SSD 命中流程：

```text
LoadStartEvent(ssd->cpu) -> LoadEndEvent(ssd->cpu)
  - SSD READY（副本保留）
  - CPU 层写入提升副本（容量不足则尝试 LRU 驱逐；仍失败则本次 load 失败，请求稍后重试）
  - 生成 LoadStartEvent(cpu->gpu)
LoadStartEvent(cpu->gpu) -> LoadEndEvent(cpu->gpu)
  - CPU LOADING -> READY
  - KVCacheManager.on_load_complete -> 请求重新调度
```

### 2.4 lookup 与门控

- `PrefixLookupResult` 增加 `ssd_hashes`；
- `lookup_prefix_blocks`：GPU 连续命中 → CPU 连续命中 → SSD 连续命中；
  CPU/SSD 记录为 WRITING/LOADING 或 hash 在 `_pending_load_hashes` 中 →
  `pending_tokens` 累计并停止（RETRY 语义）；
- `store_threshold >= 2` 时按 lookup 次数过滤冷块（默认 1 = 全存，对齐 vLLM）；
- `_pending_load_hashes` 门控优先于 GPU 块池查找。

### 2.5 TTFT 与指标

- 异步模式：时间线真实后移，`request.ttft` 已包含 load 等待；
  `_get_ttft_export_value` **不再重复加** load 时间
  （`request.multi_level_cache_load_accounted_in_timeline=True` 时跳过）；
- 同步模式：保持阶段 1 行为（导出时加 load 时间）；
- span：store/load 在事件中记录（tier/direction/bytes/duration 属性齐全）；
- system metrics 增加 SSD 计数（store/load/evict/占用）。

## 3. 代码改动清单

| 文件 | 改动 |
| --- | --- |
| `frontier/events/kv_cache_store_start_event.py` / `_end_event.py`（新） | store 事件对 |
| `frontier/events/kv_cache_load_start_event.py` / `_end_event.py`（新） | load 事件对（含两段式） |
| `frontier/events/__init__.py` | 导出新事件 |
| `frontier/kv_cache/tiered_cache_manager.py` | SSD 层、LOADING 状态、两段式回调、store_threshold |
| `frontier/kv_cache/types.py` | `ssd_hashes` |
| `frontier/kv_cache/base_kv_cache_manager.py` | SSD 查找、`_pending_load_hashes` 门控、`on_load_complete` |
| `frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py` | SSD 段耗时 |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | 异步分支、pending 集合、事件生成、load 计划 |
| `frontier/events/replica_schedule_event.py` | 挂载 load 事件（含空 batch 场景） |
| `frontier/events/cluster_batch_end_event.py` | 挂载 store 事件 |
| `frontier/entities/request.py` | timeline 记账标记 |
| `frontier/metrics/metrics_store.py` + `constants.py` | SSD 指标、TTFT 去重逻辑 |
| `tests/unit/test_tiered_cache_manager.py` | SSD/异步状态测试 |
| `tests/unit/test_multi_level_cache_lookup.py` | SSD 查找与门控测试 |

## 4. 验证设计

### 4.1 单元测试

- SSD：store 去重、容量/LRU 驱逐、WRITING/LOADING 不可驱逐；
- 两段式：`begin_ssd_load -> on_ssd_to_cpu_complete（CPU 副本建立）-> begin_cpu_load -> on_cpu_load_complete`；
- 提升副本容量不足：CPU 满且无驱逐候选 → load 失败回滚，SSD 副本保留；
- 门控：`_pending_load_hashes` 中 hash 在 GPU 存在时 lookup 返回 pending；
- `store_threshold=2`：仅被 lookup 过的 hash 被写穿；
- 同步模式回归：阶段 1 测试全部保持通过。

### 4.2 集成验证

- **CPU 异步场景**（3 请求 trace，同阶段 1）：
  - req2 命中 CPU → 出现 `kv_cache_load` span；请求在 load 完成前不开始 prefill；
  - `ttft_async - ttft_sync ≈ load_time`，且导出不再二次累加；
- **SSD 场景**：CPU 容量设为 1 block（req0 写穿后 CPU 副本被后续驱逐），
  req2 命中 SSD → Perfetto 出现两段 `kv_cache_load`（ssd->cpu、cpu->gpu）+ 提升副本；
- **死锁防护**：GPU 全被 pending load 占用时，admission 拒绝而非挂死，仿真正常结束；
- 回归：阶段 0/1 全部测试 + trace 三件套；
- Perfetto 导出：store/load span 的 tier/direction 属性正确。

### 4.3 通过标准

1. 全部单元/回归测试通过；
2. 两个 e2e 场景（CPU 异步、SSD 两段式）跑通且指标/trace 符合预期；
3. 死锁防护场景正常结束；
4. `enable_async_load=False` 时行为与阶段 1 一致。

## 5. 验证结果（2026-08-02）

### 5.1 结构审视发现

- **全量命中丢弃规则修正**：多级前缀的“最后一个 block 重新计算”应丢弃**请求 hash
  序列的最后一个命中块**（可能落在 GPU/CPU/SSD 任意层，按 tail hash 精确查找），
  不能按层优先级丢；否则外部 token 与 block/hash 错位、异步重 admission 卡死；
- **等待队列防插队**：pending load 请求必须保持在队首（vLLM prepend 语义），
  否则队首的不可调度请求会反复 break，导致 load 完成的请求永远轮不到；
- **过早 hash 修正**：分配时为未来 token 挂的 hash 会使重 admission 时
  “命中 > prefill 长度”，在 admission 中按尾部顺序截断多余前缀；
- **重复计数修正**：async 模式下 load 计数/span 由事件钩子记录，
  请求级钩子跳过（`multi_level_cache_load_accounted_in_timeline`）；
- **SSD 两段式首段判定**：`cpu_to_gpu` 段在 SSD 场景是第二段，
  事件显式携带 `first_segment` 标志避免重复计数。

### 5.2 测试结果

```text
单元（tier 状态机/SSD/两段式/门控/store_threshold/查找）：19 passed
回归（阶段 0+1 全部 + trace 三件套 + PDD guard）：82 passed
合计：101 passed
```

### 5.3 端到端场景

**CPU 异步（4 请求，GPU 6 block，中间请求触发 GPU 驱逐）**：

```text
multi_level_kv_cache_statistics:
  store_count=3, load_count=1, load_bytes=16MiB, load_time_ms=2.147
req3 TTFT = 458.147 = 456.0（prefill）+ 2.147（真实等待，时间线后移）
```

**SSD 两段式（cpu_capacity=1 block，ssd_capacity=4GB）**：

```text
store：每请求 CPU 1 block + SSD 3 block 的 fan-out span；
load：req3 命中 SSD -> kv_cache_load(ssd_to_cpu, 2 blocks, 19.27ms)
      + kv_cache_load(cpu_to_gpu, 2 blocks, 2.147ms)；
TTFT = 456 + 19.27 + 2.147 = 477.42ms；
ssd_store_count=3, ssd_load_count=1
```

**同步模式（enable_async_load=False）**：TTFT = 456 + 2.147（导出层累加），
与阶段 1 行为一致。

**Perfetto 导出**：`python -m frontier.trace export <run_dir> --format perfetto`
可见 `kv_cache_store`（cpu/ssd）与 `kv_cache_load`（segment=ssd_to_cpu /
cpu_to_gpu，tier 属性齐全）span。

### 5.4 死锁防护

- 等待加载的请求不消耗 token budget、不参与运行队列；
- 其 GPU block 保持占用形成背压（4 请求场景中 t=1 的中间请求等待内存释放后正常完成）；
- `_can_allocate_request` 失败即停止本轮 admission，不产生空转循环。

### 5.5 结论

阶段 2 验收通过：异步事件驱动 store/load、WAITING_FOR_KV_LOAD、
SSD 两段式 load 与 CPU 提升副本全部生效；Perfetto 可直观看到完整流转。
核心功能（CPU + SSD 多级缓存 + prefix caching 低层命中读回）已全部实现。

下一阶段：阶段 3（可选增强：带宽争用、load/prefill overlap、PDD、ARC、压缩精细化）。

### 5.6 真实仿真回归（非 dummy，2026-08-02）

配置：`llama2_7b_dense_example`（真实 Llama-2-7b profiling，h800）+ a100_pairwise_nvlink
网络 profiling + sklearn 预测器（非 dummy）+ 9 请求三组共享前缀 workload +
GPU 48 block / CPU 0.5GB / SSD 32GB。

结果：

```text
prefix：9 请求，6 命中，hit_ratio=0.646，命中 2976 tokens
multi_level：store_count=8（CPU+SSD fan-out），ssd_store_count=3，
            load_count=3，ssd_load_count=3，load_time=989.6ms
重复请求 TTFT = prefill 11.07 + 两段 load 329.85（ssd_to_cpu 297.3 + cpu_to_gpu 32.6）ms
```

Perfetto 可见：三波首次请求的 `kv_cache_store`（cpu 32 blocks + ssd 32 blocks 并行 fan-out），
三次重复请求的 `kv_cache_load` 两段式（ssd_to_cpu → cpu_to_gpu），以及重算尾块的
1-block CPU store（SSD 去重后不再重复写）。全部 101 个单元/回归测试保持通过。
