# Layerwise KV Load 架构设计（load 与 prefill 按层流水线重叠）

> 状态：Implemented v1.0（M0-M6 全部落地，2026-08-03）
> 目标版本：`pre-release-v0.2` 之后的多级 KV Cache 增强
> 关联文档：[multi-level-kv-cache-design.md](./multi-level-kv-cache-design.md)（阶段 3 的 `load 与 prefill overlap` 后置项）

实现说明：里程碑 M0-M6 已全部完成并通过单元测试与端到端验证。一键示例见
`examples/architecture/co-location/offline/dense_layerwise_prefix_caching.sh`（使用
`examples/fixtures/prefix_cache_eviction_trace.csv` 强制触发 CPU tier 命中）；
结构化 trace 验证方式见第 8.5 节与 `docs/cli/README.md`。

## 1. 背景与目标

当前多级 KV Cache 的 async load 路径在语义上仍是"全量加载"：

- 一个 block 的 KV 数据按 `num_layers` 层全部打包，`bytes_per_block = 单层单块字节 × num_layers`；
- 请求命中 CPU/SSD 后，先分配 GPU block、登记 pending load，然后**停留在 waiting queue**；
- 全部 block、全部层的 `SSD→CPU` + `CPU→GPU` 传输完成后，才发出 `ReplicaScheduleEvent` 重新调度，请求才开始 prefill。

结果：TTFT 近似等于 `全量 load 时间 + 全量 prefill 计算时间`，load 与计算完全串行。

本设计实现 **layerwise KV load**：把 load 从"block 粒度（全层）"细化为"层粒度"，让第 `i` 层 KV 的加载与前面层的 prefill 计算在 DES 时间线上重叠，最终 TTFT 逼近 `max(总 load 时间, 总计算时间) + 流水线填充`。

参考实现：LMCache 的 `use_layerwise` 路径（`retrieve_layer` + `VLLMBufferLayerwiseGPUConnector` 双缓冲 + vLLM `wait_for_layer_load()` 逐层挂钩）。

### 1.1 范围

- 支持：`co-location` + `vllm_v1` replica scheduler + `enable_prefix_caching=True` + `analytical` 多级缓存后端（与现有多级 KV 的 release 约束一致）。
- 支持：CPU tier 与 SSD tier（SSD 仍走 `SSD→CPU→GPU` 两段式，但两段都按层切分）。
- 暂不支持：`pd-disaggregation`、`pd-af-disaggregation`（沿用现有 guard）、`sglang`、非 analytical 后端。
- 默认关闭：`enable_layerwise_load=False` 时，现有行为完全不变（向后兼容）。

## 2. 术语

| 术语 | 含义 |
| --- | --- |
| layer / 全局层 | 模型 transformer 层，索引 `0..num_layers-1`；与 KV cache 的层维度一致 |
| block | 一个 prefix-cache 块（`block_size` 个 token），其 KV 数据跨全部层 |
| tier | GPU / CPU / SSD 三级缓存 |
| segment | 一段物理传输：`ssd_to_cpu` 或 `cpu_to_gpu` |
| 层加载单元 | `(segment, layer_id)`，即某一层 KV 的一段传输 |
| pipeline depth `d` | 提前预取的层数（LMCache 双缓冲等价于 `d=2`） |
| `loaded_upto` | 某请求已加载完成的最高层号（-1 表示未开始） |

## 3. 现状分析

### 3.1 数据模型与时间模型

- `MemoryPlanner.get_kv_cache_bytes_per_block()` 返回全层字节数：`单层单块字节 × replica.num_layers`（`frontier/scheduler/utils/memory_planner.py`）。
- `AnalyticalTierTransferPredictor`：`transfer_time = latency + size / effective_bandwidth`，`effective_bandwidth = 理论带宽 × bandwidth_efficiency / 同链路并发数`（`frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py`）。
- `TransferBandwidthLedger` 跟踪三条链路：`cpu`（PCIe）、`ssd_read`、`ssd_write`；同链路并发均分带宽（`frontier/kv_cache_transfer/bandwidth_ledger.py`）。
- `TieredCacheManager` 的 `TierBlockRecord` 是 **block × tier** 粒度，状态为 `ABSENT / READY / WRITING / LOADING`；LOADING 期间 block 被 pin，不可驱逐（`frontier/kv_cache/tiered_cache_manager.py`）。
- `KVCacheManager._pending_load_hashes` 是 GPU 侧"加载完成"门闩；`on_load_complete()` 在全部层加载完成后移除门闩（`frontier/kv_cache/base_kv_cache_manager.py`）。

### 3.2 async load 事件流

```
ReplicaScheduleEvent
  ├─ admission 命中 CPU/SSD → 分配 GPU block，登记 _pending_multi_level_load_plans
  │   （请求留在 waiting queue，_pending_multi_level_load_requests）
  ├─ take_pending_multi_level_load_events()
  │    └─ KVCacheLoadStartEvent(ssd_to_cpu) / KVCacheLoadStartEvent(cpu_to_gpu)
  │         └─ KVCacheLoadEndEvent(segment 完成)
  │              ├─ ssd_to_cpu end → 续发 cpu_to_gpu 段
  │              └─ cpu_to_gpu end → on_load_complete()；移出 pending；
  │                   发 ReplicaScheduleEvent 重新调度
  └─ 重新调度后请求才进入 prefill batch
```

关键代码：

- 计划登记与等待：`vllm_v1_engine_replica_scheduler.py` 的 admission 循环（`_pending_multi_level_load_plans`、`_pending_multi_level_load_requests`）。
- 队头阻塞：admission 循环遇 pending 请求直接 `break`（vLLM prepend 语义，后续请求不得越过）。
- 事件发起点：`replica_schedule_event.py` 的 `take_pending_multi_level_load_events()`。
- 段完成处理：`vllm_v1_engine_replica_scheduler.on_multi_level_cache_load_segment_end()`。
- 事件类：`frontier/events/kv_cache_load_start_event.py`、`frontier/events/kv_cache_load_end_event.py`。

### 3.3 prefill 计算事件流

**Dense 路径**（`frontier/events/replica_stage_schedule_event.py`）：

- `ReplicaStageScheduleEvent` 调用 `predict_stage_execution_time(num_layers=N)` 得到整段时间；
- 一次性发出 `BatchStageEndEvent(time + total)`；`BatchStageEndEvent` → `ClusterBatchEndEvent` → 设置 `request.prefill_completed_at`。
- 时间线上没有逐层事件；只有 trace 的 `_emit_monolithic_layer_completion_markers` 用 `total / N` 推断逐层完成点（`frontier/simulator.py`）。

**MoE 路径**：

- 已经是逐层事件：`ReplicaStageScheduleEvent` 按 `layer_id=0` 发 `PrefillSyncEvent(pre_moe)`，经 DP waiting room 同步后由 `PrefillSyncCollectiveEvent` 逐层推进（`frontier/events/prefill_sync_event.py`、`frontier/scheduler/cluster_scheduler/base_cluster_scheduler.py`）。
- 逐层时间来自 `predict_stage_execution_time(num_layers=1, layer_id=i)` 与 `ExecutionTime.get_single_layer_*()` 系列方法（`frontier/entities/execution_time.py`，单层分量已按层归一）。

### 3.4 指标与 trace 现状

- 请求级：`multi_level_cache_load_time`（累加各段时长）、`multi_level_cache_load_start_time`、`multi_level_cache_load_accounted_in_timeline`（`frontier/entities/request.py`）。
- TTFT 分解：`TTFT_PREFILL_ONLY`、`TTFT_KV_TRANSFER`、`TTFT_MULTI_LEVEL_LOAD`、`TTFT_DECODE_FIRST_TOKEN`（`frontier/metrics/metrics_store.py` 的 `_get_ttft_export_value` 与 `_record_request_metrics`）。
- 结构化 trace：`SpanRecord` 已支持 `layer_id` 字段（`frontier/trace/schema.py`）；`on_multi_level_cache_load_start` 会记录 `kv_cache_load` TRANSFER span，但**当前不带 `layer_id`**。
- Perfetto 导出：`to_perfetto()` 已实现"span 带 `layer_id` 时放到 `tid=layer_id` 的层 lane"，即**导出器无需改动**，只需让 load span 带上 `layer_id`（`frontier/trace/export/perfetto.py`）。
- `python -m frontier.trace export --format perfetto` 输出 `perfetto_trace.json`，可拖入 `ui.perfetto.dev` 或 `chrome://tracing` 查看（`frontier/trace/export/__init__.py`）。
- `python -m frontier.trace check` 已有 R1-R9 不变量（span/event 唯一性、父子包含、因果闭包等，`frontier/trace/check.py`）。

## 4. 参考实现：LMCache layerwise 的关键机制

LMCache 的 layerwise 由三部分组成（对应代码见 `E:\code\llm_simulator\LMCache`）：

1. **存储层按层组织 key**：`CacheEngineKey.split_layers(num_layers)` 把一个 chunk 拆成 N 个 per-layer key；`storage_manager.layerwise_batched_get()` 按层取 MemoryObj。
2. **GPU connector 双缓冲流水线**：`VLLMBufferLayerwiseGPUConnector.batched_to_gpu()` 是生成器，共 yield `num_layers + 2` 次。每个迭代：
   - 把 `layer_id - 2` 从 GPU buffer 拷入 paged KV cache（H2D）；
   - 把 `layer_id - 1` 的 buffer 交给计算（含 RoPE / gap 修正）；
   - 接收调用方 `send()` 的 `layer_id` 层 MemoryObj，在独立 load stream 上异步拷入另一个 buffer。
3. **vLLM 逐层挂钩**：attention forward 被 `@maybe_transfer_kv_layer` 装饰，入口 `wait_for_layer_load(layer_name)` 阻塞等当前层，出口 `save_kv_layer()`；`start_load_kv()` 先预取两层。

由此提炼的等价语义：

- 依赖约束：**第 `i` 层计算开始前，第 `i` 层 KV 必须已在 GPU 就绪**；
- 流水线：load 超前计算约 `d` 层（双缓冲即 `d=2`），未超前的部分计算需要等待；
- 单请求 TTFT ≈ `max(总 load, 总计算) + 流水线填充（约首层/首窗口 load 时间）`；
- 同一物理链路的逐层传输串行，不同链路（如 SSD 读与 PCIe 拷贝）可并行。

## 5. 关键语义（正确性约束）

设请求的全局层为 `0..N-1`：

- `L_i`：第 `i` 层 KV 在目标 tier 就绪的时刻（`cpu_to_gpu` 段结束）。
- `C_i`：第 `i` 层 prefill 计算时长（dense 下来自单层 ExecutionTime；MoE 下沿用现有逐层事件）。
- `T_i`：第 `i` 层计算开始时刻。

不变量：

```
(1) T_i >= L_i                     // 层依赖：计算必须等该层 KV 就绪
(2) T_{i+1} >= T_i + C_i           // 计算链：同批内逐层串行
(3) 同链路 load 事件按层串行        // 例如 cpu_to_gpu: L_i 结束才能开始 L_{i+1}
(4) compute_i 与 load_{i+d} 可重叠  // d 层内的 load 在计算期间进行
```

关键路径公式（单请求、无争用时的解析解，用于测试对照）：

```
TTFT_layerwise = max_i ( L_i + Σ_{j>=i} C_j )
```

当每层传输时间 `t_l`、每层计算时间 `t_c` 均匀时：

```
TTFT_layerwise ≈ L_0 + max(t_l, t_c) × N   （忽略尾部）
TTFT_current    = (t_l × N) + (t_c × N)
收益            = min(t_l, t_c) × N
```

## 6. 总体架构

### 6.1 配置模型

在 `AnalyticalMultiLevelCacheConfig`（`frontier/config/multi_level_cache_config.py`）新增：

```python
enable_layerwise_load: bool = field(
    default=False,
    metadata={
        "help": (
            "Load lower-tier KV cache layer-by-layer and overlap it with "
            "prefill compute (requires enable_async_load=True)."
        )
    },
)

load_pipeline_depth: int = field(
    default=2,
    metadata={
        "help": (
            "Number of layers to prefetch ahead of prefill compute "
            "(LMCache double-buffer equivalent is 2)."
        )
    },
)

load_compute_interference_factor: float = field(
    default=0.0,
    metadata={
        "help": (
            "Simple hardware-interference model: while any layerwise KV "
            "load is still in flight, per-layer prefill compute time is "
            "scaled by (1 + factor). 0.0 disables the model."
        )
    },
)
```

`__post_init__` 校验：

- `enable_layerwise_load=True` 时要求 `enable_async_load=True`；
- `1 <= load_pipeline_depth <= num_layers`（运行期可放宽为仅正整数，按 min(depth, num_layers) 生效）；
- `0 <= load_compute_interference_factor <= 1.0`（简单干扰模型，默认 0.0 关闭）；
- 沿用现有 guard：仅 `co-location` + `vllm_v1` + prefix caching 生效（与多级 KV cache 相同约束）。

扁平 CLI：

```
--analytical_multi_level_cache_config_enable_layerwise_load
--analytical_multi_level_cache_config_load_pipeline_depth 2
--analytical_multi_level_cache_config_load_compute_interference_factor 0.0
```

### 6.2 时间模型

新增 per-layer 传输时间接口（`AnalyticalTierTransferPredictor`）：

```python
def get_layer_load_time_ms(
    self,
    num_blocks: int,
    bytes_per_block: int,   # 全层字节（兼容现状入参）
    num_layers: int,
    concurrency: int = 1,
) -> float:
    per_layer_bytes = self._effective_size_bytes(
        num_blocks, max(bytes_per_block // num_layers, 1)
    )
    return self.get_transfer_time_ms(
        per_layer_bytes,
        self._config.gpu_to_cpu_bandwidth_gbps,
        self._config.gpu_to_cpu_latency_ms,
        concurrency,
    )
```

同理提供 `get_ssd_to_cpu_layer_load_time_ms()`。`bytes_per_block // num_layers` 的前提是各层 KV 大小均匀（MLA / latent attention 等非均匀层视为开放问题，见第 12 节）。

计算侧简单干扰模型：`load_compute_interference_factor > 0` 时，若某层计算期间仍有 layerwise load 在途（`loaded_upto < num_layers - 1`），该层计算时长按 `C_i × (1 + factor)` 放大；其余情况不变。该模型只作用于 layerwise 路径，默认 0.0 关闭（完全重叠）。

### 6.3 分层状态模型

**TieredCacheManager（block × tier 记录加层进度）**

`TierBlockRecord` 增加两个字段：

```python
@dataclass
class TierBlockRecord:
    block_hash: Hashable
    tier: KVCacheTier
    state: TierBlockState = TierBlockState.READY
    ref_cnt: int = 0
    last_access: float = 0.0
    size_bytes: int = 0
    num_layers: int = 1          # 新增：进度记账总层数（兼容旧路径为 1）
    layer_progress: int = 0      # 新增：该 tier 副本已就绪的层数
```

语义变化（仅 layerwise 路径启用）：

- `begin_cpu_load(hashes, num_layers)`：标记 `LOADING`，`layer_progress=0`，pin 住直到全部层完成。
- `on_cpu_load_complete(hashes, layer_id, num_layers)`：`layer_progress = layer_id + 1`；`layer_progress == num_layers` 时才回到 `READY` 并进入 LRU。
- `on_ssd_to_cpu_complete` 按层调用：SSD 副本仍为完整数据（回到 READY）；CPU 副本**按层创建**：`layer_progress = layer_id + 1`，不足 `num_layers` 时保持 `LOADING`（部分副本被 pin，不可驱逐）。
- 查找语义不变：`LOADING` 返回 `HIT_PENDING`；跨请求复用"部分加载层"是 v1 之外的优化（见第 12 节）。
- 驱逐：只驱逐 `READY` 且 `layer_progress == num_layers` 的 block。

**KVCacheManager（GPU 门闩语义不变）**

- `_pending_load_hashes` 仍按 block 门闩，`on_load_complete()` 只在**最后一层**加载完成时调用一次（成功/失败语义不变）。
- 层就绪状态不落在 KVCacheManager，而是落在请求级加载计划（见 6.5），避免污染 GPU block 状态。

**请求级加载计划（新增）**

```python
@dataclass
class LayerwiseLoadPlan:
    cpu_hashes: List[object]
    ssd_hashes: List[object]
    domain_id: int
    num_layers: int
    loaded_upto: int = -1          # 已加载完成的最高层
    next_load_layer: int = 0       # 下一个待发起 load 的层
    pipeline_depth: int = 2
```

存放在 replica scheduler（替换/扩展 `_pending_multi_level_load_plans`）。

**batch 等待状态（新增）**

```python
# Batch 上新增字段
batch.waiting_for_load_layer: Optional[int] = None
# 语义：当前 batch 的计算链暂停在第 i 层，等该层全部请求的 KV 就绪
```

### 6.4 事件设计

**扩展现有 load 事件（不做新事件类）**

`KVCacheLoadStartEvent` / `KVCacheLoadEndEvent` 增加可选字段：

```python
layer_id: Optional[int] = None   # None = 现状全量语义
num_layers: int = 1              # 层进度记账用
```

- `to_dict()` 与 `metrics_store.on_multi_level_cache_load_start()` 同步透出。
- 旧路径（`enable_layerwise_load=False`）全部传 `layer_id=None`，行为不变。

**新增 `PrefillLayerEndEvent`（dense 逐层计算链）**

```python
class PrefillLayerEndEvent(BaseEvent):
    def __init__(
        self,
        time: float,
        replica_id: int,
        stage_id: int,
        batch: Batch,
        dp_id: int,
        layer_id: int,
        num_layers: int,
        layer_execution_time: float,   # 秒
        cluster_type: ClusterType,
        is_last_stage: bool = True,
    ): ...
```

`handle_event` 逻辑：

1. 更新 `request.completed_layer_count`，记录逐层 compute span（trace）；
2. 若 `layer_id == num_layers - 1`：发出 `BatchStageEndEvent(time, ...)`（收尾逻辑与 dense 一次性路径完全一致，含 stage 结束、PP 通信、ClusterBatchEnd）；
3. 否则检查下一层就绪：
   - `all(req 的 loaded_upto >= layer_id + 1)`（无加载计划的请求视为就绪）→ 发 `PrefillLayerEndEvent(time + C_{layer_id+1}, layer_id+1)`；
   - 否则 `batch.waiting_for_load_layer = layer_id + 1`，本次不产生事件（由 load end 唤醒，见下）。

**load end 对层流水线的驱动**

`on_multi_level_cache_load_segment_end()` 在 layerwise 分支中：

1. 按 `(segment, layer_id)` 更新 tier 进度与 `plan.loaded_upto`；
2. 若 `plan.next_load_layer < num_layers` 且满足深度条件：发起 `KVCacheLoadStartEvent(plan.next_load_layer)`，`next_load_layer += 1`；
3. 若 `cpu_to_gpu` 段且 `loaded_upto == layer_id`：扫描所有运行中 batch，若 `batch.waiting_for_load_layer == layer_id` 且该层全部请求已就绪，则发出 `PrefillLayerEndEvent(time, layer_id)` 恢复计算链；
4. 最后一层完成时：调用 `on_load_complete(hashes)`（移除 GPU 门闩）、从 pending 集合移除请求、发 `ReplicaScheduleEvent` 让后续依赖该 block 的请求可命中 GPU。

**load 发起规则（pipeline depth）**

- 计划登记后立即发起 `layer 0..min(depth, N)-1` 的 `cpu_to_gpu`（若命中 CPU）或 `ssd_to_cpu`（若命中 SSD）start 事件。
- 每完成一层 `cpu_to_gpu` 的 load，发起 `loaded_upto + depth` 层的 load（若存在）。
- SSD 路径：`ssd_to_cpu(i)` 完成并建立 CPU 部分副本后，立即发起 `cpu_to_gpu(i)`；`ssd_to_cpu` 链继续推进 `i+depth` 层，从而 SSD 读链路与 PCIe 链路并行。

事件流总览：

```mermaid
sequenceDiagram
    participant RS as ReplicaScheduleEvent
    participant S as VLLMV1Scheduler
    participant LS as KVCacheLoadStartEvent(i)
    participant LE as KVCacheLoadEndEvent(i)
    participant PL as PrefillLayerEndEvent(i)
    participant BS as BatchStageEndEvent

    RS->>S: on_schedule(): 登记 LayerwiseLoadPlan，分配 GPU blocks
    S-->>LS: 发起 layer 0..depth-1 的 load start
    LS-->>LE: layer i load end
    LE->>S: 更新 loaded_upto；发起 load(i+depth)；唤醒等待 batch
    LE-->>PL: layer 0 就绪 → 计算链开始
    PL->>S: 记录层 i 完成；检查 layer i+1 就绪
    alt layer i+1 已就绪
        PL-->>PL: layer i+1（time + C_{i+1}）
    else 未就绪
        PL-->>S: batch.waiting_for_load_layer = i+1（挂起）
    end
    PL-->>BS: 最后一层完成 → 原收尾路径
```

### 6.5 调度状态机（admission）

**现状**：pending-load 请求在 waiting queue 头部直接 `break`，阻塞后续请求。

**layerwise 语义**（`vllm_v1_engine_replica_scheduler` admission 循环）：

1. 命中 CPU/SSD 且 layerwise 开启：分配 GPU block、登记 `LayerwiseLoadPlan`、立即发起首层 load 事件，并把请求**直接加入 running 集合**（不再停留 waiting queue）；
2. admission 循环对 layerwise 加载中的请求**不再 `break`**，后续请求可正常入 batch（与 vLLM V1 一致：带 load 的请求占用 batch 槽位，load 与 batch 内其他请求的计算重叠）；
3. batch 形成后，`ReplicaStageScheduleEvent` 只在所有加载请求 layer 0 就绪时开始逐层计算链；否则设置 `batch.waiting_for_load_layer = 0` 挂起（stage 级等待，不阻塞其他请求）。

> 决策（参照 vLLM V1）：vLLM 中带 KV load 的请求不会停留在调度队列等待——请求正常入 batch，load 在 forward 开始时异步进行，逐层 `wait_for_layer_load()` 在计算链内等待。Frontier 复刻该语义：**不设置队头等待，请求直接入 running，等待下沉到 stage 的逐层计算链**。因此不存在"后到请求越过队头"的公平性放宽问题；不启用 layerwise 时行为不变。

### 6.6 dense 路径逐层计算

`ReplicaStageScheduleEvent` 的 dense 分支新增 layerwise 分支：

- 用 `predict_stage_execution_time(batch, stage, cluster, num_layers=1, layer_id=i)` 逐层预测；
- 或者一次预测后按 `ExecutionTime` 单层分量切分：`C_i = get_single_layer_block_time() × 1e-3`，PP 通信 `pipeline_time` 只在最后一层（`BatchStageEndEvent` 前）计入，避免重复累加；
- 首层：`PrefillLayerEndEvent(time + C_0, layer_id=0)`；
- 逐层：由 `PrefillLayerEndEvent` 链驱动，直到 `BatchStageEndEvent`。

注意：现有 `_emit_monolithic_layer_completion_markers` 用 `total / N` 推断层完成点，layerwise 模式下应改为读取真实的逐层事件（避免双份 marker）。

### 6.7 MoE 路径

MoE prefill 已是逐层事件，集成点最小：

- 在 `ReplicaStageScheduleEvent` 的 MoE 分支发出 `PrefillSyncEvent(pre_moe, layer_id=0)` 前，先检查 layer 0 就绪；未就绪则 `batch.waiting_for_load_layer = 0` 挂起；
- 每个层同步点（`pre_moe`）前检查该层就绪；未就绪挂起；
- `KVCacheLoadEndEvent` 唤醒逻辑与 dense 共用（见 6.4），恢复时直接发对应层的 `PrefillSyncEvent`。

### 6.8 带宽争用与深度

- 逐层 `cpu_to_gpu` 仍走 `ledger.begin("cpu")`，同链路并发均分带宽（跨请求争用自然成立）。
- 单请求同一链路内逐层串行；`load_pipeline_depth` 主要决定 **SSD 读链路与 PCIe 链路的跨链路并行度**（`ssd_to_cpu(i+1)` 与 `cpu_to_gpu(i)` 并行）。
- 计算不占用传输链路；硬件干扰用简单系数近似：`load_compute_interference_factor`（默认 0.0 关闭），当某层计算期间仍有 layerwise load 在途时 `C_i ×= (1 + factor)`。不做共享资源队列模型。

### 6.9 PP 映射

- 现有多级 KV 要求 `num_layers % num_pipeline_stages == 0`（已有校验）。
- 全局层号 = `stage_id × layers_per_stage + 局部层号`；load 事件与 `PrefillLayerEndEvent` 统一使用**全局层号**，`loaded_upto` 按全局层推进。

## 7. 指标设计

### 7.1 请求级新增字段

```python
layerwise_load_total_time: float      # 各层 load 时长之和（= 现 multi_level_cache_load_time 语义）
layerwise_load_serial_time: float     # 首次 load 发起 → 首窗口就绪（流水线填充，串行部分）
layerwise_load_hidden_time: float     # 与计算重叠的 load 时间（= total - serial - 尾部未重叠部分，可近似）
layerwise_load_pipeline_depth: int
```

### 7.2 TTFT 分解

- `TTFT`：直接来自 DES 时间线（`prefill_completed_at - arrived_at`），layerwise 下不再叠加任何 load 时间（`multi_level_cache_load_accounted_in_timeline=True` 语义保持不变）。
- `TTFT_MULTI_LEVEL_LOAD`：layerwise 下输出 `layerwise_load_serial_time`（串行等待），新增 `TTFT_LAYERWISE_LOAD_TOTAL` 与 `TTFT_LAYERWISE_LOAD_OVERLAP` 两个分布，避免旧语义下 load 被重复计入。
- 保留 `TTFT_PREFILL_ONLY`、`TTFT_KV_TRANSFER` 等现有分解。

### 7.3 多级缓存计数器

- 沿用 `load_count / load_bytes / load_time_ms`，逐层事件各自累加；
- 新增 `layerwise_load_count`、`layerwise_layers_loaded`、`layerwise_max_overlap_ms` 等汇总项，输出到 `make_multi_level_cache_stats()`。

## 8. Trace 与 Perfetto 可视化

### 8.1 span 设计

`metrics_store.on_multi_level_cache_load_start()` 记录 `kv_cache_load` span 时：

- 增加 `layer_id`（layerwise 模式必填）；
- attrs 增加 `num_layers`、`layer_progress`、`pipeline_depth`、`segment`、`tier`、`blocks`、`bytes`；
- 名称建议 `kv_cache_load_layer`（保留 `kv_cache_load` 给非 layerwise），便于在 Perfetto 中过滤。

`PrefillLayerEndEvent` 每层记录一条 `OP` span（`name="prefill_layer"`，`layer_id=i`，`parent_span_id=STAGE span`），与现有 `_emit_op_level_traces` 的 per-layer 展开共用模式。

### 8.2 Perfetto lane 约定

`to_perfetto()` 现有逻辑已按 `layer_id` 分 lane：

- `pid = replica_id`（进程名 `<cluster>:replica<id>`）；
- `tid = layer_id`（layerwise span 自动落到对应层 lane）；
- `cat`：load span 为 `transfer`，计算 span 为 `op` / `compute`。

因此**导出器无需改动**；在 Perfetto 中同一 replica 的每个层 lane 上，可以看到该层 `kv_cache_load_layer` span 与 `prefill_layer` span 的时间关系（重叠/等待），直观验证流水线。

### 8.3 逐层展开配置

- layerwise 模式默认给受加载影响的请求启用逐层展开（受 `num_requests_to_trace_per_layer` 上限约束），或要求用户同时开 `--metrics_config_enable_per_layer_expansion`；
- 文档/示例脚本中给出推荐组合：

```bash
--metrics_config_enable_structured_trace
--metrics_config_enable_per_layer_expansion
--metrics_config_enable_structured_trace_check
```

### 8.4 `trace check` 新增不变量

在 `frontier/trace/check.py` 增加（仅当 trace 含 layerwise span 时生效）：

- R10：`load_i.end <= compute_i.start`（每请求、每层，容差 `_TIME_TOLERANCE_MS`）；
- R11：`compute_{i+1}.start >= compute_i.end`（同 batch 计算链串行）；
- R12：同 replica、同链路 load span 按层有序且不重叠（`load_{i+1}.start >= load_i.end`）；
- R13：load span 与 compute span 的 `layer_id` 均在 `[0, num_layers)` 内，且层号单调。

### 8.5 人工查看流程

```bash
# 1. 运行带 layerwise + 结构化 trace 的例脚本
bash examples/architecture/co-location/offline/moe_prefix_caching.sh -- \
  --multi_level_cache_config_type analytical \
  --analytical_multi_level_cache_config_cpu_capacity_gb 8 \
  --analytical_multi_level_cache_config_enable_layerwise_load \
  --analytical_multi_level_cache_config_load_pipeline_depth 2 \
  --metrics_config_enable_structured_trace \
  --metrics_config_enable_per_layer_expansion \
  --metrics_config_enable_structured_trace_check

# 2. 导出 Perfetto
python -m frontier.trace export outputs/examples/co-location/offline/moe_prefix_caching \
  --format perfetto

# 3. 浏览器打开 https://ui.perfetto.dev/ 拖入
#    outputs/.../export/perfetto_trace.json
#    观察每层 lane 上 kv_cache_load_layer 与 prefill_layer 的重叠
```

## 9. 兼容性与约束

- `enable_layerwise_load=False`（默认）：所有事件字段取默认值，行为与现状逐字节一致；现有单测与示例不受影响。
- 新增字段均为可选（`layer_id=None`、`num_layers=1`），JSON trace 向后兼容。
- 沿用 release guard：非 `co-location` / 非 `vllm_v1` / 未开 prefix caching 时 layerwise 配置被忽略或报错（与多级 KV 现有 guard 一致）。
- `blocks_per_transfer`：layerwise 模式**直接忽略**该字段（传输单元固定为"层"）；非 layerwise 行为不变。

## 10. 实施计划

| 里程碑 | 内容 | 验证 |
| --- | --- | --- |
| M0 配置与时间模型 | 新增配置字段与校验；`get_layer_load_time_ms`；`TierBlockRecord.layer_progress` 与 tier manager 层进度 API | 单元测试：配置校验、per-layer 时间公式、tier 进度状态机 |
| M1 dense 逐层计算链 | `PrefillLayerEndEvent`；dense 分支逐层事件；PP 通信只计入末尾 | 单元测试：事件链顺序、总时长与一次性路径一致（无 load 时） |
| M2 layerwise load 事件 | load 事件加 `layer_id`；`LayerwiseLoadPlan`；admission 状态机（参照 vLLM，请求直接入 running）；layer 0 就绪后启动计算链；load end 驱动与唤醒；带宽干扰系数生效 | 单元测试：事件因果、loaded_upto 推进、batch 挂起/恢复、干扰系数缩放 |
| M3 SSD 两段式 layerwise | `ssd_to_cpu` 按层；CPU 部分副本；跨链路并行 | 单元测试：SSD→CPU 与 CPU→GPU 链式推进、tier 状态 |
| M4 MoE 集成 | MoE 逐层同步点前加载闸门；与 DP waiting room 协作 | MoE 例脚本 + 单元测试 |
| M5 指标与 trace | 请求级新字段、TTFT 分解、计数器；load span 带 `layer_id`；`check` 新增 R10-R13 | `trace check`、Perfetto 人工验证、A/B 对比 |
| M6 文档与示例 | 新增 dense layerwise 示例或扩展现有脚本；更新 CLI 文档与本文档 | 示例一键跑通 |

## 11. 测试与验证

### 11.1 单元测试

- **配置**：`enable_layerwise_load` 与 `enable_async_load=False` 冲突；depth 越界。
- **时间模型**：`get_layer_load_time_ms(blocks=4, bytes_per_block=1024, num_layers=8)` = 单层 128B 的传输时间；带宽争用并发时按 `1/concurrency` 缩放。
- **Tier 状态机**：`begin_cpu_load` → 逐层 `on_cpu_load_complete` → 最后一层才 READY；SSD→CPU 部分副本保持 LOADING；LOADING block 不可驱逐。
- **计算链**：无 load 时 `PrefillLayerEndEvent` 链的总时长 == 现状一次性 `BatchStageEndEvent` 总时长（dense，PP=1 与 PP>1 各测一组）。
- **带宽干扰系数**：`load_compute_interference_factor=0.0` 时逐层链总时长与一次性路径一致；>0 且 load 在途时 `C_i ×= (1+factor)`，load 完成后不再放大。
- **事件因果**：构造 `(request, N 层, CPU 命中)`，断言每个 `PrefillLayerEndEvent(i).time >= KVCacheLoadEndEvent(i).time`。
- **挂起/恢复**：构造 load 慢于计算的场景，断言 batch 在 `waiting_for_load_layer` 挂起且由 load end 恢复，不产生自旋事件（同时间无重复调度）。
- **多请求 batch**：两个请求命中不同层进度，断言 batch 层 `i` 等待最慢请求。

### 11.2 集成 / 端到端

- 复用 `examples/architecture/co-location/offline/moe_prefix_caching.sh`（MoE + prefix caching + analytical），加 layerwise 参数；
- 补一个 dense 版本（`Llama2_Tiny` / `Llama2_7B` + 同 fixture），覆盖 dense 逐层链；
- 覆盖 CPU 命中、SSD 命中、混合（部分 block GPU + 部分 CPU）、带宽争用（多请求并发）四类场景。

### 11.3 解析解对照

单请求、无争用、`load_compute_interference_factor=0` 场景断言：

```
sim TTFT == max_i (L_i + Σ_{j>=i} C_j)   （误差 < 1e-9）
```

均匀模型下额外断言：`TTFT_layerwise == L_0 + max(t_l, t_c) × N`。

### 11.4 A/B 对比实验

同一 trace 与配置跑三档：

1. `enable_async_load=False`（sync 近似）；
2. `enable_async_load=True`（现状全量 async）；
3. `enable_layerwise_load=True`（本设计）。

断言：

- `TTFT(3) <= TTFT(2) <= TTFT(1)`（同随机种子、同 workload）；
- `t_c >> t_l` 时 `TTFT(3) ≈ TTFT(2) - 全量 load 时间`（load 完全隐藏）；
- `t_l >> t_c` 时 `TTFT(3) ≈ 全量 load 时间 + 首层计算`（计算完全隐藏）。

### 11.5 trace 验证

- `--metrics_config_enable_structured_trace_check`（或 `python -m frontier.trace check`）通过 R1-R13；
- `python -m frontier.trace export --format perfetto` 后用 `ui.perfetto.dev` 人工检查：
  - 每层 lane 上 load span 与 compute span 的重叠形态；
  - 流水线填充（首窗口 load）可见；
  - load span 按层有序。
- `python -m frontier.trace query` 可跑 SQL 抽查，例如：

```sql
SELECT layer_id, ts_ms, dur_ms
FROM spans
WHERE name = 'kv_cache_load_layer' AND request_ids LIKE '%<req_id>%'
ORDER BY ts_ms;
```

## 12. 风险与开放问题

1. **事件数量膨胀**（决策：同意限量方案）：`(request × layer × segment)` 量级的事件与 span；大模型（80 层）大 batch 下 trace 体积增长明显。事件必须全量保留（正确性需要）；**trace span 限量**：复用 `num_requests_to_trace_per_layer`（默认 5），其余请求只记汇总 span。
2. **队头语义**（决策：参照 vLLM V1）：带 load 的请求不阻塞 waiting queue，直接进入 running batch，load 与 batch 计算重叠；等待下沉到 stage 逐层计算链（layer 0 就绪才开始）。不做"严格保序/放宽"变体。
3. **逐层时间均匀性**（同意）：`bytes_per_block // num_layers` 假设各层 KV 等大；MLA/latent attention、MTP 等非均匀层需要 per-layer 字节接口（`MemoryPlanner` 扩展）。
4. **dense 逐层分解精度**：单层 `get_single_layer_block_time()` 与聚合路径的数值一致性需要回归；PP 通信只计入末尾，避免重复。
5. **跨请求共享 in-flight 加载进度**（修正描述）：B 同样需要完整 block（所有层），不存在"只要部分层"；真实场景是 A 逐层加载 block X 期间 B 携带相同前缀到达。v1 决策：与 vLLM 一致，**各自独立加载自己的副本**，GPU 共享命中只在 block 全量加载完成后出现（LOADING 即 HIT_PENDING）。后续优化：load-once-share-many（共享在途传输），需要 tier/GPU 状态机支持部分层可见。
6. **chunked prefill 交互**（同意）：prefill 分 chunk 时逐层链只覆盖每个请求的首次 prefill 段，load 计划按整条前缀一次性建立（已核实与 vLLM/LMCache 一致：`LoadSpec` 在首次 forward 创建，加载完成后 `load_specs` 弹出，后续 chunk 直接消费已就绪 KV）。
7. **带宽模型精度**（决策：简单版）：不做共享资源队列模型；新增 `load_compute_interference_factor`（默认 0.0），load 在途期间 `C_i ×= (1 + factor)`。
8. **`blocks_per_transfer`**（决策：忽略）：现状 predictor 未使用该字段；layerwise 模式直接忽略，传输单元固定为"层"。
9. **trace 双份 marker**（决策：关闭伪造 marker）：layerwise 模式禁用 `_emit_monolithic_layer_completion_markers` 的推断 marker，只保留真实逐层事件。

## 13. 涉及文件清单

### 新增

- `frontier/events/prefill_layer_end_event.py`：dense 逐层计算链事件。
- `frontier/scheduler/replica_scheduler/layerwise_load_plan.py`（或并入 vllm_v1 文件）：`LayerwiseLoadPlan` 数据类。
- `docs/roadmap/layerwise-kv-load-design.md`：本文档。
- 示例脚本：dense prefix-caching + layerwise（如 `examples/architecture/co-location/offline/dense_prefix_caching.sh`）。

### 修改

| 文件 | 改动 |
| --- | --- |
| `frontier/config/multi_level_cache_config.py` | `enable_layerwise_load`、`load_pipeline_depth` 与校验 |
| `frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py` | per-layer 传输时间方法 |
| `frontier/kv_cache/tiered_cache_manager.py` | `TierBlockRecord.layer_progress/num_layers`；按层 begin/complete 接口；驱逐与查找语义 |
| `frontier/events/kv_cache_load_start_event.py` / `kv_cache_load_end_event.py` | 可选 `layer_id`、`num_layers` 字段并透传 |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | admission 状态机、`LayerwiseLoadPlan`、load 链发起、batch 挂起/唤醒、`on_load_complete` 只在末层 |
| `frontier/events/replica_stage_schedule_event.py` | dense layerwise 分支发 `PrefillLayerEndEvent`；MoE 分支加载闸门 |
| `frontier/entities/request.py` | layerwise 指标字段与累加接口 |
| `frontier/metrics/metrics_store.py` | load span 带 `layer_id`；TTFT 分解新增项；逐层 compute span |
| `frontier/trace/check.py` | R10-R13 不变量 |
| `frontier/entities/batch.py` | `waiting_for_load_layer` 等运行态字段 |
| `frontier/simulator.py` | layerwise 下关闭推断型层 marker |
| `docs/cli/README.md` | 新配置项说明 |

## 14. 验证结果（2026-08-03）

### 14.1 单元与集成

- `tests/unit/test_layerwise_load_m0.py` .. `m5.py`：配置校验、per-layer 时间公式、
  tier 层进度状态机、事件链、SSD 跨链路流水线、MoE 闸门、指标/trace 共 20+ 用例；
  叠加既有多级缓存测试共 81 个用例全部通过。
- 端到端：dense（CPU/SSD 命中、快/慢带宽）与 MoE（Phi-tiny-MoE）均跑通，
  `trace check` r1-r19 全部 PASS。

### 14.2 A/B 对照（同一 3 请求 trace，CPU 命中请求）

| 模型 | 层数 | 传统 async TTFT | layerwise TTFT | 节省 |
| --- | --- | --- | --- | --- |
| Llama-2-Tiny（每层 load≈12.85ms） | 2 | 925.65ms | 912.85ms | 12.8ms（= (N-1)×t_l） |
| Llama-2-7B（每层 load≈26.2ms） | 32 | 12238.91ms | 11426.26ms | 812.65ms（≈ 31×26.2ms） |

一般规律：`节省 ≈ (N-1) × min(t_l, t_c)`，其中 `t_l` / `t_c` 分别为每层 load 与
每层计算时长。load 完全被计算覆盖时（快带宽），TTFT 与冷请求一致（load 隐藏）。

### 14.3 Perfetto 验收

`python -m frontier.trace export <run_dir> --format perfetto` 后打开
`ui.perfetto.dev`：同一 replica 的 `tid=layer_id` lane 上可见
`kv_cache_load` 与 `prefill_layer` span；慢带宽场景可见 load span 变长并在层间
制造计算等待间隙（暂停/恢复路径）。
