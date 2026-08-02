# 多级 KV Cache（HBM + CPU + SSD）设计与实施规划

> 状态：实现完成（阶段 0/1/2/3A/3C 已交付并验证，2026-08-02）
> 设计稿 v2（按“写穿副本 + 读时提升”语义修订）
> 适用范围：co-location（MONOLITHIC）下 `vllm_v1` replica scheduler + `enable_prefix_caching=True`
> 参考实现：LMCache `lmcache/v1`（写穿副本、多后端查找、提升副作用）、vLLM `vllm/v1/kv_offload`（异步状态机与调度集成）

## 1. 背景与目标

当前 Frontier 的 prefix caching 只复用 **GPU（HBM）内**的 KV 块：`KVCacheManager` 维护一个 GPU block 池，
命中即 `touch()` 复用；驱逐（`BlockPool._maybe_evict_cached_block`）直接丢弃 block hash，数据不落到任何次级介质。

本设计的目标：

- 每当一段 KV cache 被“存储”（即完整块被标记为可缓存）时，**同时向启用的每一层（CPU、SSD）写一份副本**；
- 读取时按 **GPU → CPU → SSD** 的顺序查找；只有上层未命中、下层命中时，才从下层把 KV 读回 GPU 参与 prefill 计算；
- 各层副本**独立存在、独立驱逐**：某一层满了只驱逐该层的副本，不影响其他层，也不会把数据“搬”到下一层；
- load / store 都是有延迟的异步操作，用 Frontier 现有 DES 事件机制建模；
- 行为语义对齐 LMCache 的写穿模型与 vLLM 的异步状态机，而不是逐行移植代码。

非目标（第一版明确不做）：

- 不拷贝真实 tensor / 不序列化：每个 tier 只是“容量 + 延迟 + 状态”的记账对象；
- 不做 chunk 粒度（如 LMCache 256-token chunk）：沿用现有 block 粒度 hash；
- **本期只新增 CPU 与 SSD 两个低层**，不实现对象存储、网络、远程共享等更多层
  （不在本期范围；后续如需要再评估）；
- 不做压缩的精确建模（只留开关与比例参数）；
- 不改变 `sglang`、`sarathi` 等其他 replica scheduler 的行为。

成功标准：

- 同一 trace 下，开关多级缓存后 TTFT、吞吐、各层 hit 率的变化符合预期；
- 写穿不变量成立：store 完成后 CPU/SSD 均有副本；任一层被驱逐后，其他层副本仍可命中；
- load/store 状态机在事件交错下自洽（无非法状态转移、无死锁）；
- 关闭该功能时与当前行为完全一致（回归为零）。

## 2. 参考实现语义

### 2.1 LMCache（本设计的核心语义来源）

- **写穿（fan-out store）**：`StorageManager.batched_put()` 把同一份 KV 同时提交给 GPU 分配器后端和所有
  已配置的存储后端（CPU、Disk、Remote），各后端各自拥有一份副本；
- **按序查找（read-through）**：`batched_contains()` / `get()` 按后端顺序（GPU → CPU → Disk → Remote）
  查找，命中第一个拥有该 chunk 的后端；命中低层时读回 GPU；
- **提升副作用**：从非 CPU 后端读回时，`get()` 会顺带向 `LocalCPUBackend` 提交一份副本，保证下次命中 CPU。

### 2.2 vLLM `kv_offload`（异步状态机与调度集成来源）

- `OffloadingManager.lookup()` 四态：`HIT`（可读）、`MISS`、`HIT_PENDING`（写入中）、`RETRY`（查找未定）；
- `prepare_load / complete_load`、`prepare_store / complete_store`：传输期间 pin 块防止驱逐；
- **写路径（渐进式）**：每个调度 step 结束时，`_build_store_jobs()` 把“本 step 新计算完成、尚未存储的
  chunk”提交给 `prepare_store()`，GPU → CPU 主层；CPU 主层 store 完成后由 tiering manager **级联**写入
  次级层（fs/obj/p2p）。CPU 主层容量不足时才按 LRU/ARC 驱逐，不是“GPU 驱逐时才写”；
- **读路径**：lookup 先查 CPU 主层，主层 miss 再查次级层；次级层命中时立即发起 promotion
  （次级层 → CPU → GPU），并把本次 lookup 返回 `RETRY`，请求下个 step 再查；
- 层级数据路径：CPU 是主层，次级层（SSD/对象存储/网络）只能访问 CPU 主层的内存视图，不能直接碰 GPU；
- 调度器集成：请求命中低层且异步加载时进入 `WAITING_FOR_REMOTE_KVS`，已分配 GPU block 但不执行 forward，
  传输完成后重新调度；`allocate_slots` 支持 `num_external_computed_tokens`、`delay_cache_blocks`、
  `reserved_blocks`（防死锁）。

注意：vLLM 的层级是“CPU 主层 + 次级层级联”（次级层数据必须经 CPU 中转），且写穿到次级层是
主层完成后的级联动作；本设计显式建模“每层独立副本 + 按序读取”，与 LMCache 的 fan-out 语义一致，
在 load 路径与调度状态机上参考 vLLM。

### 2.3 实现方式选型：vLLM native offload vs 外部 connector

vLLM 里实际上有**两条实现路径**，而且它们共用同一个调度器接入面（`KVConnectorBase_V1`）：

1. **Native offload（进程内）**：`vllm/v1/kv_offload/`。CPU 主层 + 次级层工厂
   （`tiering/factory.py` 注册了 `fs`（文件系统/SSD）、`obj`（对象存储）、`p2p`（网络）、`example`），
   数据以 block 为单位在 GPU ↔ CPU 内存视图间直接拷贝，不序列化。它通过
   `OffloadingConnector`（`vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py`）
   包装成 connector 暴露给调度器。注意：这个 checkout 里 vLLM **已经内置了 SSD/对象存储层**，
   不是只有 CPU offload。
2. **外部 connector（进程外）**：LMCache 等实现同一 `KVConnectorBase_V1` 接口，但背后是独立引擎：
   vLLM 每层 forward 后调用 `save_kv_layer()` 把该层 KV 交给 LMCache，LMCache 自己的
   `StorageManager` 负责 fan-out 写 CPU/Disk/Remote、序列化、压缩、驱逐与查找；加载时
   `start_load_kv() / wait_for_layer_load()` 按层异步读回 GPU。

对 Frontier 的选型结论（混合）：

| 维度 | vLLM native | LMCache connector | Frontier 选择 |
| --- | --- | --- | --- |
| 粒度 | block 粒度 | chunk 粒度（如 256 token） | **block 粒度**（避免重写 prefix hash 逻辑） |
| 写语义 | 计算完成后渐进写 CPU 主层，再级联次级层；主层满才驱逐 | 写穿副本（fan-out 到所有后端） | **写穿副本**（用户确认的语义） |
| 存储层实现 | 进程内，与 vLLM 强耦合 | 进程外，可插拔、支持远程共享 | **固定 CPU + SSD 两层**（内部按 per-tier 记录组织，不需要通用 tier 工厂） |
| 调度集成 | 同一 connector 接口 + `WAITING_FOR_REMOTE_KVS` | 同一 connector 接口 + 按层异步 | **复用 vLLM 的异步状态机** |

即：语义按 LMCache 的写穿模型，粒度与调度状态机按 vLLM native 的 block 模型，
架构上固定为 GPU + CPU + SSD 三层（`TieredCacheManager` + 多态 predictor）。per-tier 记录结构
本身是状态机的需要，不是额外抽象；本期不为“更多层”做通用注册表/工厂，后续如需扩展再引入。

### 2.4 Frontier 可复用的现有资产

- `frontier/kv_cache/`：GPU block 池、ref 计数、free list、hash 查找——**保持不动**，只在其上增加 tier 层；
- PDD KV transfer：`KVCacheTransferStartEvent / EndEvent` + analytical predictor +
  `on_kv_cache_arrival` + `_pending_kv_transfer_requests`，是本功能事件模板；
- `ReplicaScheduleEvent`：load/store 完成后的重新调度入口；
- 配置体系：`BasePolyConfig` 多态配置 + flat CLI 前缀，与 `kv_cache_transfer_config_type` 同模式。

## 3. 总体架构

```mermaid
flowchart LR
    subgraph Replica["vllm_v1 ReplicaScheduler"]
        A[admission 循环] --> B[KVCacheManager]
        B --> C[GPU BlockPool]
        B --> D[TieredCacheManager]
        D --> E[CPU Tier 副本池]
        D --> F[SSD Tier 副本池]
        D --> G[TierTransferPredictor]
    end
    B <--> H[Load/Store 事件]
    H --> I[DES 事件循环]
    I --> J[ReplicaScheduleEvent]
    J --> A
```

关键分层原则：

1. `KVCacheManager` 继续作为 replica 的唯一入口（调度器不直接触碰 tier 细节）；
2. 新增 `TieredCacheManager` 管理 CPU/SSD 的**副本**（容量、状态、驱逐），并拥有
   `TierTransferPredictor`（可选，按 `config_type` 多态注入）；
3. 事件层复用现有 `BaseEvent` / `ReplicaScheduleEvent` 机制，新增 4 个事件类型；
4. 指标与 trace 挂在 `MetricsStore` 上，与现有 `kv_cache_transfer` 指标并列。

## 4. 数据模型

```python
class KVCacheTier(str, Enum):
    GPU = "gpu"
    CPU = "cpu"
    SSD = "ssd"


class TierBlockState(str, Enum):
    ABSENT = "absent"      # 该层无此副本
    READY = "ready"        # 副本可读
    WRITING = "writing"    # store 进行中（对应 vLLM HIT_PENDING）
    LOADING = "loading"    # 正在从该层读回 GPU


@dataclass
class TierBlockRecord:
    block_hash: Hashable
    tier: KVCacheTier
    state: TierBlockState
    ref_cnt: int = 0          # load/store 期间 pin，禁止驱逐
    last_access: float = 0.0  # 驱逐策略（LRU）用
    size_bytes: int = 0


@dataclass
class PrefixLookupResult:
    gpu_blocks: list[KVCacheBlock]   # GPU 本地命中（现有逻辑）
    gpu_tokens: int
    cpu_tokens: int                  # CPU READY，需要 CPU->GPU load
    ssd_tokens: int                  # SSD READY，需要 SSD->CPU->GPU 两段 load
    pending_tokens: int              # 某层 WRITING/LOADING，本次不可用
```

存储结构：

```python
# TieredCacheManager 内部
self._records: dict[Hashable, dict[KVCacheTier, TierBlockRecord]]
# 同一 hash 可同时在 GPU/CPU/SSD 各有一个 READY 副本
```

GPU 侧继续使用现有 `KVCacheBlock`（hash + ref_cnt + free list），不引入 `TierBlockRecord`。

关键不变量（测试必查）：

- 同一 hash 在同一层至多一个副本记录；不同层可以同时存在；
- `WRITING / LOADING` 的副本 `ref_cnt > 0`，驱逐策略必须跳过；
- store 去重：某层已有 READY 或 WRITING 副本时，不再向该层发起 store；
- 同一 hash 同一时刻至多一个 in-flight store 或 load（跨层也不允许同一传输对象并发）。

## 5. 存储、读取与流转行为（核心）

### 5.1 存储路径（写穿 fan-out）

触发点：**batch 结束时**（`ClusterBatchEndEvent` / `on_batch_end`），把该 batch 内**新成为完整块**
（本次首次获得 hash）的块收集起来，批量发起 store。

“store 触发点”指仿真器**发起写穿事件**的时刻（store 事件本身仍是异步的，之后按传输时间完成）。
三个候选及取舍：

- **分配时（过早）**：`allocate_slots` 给块分配 hash 时立即发 store。此时 KV 在真实系统里还没
  计算出来，store 可能先于计算完成，时序错误；不采用。
- **batch 结束时（本设计）**：KV 刚被“计算完成”就异步写穿，贴近 LMCache 每步 forward 后拷贝的行为；
  prefill 与 decode 阶段产生的完整块都覆盖；缺点是写放大高（用 `store_threshold` 缓解）。
- **请求结束/释放时（过晚）**：实现最简单、写放大最低，但长请求（尤其长 decode）的 KV 在
  请求结束前对后续请求不可见，低层命中率会显著下降；且在 PDD 下 prefill 块要到 transfer 完成后才释放，
  窗口更晚。不采用。

对每个新 hash（先过 `store_threshold` 过滤，再按层去重）：

- 向 CPU 层发 `KVCacheStoreStartEvent`：GPU READY → CPU WRITING →（store 完成）CPU READY；
- 向 SSD 层发 `KVCacheStoreStartEvent`：GPU READY → SSD WRITING →（store 完成）SSD READY；
- 两路 store **相互独立、可并发**，完成顺序互不影响；
- store 与 prefill/decode 计算并行，不阻塞请求；
- 若目标层已满：先按驱逐策略逐出该层可逐出副本；仍放不下则该层本次 store 失败（记录 metrics，不报错）。

```mermaid
sequenceDiagram
    participant B as BatchEnd
    participant M as KVCacheManager
    participant C as CPU Tier
    participant S as SSD Tier
    B->>M: 新完整块 hashes（batch end）
    M->>C: StoreStart(hash, gpu->cpu)
    M->>S: StoreStart(hash, gpu->ssd)
    C-->>M: StoreEnd: CPU READY
    S-->>M: StoreEnd: SSD READY
```

### 5.2 读取路径（读时提升）

admission 时按 **GPU → CPU → SSD** 顺序查找：

1. **GPU READY**：直接 `touch()` 复用，零传输（现有行为）；
2. **CPU READY**（GPU miss）：分配 GPU block → 发 `KVCacheLoadStartEvent`（CPU → GPU）→
   CPU LOADING → 完成时 CPU 副本保留（READY）+ GPU 块获得 hash（READY）。耗时 = PCIe 传输；
3. **SSD READY**（GPU、CPU 均 miss）：分配 GPU block → **两段式 load**：
   - 段 1：SSD → CPU（SSD LOADING；完成时 SSD 副本保留，且 CPU 层**顺带获得一份新副本**，WRITING → READY）；
   - 段 2：CPU → GPU（CPU LOADING → READY，GPU READY）。
   - 总耗时 = SSD 读 + PCIe 写；提升副作用与 LMCache `get()` 一致——下次同一 hash 只需 CPU load；
4. **WRITING / LOADING**（HIT_PENDING）：本次不可用，该 hash 记为 `pending_tokens`，请求 RETRY
   （跳过本次，等待后续调度事件再试）；
5. **全 miss**：按现有逻辑计算新前缀。

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant M as KVCacheManager
    participant C as CPU Tier
    participant D as SSD Tier
    S->>M: lookup_prefix_blocks(req)
    alt GPU hit
        M-->>S: gpu_blocks（零传输）
    else CPU hit
        M-->>S: cpu_tokens
        S->>M: allocate_slots(delay_cache_blocks=True)
        M->>C: LoadStart(cpu->gpu)
        C-->>M: LoadEnd: GPU READY
        M-->>S: ReplicaScheduleEvent -> prefill
    else SSD hit
        M-->>S: ssd_tokens
        S->>M: allocate_slots(delay_cache_blocks=True)
        M->>D: LoadStart(ssd->cpu)
        D-->>M: 段1完成: SSD READY + CPU WRITING->READY
        M->>C: LoadStart(cpu->gpu)
        C-->>M: LoadEnd: GPU READY
        M-->>S: ReplicaScheduleEvent -> prefill
    end
```

### 5.3 驱逐路径（各层独立）

- **GPU 驱逐**：现有 free list 语义不变；`_maybe_evict_cached_block` 只移除 GPU 上的 hash 映射，
  **不触发 store**（写穿 store 已在块产生时完成）。若 CPU/SSD 仍有副本，后续请求仍可命中低层；
- **CPU / SSD 驱逐**：各自容量满时，按策略（第一版 LRU）逐出本层 `READY` 且 `ref_cnt == 0` 的副本；
  驱逐只删除本层记录，**不跨层搬移**；
- 同一 hash 在某一层被驱逐后，只要其他层还有副本，查找仍会命中；所有层都被逐出后才算真正 MISS。

### 5.4 状态转移表

| 事件 | 前置状态 | 后置状态 | 约束 |
| --- | --- | --- | --- |
| StoreStart（GPU→CPU/SSD） | 该层 ABSENT | WRITING | 该层无 READY/WRITING；GPU 块存在 |
| StoreEnd 成功 | WRITING | READY | 解除 pin |
| StoreEnd 失败 | WRITING | ABSENT | 解除 pin，记 metrics |
| LoadStart（CPU→GPU） | CPU READY | CPU LOADING | GPU 目标块已预留且 pin |
| LoadStart（SSD→CPU） | SSD READY | SSD LOADING | CPU 目标副本槽已预留 |
| Load 段 1 完成（SSD→CPU） | SSD LOADING | SSD READY；CPU WRITING→READY | 提升副作用写 CPU 副本 |
| Load 段 2 完成（CPU→GPU） | CPU LOADING | CPU READY；GPU READY | GPU 块 hash 生效 |
| 驱逐（任一层） | READY | ABSENT | 仅限 ref_cnt == 0 |

## 6. KVCacheManager 扩展 API

保持现有方法签名兼容，新增/调整以下接口：

```python
def lookup_prefix_blocks(self, request: Request) -> PrefixLookupResult:
    """GPU 本地查找 + CPU/SSD 查找，一次返回三层结果与各层命中 token 数。"""

def take_newly_cached_block_hashes(self, request: Request) -> list[Hashable]:
    """batch end 调用：取出该请求本 batch 内新成为完整块的 hash（用于写穿 store）。"""

def allocate_slots(
    self,
    request: Request,
    num_tokens: int,
    new_computed_blocks: list[KVCacheBlock] | None = None,
    num_external_computed_tokens: int = 0,
    delay_cache_blocks: bool = False,
    reserved_blocks: int = 0,
) -> list[KVCacheBlock] | None:
    """为低层命中的 token 预留 GPU block（delay_cache_blocks=True 时暂不标记为可计算）。"""

def on_store_complete(self, hashes: list[Hashable], tier: KVCacheTier, success: bool) -> None:
    """StoreEndEvent 回调：WRITING -> READY（或回滚到 ABSENT）。"""

def on_load_complete(
    self, hashes: list[Hashable], gpu_block_ids: list[int], tier: KVCacheTier, success: bool
) -> None:
    """LoadEndEvent 回调：CPU/SSD LOADING -> READY（副本保留），GPU 块 hash 生效。"""
```

实现要点：

- `cache_full_blocks` 在给块首次分配 hash 时，同时把 hash 记入该请求的
  `_newly_cached_block_hashes`（batch end 时 drain）；
- `BlockPool._maybe_evict_cached_block` 改为回调 `TieredCacheManager.on_gpu_block_evicted(hash)`，
  只删 GPU 记录，不发起 store；
- `free()` 不再负责 store（写穿在 batch end 已发生），只按现有逻辑释放 GPU 块；
- store 去重与状态检查全部收敛在 `TieredCacheManager` 内。

## 7. 事件与时序

新增 `EventType`（`frontier/types/event_type.py`）：

```text
KV_CACHE_LOAD_START
KV_CACHE_LOAD_END
KV_CACHE_STORE_START
KV_CACHE_STORE_END
```

新增事件类（放在 `frontier/events/`，结构与 `KVCacheTransferStartEvent` 对齐）：

```python
class KVCacheStoreStartEvent(BaseEvent):
    """携带 hashes、源 tier（GPU）、目标 tier（cpu|ssd）、size_bytes、transfer_time_ms、replica/dp。"""
    # handle_event: 标记 WRITING + pin -> 生成 StoreEndEvent(time + transfer_time)

class KVCacheStoreEndEvent(BaseEvent):
    """on_store_complete()：WRITING -> READY；解除 pin；若目标层此前因满而失败则记 metrics。"""

class KVCacheLoadStartEvent(BaseEvent):
    """携带 hashes、gpu_block_ids、源 tier（cpu|ssd）、段信息（ssd->cpu | cpu->gpu）、size_bytes。"""
    # handle_event: 标记 LOADING -> 生成 LoadEndEvent(time + transfer_time)

class KVCacheLoadEndEvent(BaseEvent):
    """on_load_complete()：
    - SSD->CPU 段：SSD READY + 写 CPU 副本（WRITING -> READY）；
    - CPU->GPU 段：GPU READY，请求从等待集合移除 -> ReplicaScheduleEvent。"""
```

调度器接入（`vllm_v1_engine_replica_scheduler` admission 循环，当前约 3072 行）：

1. `_prepare_prefix_cache_admission()` 之后调用 `lookup_prefix_blocks()`；
2. 若 `cpu_tokens + ssd_tokens > 0`：
   - 计算需要 load 的 hash 集合与所需 GPU block 数；
   - `allocate_slots(..., delay_cache_blocks=True, reserved_blocks=...)` 预留；
   - 创建 `KVCacheLoadStartEvent`，request 加入 `_pending_multi_level_load_requests`；
   - 本次迭代不消耗 token budget、不创建 batch；
3. 若结果含 `pending_tokens`（WRITING/LOADING 中）：本次跳过，等待后续调度事件再试；
4. `KVCacheLoadEndEvent`（CPU→GPU 段完成）处理：从等待集合移除 → 发 `ReplicaScheduleEvent`；
   再次调度时 `get_computed_blocks()` 命中刚加载的 GPU 块。

时序约束：

- load 完成前不开始该请求的 prefill（第一版串行；`enable_overlap` 后置）；
- 等待加载中的请求不占用 token budget / batch slot；
- in-flight 传输占用的 GPU 与低层块都要 pin，admission 时计入 `reserved_blocks`，否则可能死锁；
- 同一 hash 的 store 与 load 互斥（由状态机保证）；
- SSD load 的两段事件必须按序完成（段 1 完成后才能发段 2）。

## 8. 时间模型（AnalyticalTierTransferPredictor）

```text
transfer_time_ms =
    latency_ms + (size_bytes / effective_bandwidth_bps * 8e3) * (blocks / blocks_per_transfer)
effective_bandwidth = configured_bw * compression_ratio_factor（压缩时）
```

传输段与参数：

| 段 | 带宽参数 | 延迟参数 |
| --- | --- | --- |
| GPU → CPU（store） | `gpu_to_cpu_bandwidth_gbps` | `gpu_to_cpu_latency_ms` |
| GPU → SSD（store） | `gpu_to_ssd_bandwidth_gbps` | `gpu_to_ssd_latency_ms` |
| CPU → GPU（load） | `gpu_to_cpu_bandwidth_gbps` | `gpu_to_cpu_latency_ms` |
| SSD → CPU（load 段 1） | `cpu_to_ssd_bandwidth_gbps` | `cpu_to_ssd_latency_ms` |

说明：

- 写穿 store 的 GPU→CPU 与 GPU→SSD 两路**相互独立**，各自按上表计算耗时（第一版不建模争用）；
- SSD load 总耗时 = SSD→CPU 段 + CPU→GPU 段，两段串行；
- KV 大小计算：把 `AnalyticalKVCacheTransferPredictor._calculate_kv_cache_size_for_tokens`
  提取为公共工具函数，供 PDD transfer 与 tier transfer 共用；
- 第一版不建模：多传输并发争用带宽、load 与 prefill 计算重叠（后置）。

## 9. 配置设计

新增多态配置（与 `kv_cache_transfer_config` 同模式，文件
`frontier/config/multi_level_cache_config.py`）：

```python
@dataclass
class BaseMultiLevelCacheConfig(BasePolyConfig):
    pass  # get_type() 由子类实现


@dataclass
class AnalyticalMultiLevelCacheConfig(BaseMultiLevelCacheConfig):
    cpu_capacity_gb: float = 0.0        # 0 = 禁用 CPU 层
    ssd_capacity_gb: float = 0.0        # 0 = 禁用 SSD 层
    eviction_policy: str = "lru"        # 第一版仅 "lru"（各层独立）
    enable_async_load: bool = True      # False = 阶段1同步近似
    store_threshold: int = 1            # 引用次数达到阈值才写穿（防写放大）
    blocks_per_transfer: int = 1
    gpu_to_cpu_bandwidth_gbps: float = 64.0
    gpu_to_cpu_latency_ms: float = 0.05
    gpu_to_ssd_bandwidth_gbps: float = 7.0
    gpu_to_ssd_latency_ms: float = 0.1
    cpu_to_ssd_bandwidth_gbps: float = 7.0
    cpu_to_ssd_latency_ms: float = 0.1
    enable_compression: bool = False
    compression_ratio: float = 1.0
```

挂载点：

- `SimulationConfig.multi_level_cache_config: BaseMultiLevelCacheConfig`（默认 none 类型 = 关闭）；
- CLI 前缀由 `flat_dataclass` 自动生成：
  `--multi_level_cache_config_type analytical --multi_level_cache_config_cpu_capacity_gb ...`；
- 本期固定只有 CPU 与 SSD 两个低层，没有其他 tier 配置项；
- 容量换算：`num_cpu_blocks = cpu_capacity_gb * 1024^3 / bytes_per_block`，`bytes_per_block`
  复用 `MemoryPlanner._get_kv_cache_memory_per_layer_per_block() * num_layers` 的公式
  （含 attention family / TP worker 布局）；`DECODE_FFN` 等无 KV cluster 直接为 0。

Release guards（`SimulationConfig.__post_init__` 或 cluster 校验）：

```text
- multi_level_cache enabled 且 enable_prefix_caching=False        -> 报错
- multi_level_cache enabled 且 replica scheduler 非 vllm_v1       -> 报错
- multi_level_cache enabled 且 sys_arch == pd-disaggregation      -> 报错（第一版）
- multi_level_cache enabled 且 cluster_type == DECODE             -> 报错
- cpu_capacity_gb == 0 且 ssd_capacity_gb == 0                     -> 报错（空配置）
- spec decode 与 prefix caching 的现有冲突规则照旧
```

## 10. 代码改动清单

| 文件/模块 | 改动 |
| --- | --- |
| `frontier/config/multi_level_cache_config.py`（新） | 多态配置 + 校验 |
| `frontier/config/config.py` | `SimulationConfig.multi_level_cache_config` 字段 + guards |
| `frontier/types/event_type.py` | 新增 4 个事件类型 |
| `frontier/kv_cache/tiered_cache_manager.py`（新） | CPU/SSD 副本池、状态机、写穿 store、按序查找、驱逐 |
| `frontier/kv_cache/base_kv_cache_manager.py` | `lookup_prefix_blocks` / `allocate_slots` 扩展 / 新块 hash 跟踪 |
| `frontier/kv_cache/kv_cache_block_pool.py` | evict 时回调删除 GPU 记录（不丢低层副本） |
| `frontier/kv_cache_transfer/`（或新 `frontier/tier_transfer/`） | 提取公共 KV 大小计算；新增 tier transfer predictor + registry |
| `frontier/events/kv_cache_load_*_event.py`、`kv_cache_store_*_event.py`（新） | 事件处理 + trace/metrics 钩子 |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | admission 集成、等待集合、batch end 触发 store、reserved blocks |
| `frontier/events/cluster_batch_end_event.py` | prefill/decode batch 结束时调用 `take_newly_cached_block_hashes` 并发 store 事件 |
| `frontier/entities/request.py` | load 等待时间字段与回调（与 PDD transfer 字段分离） |
| `frontier/metrics/metrics_store.py` | per-tier 指标 + TTFT 分解 |
| `frontier/trace/` | store/load span 命名与 attrs（复用 TRANSFER kind，暂不新增 kind） |
| `frontier/simulator.py` | 构造 tier predictor 并注入 |
| `docs/cli/README.md`、`AGENTS.md` | 文档与 release surface 更新 |

## 11. 指标输出

- `PrefixCacheStats` 扩展：`gpu_hits / cpu_hits / ssd_hits / pending_lookups`；
- `system_metrics["multi_level_kv_cache_statistics"]`：
  - 每层：store 次数/字节/耗时、load 次数/字节/耗时、hit 次数、evict 次数、当前占用块数；
  - 写放大：`total_store_bytes / unique_kv_bytes`（衡量写穿成本）；
  - store 失败次数（目标层满且无可逐出副本）；
- 请求级 TTFT 分解：`prefill_exec_time + kv_cache_transfer_time（PDD）+ multi_level_load_time`；
- trace：新增 `KV_LOAD` / `KV_STORE` span（复用 `SpanRecord`，kind 可先复用 `TRANSFER` 并带
  `medium: cpu|ssd` 与 `direction: load|store` 属性）。

## 12. 测试计划

单元测试：

- 写穿不变量：store 完成后 CPU 与 SSD 均有 READY 副本；同 hash 重复 store 被两层去重；
- 按序查找：GPU → CPU → SSD 顺序正确；CPU 驱逐后 SSD 仍可命中；GPU 驱逐后低层仍可命中；
- 两段 load：SSD LOADING → CPU WRITING → CPU READY → CPU LOADING → GPU READY 的顺序与状态合法；
- 状态机：非法转移抛错、同 hash 并发 store/load 拒绝、WRITING/LOADING 副本不可驱逐；
- 容量与驱逐：LRU 顺序、目标层满时先逐出再写入、放不下时 store 失败；
- `TierTransferPredictor` 时间/大小计算；配置 guards 各分支。

集成测试（复用 `examples/fixtures/prefix_cache_shared_session_trace.csv`）：

- 关闭多级缓存 = 现有行为（回归，必须零 diff）；
- CPU-only：小 HBM + 大 CPU，命中 CPU 的请求 TTFT 增加 load 时间；二次请求因 CPU 副本命中而不再走 SSD；
- 异步：等待加载中的请求不阻塞其他请求；LoadEnd 触发重新调度；
- 死锁防护：所有 GPU block 被 in-flight load 占用时 admission 拒绝而不是卡死；
- 驱逐独立性：SSD 满逐出后 CPU 副本仍在，命中路径回到 CPU；
- PDD + 多级缓存 guard 报错；
- 现有 `test_prefix_cache_cluster_validation.py`、`test_kv_transfer_completion_contract.py`
  继续通过。

## 13. 实施阶段与里程碑

### 阶段 0：骨架与准备（2–3 天）

- 提取公共 KV 大小计算工具；
- 新增配置类 + CLI 字段 + guards（默认关闭，零行为变化）；
- 新增 4 个 EventType 枚举。

验收：`--multi_level_cache_config_type none` 全量现有测试通过。

### 阶段 1：CPU-only 写穿 + 同步近似（1–2 周）

- `TieredCacheManager` 仅 CPU 层：写穿 store（batch end 触发）、LRU 驱逐、容量记账；
- load 同步近似：CPU 命中时把 PCIe 传输时间直接加进 prefill 等待，不引入异步状态；
- 打通数据通路：GPU 命中 → CPU 命中 → miss 三级查找与 token 记账。

验收：共享 prefix trace 下开启/关闭多级缓存，hit 率不变、TTFT 差值与 load 时间一致；
写穿不变量成立（store 后 CPU 有副本、GPU 驱逐后仍可命中 CPU）。

### 阶段 2：异步状态机 + SSD（3–5 周）

- lookup 四态、Load/Store 事件、`WAITING_FOR_KV_LOAD`、pin/reserve、LRU、
  `store_threshold`、`blocks_per_transfer`；
- SSD 层与两段式 load（SSD→CPU→GPU，含 CPU 副本提升副作用）；
- 指标、trace、TTFT 分解；
- 死锁与交错测试补齐。

验收：所有第 12 节集成测试通过；事件交错随机测试（property-style）无非法状态。

### 阶段 3：增强（可选，6 周以上，按需启动）

- 带宽争用 / 并发模型；
- load 与 prefill overlap（**已实现**：见 `layerwise-kv-load-design.md`，
  支持 CPU/SSD 逐层加载、跨链路流水线与 `load_compute_interference_factor`）；
- `pd-disaggregation` 支持（decode 侧读取 + 与 PDD transfer 叠加语义）；
- 多 replica 共享低层缓存语义、ARC、压缩精细化。

## 14. 风险与开放问题

1. **写放大**：写穿意味着每个完整块都要向每层写一份副本；`store_threshold`、按层开关
   （`cpu_capacity_gb=0` / `ssd_capacity_gb=0`）可缓解，但极端 workload 下 SSD 写放大仍可观；
   指标中需暴露 `total_store_bytes` 供评估。
2. **store 触发点**：batch end 触发（本设计）vs request end 触发会影响低层命中窗口与写放大；
   第一版选 batch end（贴近 LMCache，且与 PDD 的 batch 级 transfer 事件自然对齐），
   后续可用开关对比。
3. **时间模型校准**：没有 profiling 数据时，load/store 延迟只有趋势意义；建议参数先按
   PCIe/NVMe 典型值，后续用真实测量校准。
4. **并发传输争用**：多路 store/load 同时发生时带宽会被瓜分，第一版不建模；
   阶段 3 已通过 `TransferBandwidthLedger` 实现（layerwise 逐层事件与 store
   同链路并发均分带宽）。
5. **per-replica 私有 vs 共享**：第一版 per-replica 私有（与 GPU block 一致，且现有
   prefix caching 要求 sticky cluster scheduler），共享语义后置。
6. **与 PDD 的交互**：PDD 下 prefill→decode 已有 transfer，多级缓存叠加会改变 TTFT 分解，
   第一版直接 guard 掉，避免语义未定前引入回归。
7. **sglang 等 scheduler**：第一版只支持 `vllm_v1`，其余保持现状并在 guard 中明确报错。

## 15. 验证标准与验收清单

### 15.1 通用验证基线（每个阶段都必须通过）

```bash
# 回归测试
python -m pytest tests/unit/test_prefix_cache_cluster_validation.py \
  tests/unit/test_kv_transfer_completion_contract.py \
  tests/unit/test_monolithic_eager_attention_decode_cache.py -q

# 功能关闭回归：--multi_level_cache_config_type none 时行为零变化
# （可配合 trace diff：python -m frontier.trace diff <run_off> <run_on_off>）
```

所有带 trace 的验收都通过以下方式启用：

```bash
--metrics_config_enable_structured_trace \
--metrics_config_structured_trace_output_file frontier_trace.jsonl
```

### 15.2 分阶段验收标准

| 阶段 | 验收标准 |
| --- | --- |
| 阶段 0（骨架） | 默认关闭，全量现有测试通过；guard 测试覆盖：开启但 prefix caching 关闭 / 非 vllm_v1 / PDD / 空容量 → 全部报错；`none` 配置下 trace 与改动前 diff 为零 |
| 阶段 1（CPU-only 同步） | 单元：写穿不变量（store 后 CPU 有副本）、LRU、容量记账、store 去重；集成（prefix fixture）：开关对比 hit 率不变，`TTFT(on) - TTFT(off) ≈ 预期 load 时间`，CPU 容量调小后命中率下降；trace 中出现 `kv_cache_store` span |
| 阶段 2（异步 + SSD） | 状态机单元测试（四态、pin、驱逐保护、同 hash 并发拒绝）；集成：等待加载不占 token budget、LoadEnd 重新调度、reserved_blocks 防死锁、SSD 两段 load 顺序、CPU 驱逐后 SSD 仍命中；metrics per-tier 计数与 TTFT 分解正确；Perfetto 中可见 store/load span 与四个事件标记；全量回归通过 |
| 阶段 3（增强，可选） | 带宽争用与 load/prefill overlap 已实现（`layerwise-kv-load-design.md`）；PDD 各自设计对比实验与指标门槛另行制定 |

### 15.3 一次性完成（不推荐）的验收标准

若选择一次性合入，必须**同时**满足阶段 0 + 1 + 2 的全部标准，且单个改动预计 4k 行以上、
横跨调度事件循环与状态机，排错与回归定位成本显著高于分阶段。不推荐。

### 15.4 全量功能验收（最终验收）

**定量部分**：

- 接近真实的仿真：prefix cache fixture + 小 HBM + CPU/SSD 容量 + analytical backend，
  开启多级缓存与 structured trace；
- metrics JSON 断言：gpu/cpu/ssd hit 数均 > 0；store/load 次数与字节和事件数一致；
  `TTFT = prefill_exec_time + multi_level_load_time` 分解成立；写放大（store bytes / unique bytes）
  在配置阈值内；
- 功能关闭回归零变化。

**可视化部分（核心验收，用户目标）**：

```bash
# 1. 跑一次启用多级缓存的仿真（含 structured trace）
bash examples/architecture/co-location/offline/moe_prefix_caching.sh \
  --metrics_config_enable_structured_trace \
  --metrics_config_structured_trace_output_file frontier_trace.jsonl \
  # + 多级缓存参数（cpu/ssd 容量、带宽等）

# 2. 导出 Perfetto 格式
python -m frontier.trace export <run_dir> --format perfetto
# 输出 <run_dir>/export/perfetto_trace.json
```

用 Perfetto UI（或 chrome://tracing）打开 `perfetto_trace.json`，应直观看到：

1. 每个 replica lane 上，在 prefill/decode batch 结束位置出现 **`kv_cache_store`** span
   （attrs：`tier=cpu|ssd`、`direction=store`、`hashes`、`bytes`、`transfer_time_ms`）；
2. 命中请求的 prefill 之前出现 **`kv_cache_load`** span：CPU 命中为单段（`cpu->gpu`），
   SSD 命中为两段（`ssd->cpu` 后接 `cpu->gpu`）；
3. REQUEST 条带上可见“admission 后、prefill 前”的等待间隙（load 期间）；
4. DES Events lane 上出现 `KV_CACHE_STORE_START/END` 与 `KV_CACHE_LOAD_START/END` 事件标记，
   与 span 时间一一对应。

**可控演示场景**（一次跑完覆盖三种读取路径）：

- req1：全 miss，计算并写穿 → 出现 CPU/SSD store spans；
- req2：CPU 命中 → 单段 cpu->gpu load span；
- req3（提前用小 `cpu_capacity_gb` 让 CPU 副本被逐出）：SSD 命中 → 两段 load span。

span 命名约定：`kv_cache_store` / `kv_cache_load`，复用 `TRANSFER` kind（不改 trace schema）；
attrs 携带 `tier` / `direction` / `bytes` / `transfer_time_ms`。若后续希望独立 category，
再新增一个 span kind（涉及 schema/report/export 的小改动）。
