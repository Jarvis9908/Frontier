# SSD GC 长尾时延仿真 架构设计（多级 KV Cache 链路服务模型）

> 状态：Design v1.0（待评审，未实现）
> 目标版本：`pre-release-v0.2` 之后的多级 KV Cache 增强
> 关联文档：
> - [multi-level-kv-cache-design.md](./multi-level-kv-cache-design.md)（多级缓存总体设计）
> - [layerwise-kv-load-design.md](./layerwise-kv-load-design.md)（load 与 prefill 逐层流水线）
> - [multi-level-kv-cache-phase3a.md](./multi-level-kv-cache-phase3a.md)（带宽竞争模型）
> 设计约束：以当前 release 分支（`codex/ssd`，layerwise M0-M6）架构为准，不依赖任何实验分支实现；
> `enable_ssd_gc=False` 时，仿真行为与现状字节级一致。

## 1. 背景与目标

### 1.1 背景

SSD 的垃圾回收（Garbage Collection, GC）会周期性占用 NAND 介质，使 host I/O 出现低频长尾时延。
在多级 KV Cache 场景中，SSD 承载两类业务流量：

1. **load（读）**：`SSD -> CPU -> GPU` 两段式加载，位于 admission 关键路径，直接决定 TTFT；
2. **store（写）**：batch 结束时的 write-through 写盘，异步执行，但 store 完成延迟会通过
   `HIT_PENDING` 状态间接影响等待同一 block 的请求。

当前项目已实现 layerwise 异步加载：每层 KV 的传输与 prefill 计算在 DES 时间线上重叠，TTFT 逼近
`max(总 load 时间, 总计算时间) + 流水线填充`。但 layerwise 只能掩盖**带宽传输时间**，无法掩盖
**排队等待**：一旦 SSD 处于 GC 窗口，到达的读请求需要等到 GC 结束后才能服务，这段等待直接暴露到
prefill 关键路径。

本项目无法实测目标 SSD 的 GC 行为，只能借用理论模型。因此设计目标是：在 DES 中建立**可解释、
可扫描、默认关闭、确定性可复现**的 SSD GC 长尾仿真，支持 GC on/off、layerwise on/off、触发模式、
服务模式、参数三档假设的对照实验，并把结论严格限定为机制与趋势级别。

### 1.2 目标

1. 在 DES 时间线上显式建模 SSD GC 的**触发**、**stall** 与 **GC 期间对 KV I/O 的服务影响**；
2. 长尾时延正确传导到请求级指标：TTFT、store 完成时间、`HIT_PENDING` 等待、TPOT（经由 store 链）；
3. 与现有架构分层正交：不修改 `TieredCacheManager` 的存储语义，GC 作为独立链路服务模型注入；
4. 默认关闭、字节级回归；开启后确定性可复现、指标/trace 完整可观测；
5. 提供理论参数（超配率、写放大、GC 拷贝带宽、lognormal 抖动等）的低/中/高三档假设扫描入口。

### 1.3 范围

- 支持：`co-location` + `vllm_v1` replica scheduler + `enable_prefix_caching=True` + `analytical`
  多级缓存后端（与现有多级 KV Cache 的 release 约束一致）；
- 支持：SSD tier 启用的场景（`ssd_capacity_gb > 0`）；
- 建模流量：SSD 读（`ssd_to_cpu` load 段，含 layerwise 逐层）与 SSD 写（write-through store）；
- 粒度：cache domain（与 `TieredCacheManager`、`TransferBandwidthLedger` 同生命周期、同粒度）；
- 触发模式：`write_volume`（物理写量触发，默认）、`periodic`（周期触发，对照/机制验证）、`off`（对照）；
- 服务模式：`degraded_bandwidth`（默认）、`full_block`（极值档）；
- 排队策略：`reads_first`（load 优先）、`fifo`。

### 1.4 非目标

- 不做 SSD 内部 FTL、磨损均衡、通道/Die 仲裁的精确仿真；
- 不做实测校准；不声称真实硬件的定量预测；
- 不修改 `TieredCacheManager` 的容量、LRU、READY/WRITING/LOADING 状态机语义；
- 第一版不建模"每物理盘"拓扑（每 domain 聚合为一个 SSD 池）；多盘条带、per-drive 错相作为后续扩展；
- 不建模 GC 自身拷贝产生的写放大回馈（GC 期间迁移有效页产生的额外写量，开放问题 §9）；
- 不建模 store 数据的丢失/损坏（GC 失败等可靠性场景）。

### 1.5 成功标准

1. `enable_ssd_gc=False` 时，现有全部测试与输出字节级一致（硬回归门）；
2. GC 开启时因果链成立：写量触发 -> GC 窗口 -> I/O 排队/降速 -> 关键路径时延增加 -> TTFT 尾部劣化；
3. layerwise 掩不掉 GC 等待：GC 阻塞产生的 queue wait 以增量形式进入 TTFT；
4. 指标与 trace 可完整归因：GC 次数、stall 分布、队列深度、请求级 GC 等待、store defer 占比；
5. 参数可解释且支持低/中/高三档扫描；实验结论明确标注 theory-only。

## 2. 现状与问题分析

### 2.1 现有多级 KV Cache 链路

| 组件 | 文件 | 职责 |
| --- | --- | --- |
| 配置 | `frontier/config/multi_level_cache_config.py` | CPU/SSD 容量、带宽、异步/layerwise、带宽竞争、cache domain 参数 |
| 存储 | `frontier/kv_cache/tiered_cache_manager.py` | per-domain CPU/SSD 副本、LRU、状态机、store/load 记账 |
| 链路 | `frontier/kv_cache_transfer/bandwidth_ledger.py` | `cpu` / `ssd_read` / `ssd_write` 三条物理链路，并发共享带宽 |
| 时延 | `frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py` | `latency_ms + size / effective_bw` |
| 事件 | `frontier/events/kv_cache_store_start/end_event.py`、`kv_cache_load_start/end_event.py` | 异步 store/load 生命周期 |
| 调度 | `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | store 触发（batch 结束）、load 计划、layerwise 逐层链、domain 路由 |
| 指标 | `frontier/metrics/metrics_store.py`、`constants.py` | store/load 计数、TTFT、trace span |

关键现状语义：

- SSD 传输时延 = 固定 latency + `size / (带宽 × efficiency / 并发数)`，**无随机性、无设备状态、无排队**；
- store 在 batch 结束时异步发出，不阻塞本请求；load 在 admission 时发出，请求停留在 waiting queue，
  load 完成才重新调度（`ReplicaScheduleEvent`）；
- layerwise 模式把 `ssd_to_cpu` 与 `cpu_to_gpu` 按层切分，双链路流水线；prefill 计算按层门控；
- 每个 cache domain 有独立的 `TieredCacheManager` 与 `TransferBandwidthLedger`；
  `cache_domains_per_replica > 1` 时按 `session_hash` / `round_robin` 映射请求到 domain。

### 2.2 GC 长尾进入关键路径的机制

```text
SSD GC 窗口开启（gc_busy=True）
  ├─ 到达的 ssd_to_cpu load：排队或降速 -> 等待进入 prefill 关键路径 -> TTFT 上升
  ├─ 到达的 ssd_write store：排队或降速 -> store 完成延迟
  │    └─ 依赖该 block 的 HIT_PENDING 请求被延迟（间接进 TTFT）
  └─ layerwise：只隐藏"带宽传输"，不隐藏"GC 排队等待"
```

因此 GC 仿真的核心不是给传输时延加一个随机数，而是建模**设备服务状态**对 I/O 完成时间的影响。

### 2.3 现有实现缺口

1. 无 SSD 设备状态（无 GC busy / 无写量累计）；
2. 无 I/O 排队机制（传输时延与到达时刻无关）；
3. 无随机分布支持（全部确定性公式）；
4. 无 GC 相关指标与 trace。

## 3. 设计原则

1. **GC 是链路服务模型，不是存储特性**：GC 不关心 block hash 与 LRU，只改变 SSD 链路对 I/O 的
   服务能力；因此独立成模块，`TieredCacheManager` 零改动。
2. **分层正交**：存储（`TieredCacheManager`）-> 链路（`TransferBandwidthLedger` + 新增
   `SsdGcState`）-> 时延（predictor）-> 事件（传输事件）逐层注入，不跨层调用。
3. **最小侵入**：只修改两个传输事件的处理逻辑 + store 完成时的写量计数 + metrics/trace，
   scheduler 的事件生成调用点不改。
4. **服务模型可插拔**：`degraded_bandwidth` 为默认（连续降速，更接近现代 SSD 后台增量 GC），
   `full_block` 为极值档（完整阻塞 + FIFO/优先级队列）。
5. **触发模型与 stall 模型解耦**：触发（什么时候 GC）与 stall（GC 持续多久）可独立配置与扫描。
6. **默认关闭 + 字节级回归**：`enable_ssd_gc=False` 时所有 GC 代码路径不生效。
7. **确定性**：fire 顺序由 DES 写完成事件顺序决定；stall 用 per-domain 独立 RNG 在 fire 时同步抽样。
8. **theory-only 边界**：参数未标定时只允许机制与趋势结论，禁止外推真实硬件分位数。

## 4. 总体架构

### 4.1 组件图

```mermaid
flowchart LR
    subgraph Scheduler["vllm_v1 ReplicaScheduler (per domain)"]
        TC["TieredCacheManager<br/>(存储: 容量/LRU/状态机)"]
        LG["TransferBandwidthLedger<br/>(链路并发共享)"]
        GC["SsdGcState<br/>(新增: 触发/stall/排队)"]
        PR["AnalyticalTierTransferPredictor<br/>(基础时延)"]
    end
    EV["KVCacheLoad/StoreStartEvent"]
    GCEV["SSDGcStartEvent / SSDGcEndEvent (新增)"]

    EV -->|"ssd_to_cpu / ssd_write"| GC
    GC -->|"NORMAL: 原时延"| EV
    GC -->|"GC: 排队/降速 + 释放闭包"| GCEV
    GCEV -->|"GCEnd 释放队列"| EV
    TC <--> EV
    LG <--> EV
    PR --> EV
```

### 4.2 组件职责

| 组件 | 职责 |
| --- | --- |
| `SsdGcConfig` | GC 全部配置字段与校验（嵌在 `AnalyticalMultiLevelCacheConfig` 内） |
| `SsdGcState` | per-domain GC 状态机：写量计数、触发判定、stall 抽样、I/O 排队/降速、GCEnd 释放 |
| `SSDGcStartEvent` / `SSDGcEndEvent` | GC 窗口的 DES 生命周期事件；GCEnd 释放队列并探测连续 fire |
| `KVCacheLoadStartEvent` / `KVCacheStoreStartEvent` | 在 SSD 段经 `SsdGcState.plan_io` 决策完成时间 |
| `KVCacheStoreEndEvent` | SSD store 真正完成后累计写量（GC 触发源） |
| `MetricsStore` 扩展 | GC 指标、stall 分布、真实时延 span、请求级 GC 等待 |

### 4.3 数据流

正常路径（与现状一致）：

```text
传输 Start -> plan_io(NORMAL) -> 返回原 end_time -> 构造 End 事件 -> End handler 记账
```

GC 期间路径：

```text
SSD store End -> on_ssd_write_completed(now, bytes)
  -> 写量跨阈值且 idle -> 抽样 stall -> GCStartEvent(now) + GCEndEvent(now+stall)

GC busy 期间到达的 ssd_to_cpu load / ssd_write store：
  -> plan_io(GC) -> full_block: 入队(priority, emit_at, base_duration, build_end闭包)
                  -> degraded: duration = base / r，直接返回新 end_time

GCEndEvent.handle:
  -> 按优先级/顺序释放队列：end = max(emit_at, gc_end) + 服务后时长
  -> 翻转 idle -> 探测链式 fire（GC 期间新增写量再次跨阈值）
```

## 5. 详细设计

### 5.1 配置模型

在 `AnalyticalMultiLevelCacheConfig` 中新增以下字段（全部默认关闭/零影响）：

| 字段 | 类型/默认 | 说明 |
| --- | --- | --- |
| `enable_ssd_gc` | `bool = False` | 总开关。False 时所有 GC 路径短路 |
| `gc_trigger_mode` | `str = "write_volume"` | `write_volume` / `periodic` / `off` |
| `overprovisioning_ratio` | `float = 0.2` | 超配空间占比，用于推导写量触发阈值 |
| `write_amplification` | `float = 0.0` | 写放大；`<=0` 时用 `1/(1-u)` 推导 |
| `gc_trigger_write_gb` | `float = 0.0` | 绝对 host-write 触发间隔（GB）；`>0` 覆盖推导值 |
| `gc_interval_sec` | `float = 0.0` | `periodic` 模式下的触发间隔（秒） |
| `gc_phase_offset` | `float = 0.0` | 初始相位 `[0,1)`，用于多 domain 错开 |
| `gc_service_policy` | `str = "degraded_bandwidth"` | `degraded_bandwidth` / `full_block` |
| `gc_degraded_bandwidth_ratio` | `float = 0.5` | GC 期间有效带宽 / 名义带宽，`(0,1]` |
| `gc_priority_policy` | `str = "reads_first"` | `reads_first` / `fifo` |
| `gc_stall_mode` | `str = "structured_jitter"` | `structured_jitter` / `lognormal` |
| `gc_copy_bandwidth_gbps` | `float = 2.0` | 结构化 stall 的 GC 拷贝带宽 |
| `gc_fixed_overhead_ms` | `float = 0.0` | 结构化 stall 的固定开销 |
| `gc_valid_ratio` | `float = 0.0` | 结构化 stall 的有效数据比例；`<=0` 时用 `1-u` |
| `gc_lognormal_mu` | `float = ln(5)` | lognormal stall 的 log-space 均值（ms） |
| `gc_lognormal_sigma` | `float = 1.0` | lognormal stall 的 log-space 标准差 |
| `gc_random_seed` | `Optional[int] = None` | GC RNG 种子；None 时从全局 seed 派生 |
| `gc_max_consecutive_passes` | `int = 0` | 连续 fire 上限；`0` = 不限（防失控可配） |

校验规则（`__post_init__`）：

- `enable_ssd_gc=True` 要求 `ssd_capacity_gb > 0`，否则报错；
- `enable_ssd_gc=True` 要求 `enable_async_load=True`（GC 依赖事件驱动路径；同步近似模式不适用）；
- `gc_trigger_mode` / `gc_service_policy` / `gc_priority_policy` / `gc_stall_mode` 必须是合法值；
- `gc_degraded_bandwidth_ratio ∈ (0,1]`；`gc_phase_offset ∈ [0,1)`；
- `gc_lognormal_sigma > 0`；`gc_interval_sec > 0`（periodic 模式必填）；
- `write_volume` 模式下 `gc_trigger_write_gb > 0` 与"超配/写放大推导"至少有一个可计算。

### 5.2 SsdGcState 状态机

新增文件：`frontier/kv_cache_transfer/ssd_gc_state.py`（与 `bandwidth_ledger.py` 同层）。

状态：

```text
NORMAL ──写量跨阈值/周期到点──> GC_ACTIVE ──GCEnd 释放+探测──> NORMAL 或 GC_ACTIVE(链式)
```

核心字段：

- `_write_counter`：累计已完成 SSD 写字节数（write_volume 模式，永不重置，用于诊断）；
- `_gc_threshold_bytes`：触发阈值（见 §5.3）；
- `_gc_counter_at_last_fire`：最近一次 fire 时的计数基准（阈值滑动，见下）；
- `_gc_busy`：单实例互斥；`_gc_free_at`：GC 释放时刻；
- `_io_queue`：`deque[(priority, seq, emit_at, base_duration_ms, direction, build_end)]`；
- `_rng`：per-domain 独立 RNG；`_stats`：GC 次数、stall 数组、峰值队列深度等。

公开接口：

```python
def plan_io(self, *, direction: str, emit_at: float, duration_ms: float,
            build_end: Callable[[float], Optional[BaseEvent]],
            ) -> tuple[bool, Optional[float]]:
    """NORMAL -> (False, emit_at + duration_ms)；GC 期间按策略入队或降速。
    full_block: 入队并返回 (True, None)；degraded: 返回 (False, 新 end_time)。"""

def on_ssd_write_completed(self, now: float, bytes_: int) -> List[BaseEvent]:
    """累计写量并触发 GC，返回 [GCStartEvent, GCEndEvent] 或 []。"""

def on_gc_end(self, now: float) -> List[BaseEvent]:
    """释放队列 -> 翻转 idle -> 探测链式 fire。"""
```

链式 fire（阈值滑动）语义：

- 首次 fire：`_write_counter - _gc_counter_at_last_fire >= threshold` 且 idle；
- fire 时记录 `_gc_counter_at_last_fire = _write_counter`；
- GCEnd 后重新探测，只有 **GC 窗口期间新增的写量**再次跨阈值才链式 fire；
- 避免"累计写量永久超过阈值导致无限链式 fire"的死循环；
- `gc_max_consecutive_passes > 0` 时链式 fire 次数受限（防御性开关）。

### 5.3 触发模型

**write_volume（默认，物理写量触发）**

阈值推导：

```text
u = 1 - overprovisioning_ratio
WA = write_amplification if write_amplification > 0 else 1 / (1 - u)
threshold_bytes = overprovisioning_bytes * WA
overprovisioning_bytes = ssd_capacity_bytes * overprovisioning_ratio
```

若 `gc_trigger_write_gb > 0`，直接 `threshold_bytes = gc_trigger_write_gb * 1e9`（用于大容量盘短仿真）。

写量来源：SSD store **真正完成**时（`KVCacheStoreEndEvent`，tier=SSD）累计 `size_bytes`。
只累计实际完成写入，不计入排队中/失败的 store；第一版不计入 GC 自身迁移产生的写放大回馈（开放问题 §9）。

**periodic（周期触发，对照/机制验证）**

每 `gc_interval_sec` 秒触发一次 GC；`gc_phase_offset` 用于多个 domain 错开起始相位，
避免所有 domain 在同一仿真时刻同时 GC。该模式不依赖写量，用于：

- 短 trace 的确定性机制验证（确保 GC 与目标 load 重叠）；
- 无实测时扫描"GC 频率"这一独立维度的敏感性。

**off（对照）**

`gc_trigger_mode="off"` 等价于 `enable_ssd_gc=False` 的对照语义，可在矩阵中显式使用。

### 5.4 stall 模型

**structured_jitter（默认，可解释）**

```text
valid_bytes = ssd_capacity_bytes * (gc_valid_ratio if gc_valid_ratio > 0 else 1 - u)
stall_ms = gc_fixed_overhead_ms + valid_bytes / gc_copy_bandwidth_bytes_per_ms
stall_ms *= lognormal_jitter(mu=gc_lognormal_mu, sigma=gc_lognormal_sigma)
```

结构化部分让 stall 随容量/超配/拷贝带宽缩放，jitter 部分吸收无法实测的尾部不确定性。

**lognormal（黑盒模式）**

```text
stall_ms ~ lognormal(mu, sigma)   # 直接抽样，mu/sigma 为 log-space ms
```

抽样时机：**fire 时同步抽样**。RNG 消费顺序 = DES 写完成事件顺序 = fire 顺序，保证确定性。

### 5.5 服务模型

**degraded_bandwidth（默认）**

GC 期间 SSD 仍服务 I/O，但有效带宽降为 `r × 名义带宽`：

```text
服务后时长 = base_duration_ms / r
```

- 与现有 `TransferBandwidthLedger` 叠加：GC 降速之外，并发共享仍然生效
  （有效带宽 = 名义 × efficiency × r / 并发数）；
- 跨 GC 边界的传输不需要拆分：进入时按 `base / r` 计算，天然可能延伸出 GC 窗口；
- `reads_first` 下 load 比 store 优先获得降速后的带宽（store 可 defer，见下）。

**full_block（极值档）**

GC 期间 SSD 完全不服务 KV I/O：

- 到达的传输入队（按 `reads_first` 优先级 + FIFO 序）；
- GCEnd 释放：`end_time = max(emit_at, gc_end) + 全带宽时长`；
- 排队期间不占 `TransferBandwidthLedger` 槽位（媒体被 GC 占用）；
- 释放时不再重新 begin；End 记账中的 `ledger.end` 由 `TransferBandwidthLedger`
  的 non-negative guard 兜底为空操作，记账闭环。

**store defer 语义**

store 是后台异步流量。GC 期间（尤其 `reads_first` 下）store 允许"延后"，即排队/降速不阻塞任何
请求本身；但 store 完成延迟会通过现有 `on_multi_level_cache_store_complete -> ReplicaScheduleEvent`
间接延迟等待该 block 的 `HIT_PENDING` 请求。此行为必须在文档与指标中明示（store defer 占比）。

### 5.6 事件设计

新增 `frontier/events/ssd_gc_events.py`：

- `SSDGcStartEvent`：GC 窗口开启标记。载荷：`domain_id`、`replica_id`、`dp_id`、`cluster_type`、
  `gc_free_at`、`io_queue_depth_at_start`、`write_counter_at_fire`；
- `SSDGcEndEvent`：载荷：`domain_id`、`stall_ms`、`io_queue_depth_at_start`、`write_counter_at_fire`、
  `chained`。`handle_event` 顺序（确定性）：
  1. `ssd_gc_state.on_gc_end(now)`：释放队列（构造各 End 事件）-> 翻转 idle -> 探测链式 fire；
  2. 记录 GC metrics/trace span；
  3. 返回 `释放的 End 事件 + 可能的链式 [GCStart, GCEnd]`。

`EventType` 新增两个枚举值（现有 26-30 已占用，取下一个空闲值），并导出到 `frontier/events/__init__.py`。

### 5.7 接入点与事件修改

**1. `KVCacheLoadStartEvent.handle_event`（segment == `ssd_to_cpu`）**

- 先保持现有动作：metrics start 记录、`on_multi_level_cache_load_segment_start`（tier 状态置 LOADING）；
- 经 scheduler 找到 domain 的 `SsdGcState`（与 `KVCacheLoadEndEvent` 获取 replica scheduler 的模式一致）；
- `plan_io(direction="read", emit_at=self.time, duration_ms=self._transfer_time_ms, build_end=...)`：
  - NORMAL：照旧返回 `[KVCacheLoadEndEvent(time + duration)]`；
  - full_block 入队：`ledger.end("ssd_read")`（释放槽位），返回 `[]`；
  - degraded：构造带新 duration 的 End 事件返回。
- `build_end` 闭包捕获 End 事件全部载荷（replica/dp/cluster/tier/segment/hashes/size/request_ids/
  domain/layer_id/num_layers），释放时构造 `KVCacheLoadEndEvent(end_time)`；
- 带宽槽位：full_block 排队时立即 `ledger.end(link)` 释放槽位（媒体被 GC 占用），
  释放时不再重新 begin，End 记账的 `ledger.end` 为 no-op 保护。

**2. `KVCacheStoreStartEvent.handle_event`（tier == SSD）**

- 同样经 `plan_io(direction="write", ...)`；store 在 `reads_first` 下可 defer；
- 排队时同样释放 `ssd_write` 槽位，释放时不重新 begin（与 load 一致）。

**3. `KVCacheStoreEndEvent.handle_event`（tier == SSD）**

- 在 `complete_store` 与 `ledger.end` 之后调用
  `ssd_gc_state.on_ssd_write_completed(now=self.time, bytes=sum(size))`；
- 返回的事件追加到 handler 返回值（触发 GC 时返回 `[ReplicaScheduleEvent, GCStartEvent, GCEndEvent]`
  或按现有返回结构组合）。

**4. 初始化（scheduler，约 `_tier_bandwidth_ledgers` 创建处）**

- 每个 domain 创建 `SsdGcState`，与 ledger 同生命周期；
- RNG 种子：`gc_random_seed` 显式值时用 `default_rng(seed + domain_id)`；None 时从全局 seed 派生
  （参考 `moe_routing_seed` 模式），保证跨域独立、同配置可复现。

**5. scheduler 事件生成调用点不改**

`take_pending_multi_level_store_events`、`take_pending_multi_level_load_events`、
`take_pending_layerwise_load_events` 的预测 duration 仍按现状计算并随事件传递；
GC 只影响事件 **handle 时**的完成时间决策。

### 5.8 交互语义

| 交互对象 | 语义 |
| --- | --- |
| layerwise | 每层 `ssd_to_cpu` 事件独立走 `plan_io`；GC 等待计入该层实际 duration，prefill 计算门控不变，流水线无法掩盖排队 |
| `HIT_PENDING` | store 完成延迟会延迟等待该 block 的请求；是模型行为，需在文档明示 |
| `TransferBandwidthLedger` | degraded 模式与并发共享叠加；full_block 排队期间不占槽位、释放时不重新占用 |
| cache domain | 每个 domain 独立 GC 状态与 RNG；`session_hash` 映射下不同 domain 相位错开 |
| `enable_async_load=False` | 校验拒绝 `enable_ssd_gc=True`（GC 仅作用于事件驱动路径） |
| CPU tier | 不建模（CPU 无 GC）；`cpu_to_gpu` 段不经过 `SsdGcState` |
| SSD-only（CPU 容量 0） | LMCache 语义：SSD→CPU 段经 transient host staging，不保留持久 CPU 副本；`on_ssd_to_cpu_complete` 直接返回 ok，`cpu_to_gpu` 段照常执行 |

### 5.9 确定性

- per-domain RNG 在构造时播种，stall 在 fire 时同步抽样；
- fire 顺序 = DES 写完成事件顺序（write_volume）或仿真时钟（periodic），天然确定；
- 同 seed：位级可复现；不同 seed：只改变 stall 抽样值，不改变 fire 次数与时刻（write_volume 模式）；
- 队列释放顺序确定：按 `(priority, seq)` 稳定排序，不依赖 Python set/hash 顺序；
- 链式 fire 的 RNG 消费顺序 = fire 顺序，与单次 fire 一致。

### 5.10 指标与可观测性

**系统级（`MetricsStore` 新增）**

| 指标 | 含义 |
| --- | --- |
| `ssd_gc_count` | GC 次数（含链式） |
| `ssd_gc_stall_total_ms` / `ssd_gc_stall_p50/p99` | stall 累计与分位数（用现有 ddsketch 机制） |
| `ssd_io_queue_depth_peak` | 峰值队列深度（full_block） |
| `ssd_gc_blocked_io_count` | 被 GC 延迟的传输数（load/store 分列） |
| `ssd_store_defer_count` | GC 期间延后的 store 数 |
| `ssd_gc_extra_load_ms` / `ssd_gc_extra_store_ms` | GC 造成的额外等待累计（actual - planned） |

**请求级**

- `multi_level_cache_gc_wait_ms`：本次请求因 GC 产生的额外等待（load/store 分列）；
- 现有 `multi_level_cache_load_time` 语义不变（End 事件携带真实 duration，天然包含 GC 等待）。

**trace/span**

- `SSD_GC` span：新增 `kind="GC"` 的完整 span（Perfetto "X" 事件），属性含 stall、queue depth、
  write counter、chained、trigger/service 信息；
- `kv_cache_load` / `kv_cache_store` span：GC 影响的传输必须用**真实完成时间**记录
  （ts 不变、`dur_ms` = 实际传输 + GC 等待），并附加 `planned_dur_ms`、`gc_wait_ms`、`gc_blocked`；
  原因：现有 layerwise invariant R16 用 span 的 `end_ms` 判断"load 层必须在 compute 层之前完成"，
  若 span 保持计划时长，GC 等待会使该 invariant 假失败；
- 系统级 `load_time_ms` / `store_time_ms` 以真实时长为准（end 事件携带），start 仅保留计划值；
- 结构化 trace check 新增 invariant 见 §5.11（r20-r24）。

### 5.11 trace 记录格式与示例

结构化 trace 文件（`frontier_trace.jsonl`）由三类记录组成：

- `meta`：运行元信息（第一行）；
- `event`：每个 DES 事件一条，由 simulator 事件循环自动记录（`simulator.py` 的
  `_run_sequential`），含 `producer_event_id` / `produced_event_ids` 因果边与
  `attrs=event.to_dict()`；
- `span`：由 `MetricsStore` 显式记录的有时长区间（request/stage/op/transfer）。

GC 在三个层面体现：

**1. event 记录（自动，无需额外代码）**

`SSDGcStartEvent` / `SSDGcEndEvent` 一旦被处理即自动写入；被 GC 延迟释放的
`KVCacheLoadEndEvent` / `KVCacheStoreEndEvent` 以**真实完成时间**出现，且因果边完整
（GCEnd 是它们的 producer；store End 是 GCStart 的 producer）：

```json
{"type":"event","event":{"event_id":412,"time":10.0,"event_type":"SSDGcStartEvent","producer_event_id":410,"produced_event_ids":[413],"handle_duration_ms":0.012,"attrs":{"time":10.0,"event_type":"SSDGcStartEvent","replica_id":0,"dp_id":0,"cluster_type":"MONOLITHIC","domain_id":0,"gc_end_time":10.14,"stall_ms":140.0,"io_queue_depth_at_start":2,"write_counter_at_fire":12345678,"chained":false}}}
```

```json
{"type":"event","event":{"event_id":413,"time":10.14,"event_type":"SSDGcEndEvent","producer_event_id":412,"produced_event_ids":[415,416,417],"handle_duration_ms":0.02,"attrs":{"time":10.14,"event_type":"SSDGcEndEvent","replica_id":0,"dp_id":0,"cluster_type":"MONOLITHIC","domain_id":0,"stall_ms":140.0,"io_queue_depth_at_start":2,"write_counter_at_fire":12345678,"chained":false}}}
```

**2. span 记录（显式新增/修改）**

- `SSD_GC` span：`kind="GC"`，span_id 规则 `gc:{cluster}:{replica_id}:{domain_id}:{seq}`；
  ts = GC 开始时刻、`dur_ms` = stall；在 GCEnd 处理时一次性记录；
- 传输 span（`kv_cache_load` / `kv_cache_store`）：GC 影响的传输用真实完成时间，
  attrs 增加 `planned_dur_ms`、`gc_wait_ms`、`gc_blocked`；
- REQUEST span attrs 增加 `gc_wait_ms` / `gc_load_wait_ms` / `gc_store_wait_ms`。

```json
{"type":"span","span":{"span_id":"gc:MONOLITHIC:0:0:1","kind":"GC","name":"ssd_gc","ts":10.0,"dur_ms":140.0,"cluster":"MONOLITHIC","replica_id":0,"attrs":{"domain_id":0,"stall_ms":140.0,"gc_trigger_mode":"write_volume","gc_service_policy":"full_block","gc_degraded_bandwidth_ratio":0.0,"write_counter_at_fire":12345678,"io_queue_depth_at_start":2,"chained":false,"gc_threshold_bytes":1048576000}}}
```

```json
{"type":"span","span":{"span_id":"transfer:MONOLITHIC:7:42","kind":"TRANSFER","name":"kv_cache_load","ts":10.0,"dur_ms":152.147,"cluster":"MONOLITHIC","replica_id":0,"layer_id":5,"request_ids":["3"],"attrs":{"tier":"ssd","segment":"ssd_to_cpu","direction":"load","blocks":2,"bytes":262144,"transfer_time_ms":152.147,"planned_dur_ms":12.147,"gc_wait_ms":140.0,"gc_blocked":true,"domain_id":0,"num_layers":32}}}
```

**3. 导出、查询与 diff**

- Perfetto（`python -m frontier.trace export <run_dir> --format perfetto`，
  用 ui.perfetto.dev 打开）：

| trace 记录 | Perfetto 呈现 |
| --- | --- |
| `SSD_GC` span（kind=GC） | "X" 完整事件：name=`ssd_gc`、cat=`gc`、pid=replica_id、tid=domain_id（需小改 exporter；不改时 tid 落到 0，仍在 replica lane 可见） |
| `SSDGcStartEvent` / `SSDGcEndEvent` | instant 标记（ph=`i`, s=`t`）出现在 DES Events pid=1000，args 含 stall/queue/write counter |
| 被延迟的 `kv_cache_load` / `kv_cache_store` span | "X" 事件，真实 dur（含 GC 等待），视觉上压过 `SSD_GC` 窗口 |
| REQUEST span | b/e 区间，attrs 中 `gc_wait_ms` 可直接查看 |

- CSV：spans.csv 新增 `kind=GC` 行，额外字段进 `attrs_json`（无需改列）；
- SQLite query 示例：

```bash
python -m frontier.trace query <run_dir> \
  "SELECT span_id, ts_ms, dur_ms, json_extract(attrs_json,'$.stall_ms') AS stall
   FROM spans WHERE kind='GC'"
python -m frontier.trace query <run_dir> \
  "SELECT request_id, json_extract(attrs_json,'$.gc_wait_ms') AS gc_wait
   FROM spans WHERE kind='REQUEST' AND json_extract(attrs_json,'$.gc_wait_ms') > 0"
```

- diff：`python -m frontier.trace diff <gc_off_dir> <gc_on_dir>` 直接展示新增的 GC
  event/span 与请求级 TTFT 差异。

**4. trace check 新增 invariant（r20-r24）**

| 规则 | 内容 |
| --- | --- |
| r20 | `SSDGcStartEvent` 数 == `SSDGcEndEvent` 数 == `kind=GC` span 数 |
| r21 | 每个 GC span 必须有 `stall_ms`、`domain_id` 且 `ts >= 0`、`dur_ms >= 0` |
| r22 | `gc_blocked=true` 的传输 span `end_ms` 不得早于其所在 GC span 的 `end_ms`（full_block 模式，按 replica+domain 关联） |
| r23 | REQUEST span 的 `gc_wait_ms` 等于其关联 TRANSFER span `gc_wait_ms` 之和（容差内） |
| r24 | system_metrics 报告 GC 次数为 0 时，GC event/span 数必须为 0（回归门） |

## 6. 理论模型与参数建议（无实测约束）

### 6.1 触发频率

理论锚点：写放大与超配的关系 `WA ≈ 1/(1-u)`（u 为用户空间占用比例，经典近似，见 §11 参考）。
主机写触发间隔近似为：

```text
GC_host_write_interval ≈ overprovisioning_bytes × WA
```

参数扫描建议按 `u ∈ {0.7, 0.8, 0.9}` 三档（对应 WA ≈ 3.3 / 5.0 / 10.0），
或直接以 `gc_trigger_write_gb` 三档扫描。注意：大容量盘在短仿真中写不到物理容量级阈值，
`gc_trigger_write_gb` 覆盖是机制验证的必要入口。

### 6.2 stall 分布

结构化缺省：

```text
valid 比例 ≈ 1 - u（或 gc_valid_ratio 三档 0.2 / 0.5 / 0.8）
stall ≈ valid_bytes / gc_copy_bw + fixed_overhead
```

随机 jitter 缺省（文献量级）：lognormal `mu=ln(5)`、`sigma=1.0`，
对应 p50 ≈ 5ms、p99 ≈ `exp(ln5 + 2.33×1.0)` ≈ 52ms，尾到几十 ms；
持续写压场景（FAST'21 等实测）可出现 >100ms 尖峰，因此 sigma 扫描 `{0.5, 1.0, 1.5}`。

### 6.3 服务形态

- `degraded_bandwidth`：`r ∈ {0.3, 0.5, 0.8}`；
- `full_block`：极值对照（最坏排队）；
- 真实设备通常介于两者之间（后台增量 GC + QoS），因此两档都保留并分别报告。

### 6.4 三档假设表（默认扫描矩阵）

| 参数 | low | base | high |
| --- | --- | --- | --- |
| 用户空间占用 `u` | 0.7 | 0.8 | 0.9 |
| 写放大 `WA` | ~3.3 | 5.0 | 10.0 |
| GC 拷贝带宽（GB/s） | 4.0 | 2.0 | 1.0 |
| valid 比例 `1-u` | 0.3 | 0.2 | 0.1 |
| jitter sigma | 0.5 | 1.0 | 1.5 |
| 降速比 `r` | 0.8 | 0.5 | 0.3 |

每档配合 `periodic` 触发做频率独立扫描；最终结论报告趋势与敏感性，不取单点外推。

### 6.5 结论边界

- **标定状态标记（TODO(calibration)）**：当前全部 GC 参数为理论假设；用户确认需要真实
  使用本功能时，再指定目标硬件与实测数据源（fio 预条件化、延迟分位数、GC 频率），
  替换 `gc_*` 参数并重跑正式矩阵，结论升级为标定级。在此之前所有实验输出保持
  theory-only 标注。
- 未标定前，所有输出为 **theory-only**：机制验证 + 相对趋势（GC on/off、参数单调性、layerwise 掩盖率）；
- 禁止将 TTFT p999 等尾部数字表述为目标硬件预测；
- 获得实测（fio 预条件化 + 延迟 trace）后，替换 `gc_*` 参数并重跑正式矩阵，结论升级为标定级。

### 6.6 理论建模调研与成熟方案（无实测数据的支撑体系）

调研结论：**理论模式可以运行（当前实现即 theory-only 模式），且"无实测如何推导参数"
有成熟的三层理论体系与现成工具链支撑**，可以把手填 `gc_*` 参数升级为"少量设备参数 →
自动推导 → 三档敏感性"的可审计流程。

**第一层：GC 触发频率（写放大闭式模型）**

- 写放大与超配的关系是 SSD 领域最成熟的理论结果之一：
  - Hu et al. 的概率写放大模型（SYSTOR 2009，[ACM](https://dl.acm.org/doi/epdf/10.1145/1534530.1534544)）；
  - Dayan / Bouganim / Bonnet 的闭式解（[Modelling and Managing SSD Write-amplification, arXiv 1504.00229](https://ar5iv.labs.arxiv.org/html/1504.00229)）：
    均匀随机写下 `WA ≈ 1/(1-u)`（u 为用户空间占用比例），并给出 hot/cold 分区的改进；
  - Bux & Iliadis 的 trim 模型（[IEEE 2017](https://ieeexplore.ieee.org/document/7897086)）。
- 本项目已实现 `threshold = OP_bytes × WA`（`WA = 1/(1-u)` 或用户覆盖），与上述闭式模型一致；
  后续可加"顺序写/随机写占比"修正（KV store 近似大块顺序写，WA 更接近 1）。

**第二层：单次 GC stall（结构化 + 分布）**

- 结构化：`stall ≈ valid_bytes / gc_copy_bw + overhead`（本项目已实现），
  valid 比例 ≈ `1-u`，与 GC 拷贝活页的物理过程一致；
- 尾部分布的量级有公开测量依据：FAST'17 TTFlash（GC 尾延迟随写负载 DWPD 变化，
  [USENIX](https://www.usenix.org/sites/default/files/fast17_full_proceedings_interior.pdf)）、
  FAST'21 Jiang et al.（持续写压下 GC 使 I/O 超 100ms，
  [PDF](https://www.usenix.net/system/files/fast21-jiang.pdf)）；
- lognormal 拟合是常见做法（本项目默认 mu=ln5、sigma=1.0 即来自此类文献量级）；
  也可选 Pareto/Weibull 做尾厚度敏感性。

**第三层：排队/服务放大（队列论）**

- GC 对业务 I/O 的干扰可用 M/G/1 + server-vacation 建模：
  - IBM 的 flash GC 排队分析（[RZ3801](https://dominoweb.draco.res.ibm.com/reports/RZ3801.pdf)）；
  - 大规模 SSD 存储系统的随机建模（[arXiv 1303.4816](https://ar5iv.labs.arxiv.org/html/1303.4816)）；
  - Silicon Motion 的 QoS 排队模型（[FMS 2023](https://www.siliconmotion.com/events/2023FMS/downloads/20230810_SSDS-304-1_Guanying-Wu.pdf)）。
- 本项目 `full_block` = vacation 的极端（窗口内完全阻塞）、`degraded_bandwidth` = 降速服务，
  两者正好覆盖该理论的两个典型假设；可选增加"队列长度/等待时间"的解析校验。

**现成仿真工具链（无硬件也能产生参数表）**

- [MQSim](https://www.usenix.org/system/files/conference/fast18/fast18-tavakkol.pdf)（FAST'18）：
  FTL 全仿真（地址翻译、GC、wear-leveling、事务调度），可输出 GC 频率与延迟分布；
- SimpleSSD、SSDsim、FEMU（FAST'18）等同级工具；
- EagleTree（写放大论文使用的开源仿真器，[GitHub](https://github.com/ClydeProjects/EagleTree)）。
- 用途：离线跑典型负载，生成"GC 间隔 × stall 分布"参数表，作为 Frontier `gc_*`
  参数的**理论标定来源**（仍是仿真，但比手填系统化得多）。

**KV offload 领域现状**

- LMCache / vLLM / Dynamo 的 KV offload 均使用实测延迟分位数，未建模 SSD GC；
  本项目在仿真器中显式建模 GC 长尾属于填补空白，theory 模式有独立价值。

**建议落地的 theory 模式（后续实现）**

- 新增 `gc_parameter_source: "explicit" | "theory"`（默认 `explicit` 保持现状）：
  - 输入：SSD 容量、OP 比例、写放大（或自动 `WA=1/(1-u)`）、GC 拷贝带宽、
    填充率档位（low/base/high）；
  - 自动推导：触发阈值 = `OP_bytes × WA`；stall = `valid_bytes / copy_bw + overhead`
    × lognormal jitter（按文献三档）；服务模式默认 degraded；
  - 每次运行把输入假设与推导中间量写入 metrics（理论参数审计报告），输出仍标注 theory-only；
- 可选对接：`scripts/calibrate_ssd_gc_theory.py` 调用 MQSim/SimpleSSD 离线生成参数表，
  再喂给 Frontier（"半理论"标定路径）。

### 6.7 结合项目现状评估：可行的理论仿真方式（推荐方案）

#### 6.7.1 输入约束盘点

当前项目对 SSD 只有以下确定信息，无任何实测数据：

- 每 cache domain 的容量：`ssd_capacity_gb`（实际按 block 粒度折算为
  `capacity_bytes = num_ssd_blocks × bytes_per_block`）；
- 理论峰值带宽：`gpu_to_ssd_bandwidth_gbps` / `cpu_to_ssd_bandwidth_gbps`
  （默认 7.0 Gbps），经 `bandwidth_efficiency`（默认 0.8）折算为有效带宽；
- 超配比例 `overprovisioning_ratio`（默认 0.2）与可选 `write_amplification` 覆盖。

已有且验证过的机制：事件驱动 DES + `SsdGcState` 状态机 + metrics/trace/check
全链路。结论：**在"只有理论峰值带宽和容量"约束下，理论仿真可以成立，且不需要
引入外部 FTL 仿真器**；关键是让所有 `gc_*` 参数由同一套闭式理论自洽推导，并把
不可推导的不确定性收敛到少数几个三档假设上。

#### 6.7.2 现状默认值的不自洽点（理论模式必须先修正）

现有 `structured_jitter` 用**整盘**有效页做单次 pass 拷贝量：

```text
valid_bytes = capacity × (1 - u)
stall = valid_bytes / copy_bw
```

而 WA 理论要求的是**触发间隔内的增量拷贝量**：

```text
每次主机写 1 字节 → GC 拷贝 (WA - 1) 字节（稳态、均匀失效）
单次 pass 拷贝量 B_gc = (WA - 1) × 触发间隔主机写 T
```

两者尺度不一致，举例（P = 8 GiB，OP = 0.2 → u = 0.8，WA = 5）：

- 现有阈值 `T = OP×P×WA = 8 GiB`，理论对应 pass 拷贝量 `(WA-1)×T = 32 GiB`，
  超过整盘容量，说明"单次 pass"语义下阈值取值不合理；
- 现有 structured 默认只拷贝 `capacity×(1-u) = 1.6 GiB`，按 `gc_copy_bandwidth_gbps=2`
  折算 stall ≈ 6.4 s，远超文献长尾量级（几十~上百 ms），且短仿真内 8 GiB 阈值
  几乎不会触发（所以示例必须用 `periodic` + 手动 stall 做机制验证）。

修正原则：**T、B_gc、stall 三者必须满足同一守恒方程**：

```text
B_gc = (WA - 1) × T          # 拷贝量守恒
stall = B_gc / copy_bw        # 时长由拷贝量与拷贝带宽决定
```

#### 6.7.3 推荐方案：theory 参数推导层（`gc_parameter_source="theory"`）

在现有 DES 外部加一层**纯函数参数推导**：输入 `{P, B_peak, efficiency, u}` +
少量假设档位，输出全部 `gc_*` 参数；`SsdGcState`、事件、指标、trace 机制不动。

推导链：

```text
WA = write_amplification if > 0 else 1 / (1 - u)     # u = 缓存区填充率（有效数据/容量）
B_eff = B_peak × bandwidth_efficiency                # 理论峰值 → 有效带宽
copy_bw = B_eff × c                                  # c = GC 内部拷贝带宽占比
B_gc   = 单次 pass 拷贝预算（三档，如 16 / 64 / 256 MiB）
T      = B_gc / (WA - 1)                             # write_volume 触发阈值（主机写）
stall_base = B_gc / copy_bw                          # 结构化基值
r      = max(1 - c, r_min)                           # degraded 服务降速比，与 c 联动
stall ~ lognormal(ln(stall_base), sigma)             # jitter 只表达尾部不确定性
```

三档假设（low / base / high）：

| 假设 | low | base | high | 含义 |
| --- | --- | --- | --- | --- |
| 填充率 u | 0.7 | 0.8 | 0.9 | 缓存区有效数据占比（WA ≈ 3.3/5/10） |
| GC 带宽占比 c | 0.2 | 0.35 | 0.5 | 活跃期 GC 占用设备带宽比例 |
| 单次 pass 预算 B_gc | 16 MiB | 64 MiB | 256 MiB | 后台/前台 GC 粒度 |
| jitter sigma | 0.5 | 1.0 | 1.5 | 尾部厚度（文献档） |

推导示例（P = 1 TiB，B_eff = 0.7 GB/s，base 档 c = 0.35、B_gc = 64 MiB、u = 0.8）：

```text
WA = 5, copy_bw ≈ 0.245 GB/s, T ≈ 16 MiB,
stall_base ≈ 273 ms, r ≈ 0.65
```

GC 频率由仿真中的 store 量自然产生（`write_volume` 每累计 T 触发一次），且
**全局守恒可审计**：`sum(stall) × copy_bw ≈ (WA-1) × store_bytes`（±jitter），
持续写压下的有效写吞吐上限 ≈ `B_eff / WA`。上述量级落入文献长尾范围，且与
容量、带宽、写放大完全自洽。

一致性审计（写入 metrics，随每次运行输出）：

- `copy_bw < B_eff`（推导保证，仍显式断言）；
- `gc_count ≈ store_bytes / T`（write_volume 模式）；
- GC 总拷贝量守恒（见上）；`r = max(1-c, r_min)` 与 `gc_service_policy` 一致；
- 输出固定携带 theory-only 标注 + 假设档位 + 推导中间量，禁止绝对尾值外推。

#### 6.7.4 候选方案横向评估

| 方案 | 当前数据下可行性 | 优点 | 局限 | 结论 |
| --- | --- | --- | --- | --- |
| A. 现状手动参数 DES（periodic + 手动 stall） | 可运行 | 机制验证清晰、回归稳定 | 参数与容量/带宽解耦，内部不自洽（§6.7.2），不可外推 | 保留作机制验证与回归 |
| **B. theory 推导 DES（推荐）** | **高，可直接落地** | 自洽、可审计、复用已验证的事件/metrics/trace 链路，无新依赖，确定性 | sigma/粒度等仍为假设，结论限定 theory-only | **本次推荐** |
| C. M/G/1 + server-vacation 解析叠加 | 可运行（独立脚本） | 可给平均时延/排队放大的闭式交叉验证 | 无 per-request TTFT、无 trace、无法表达 layerwise 重叠 | 作为验证工具，不替代 B |
| D. MQSim / SimpleSSD / EagleTree 离线 FTL 仿真 | 低（缺设备内部参数与负载 trace） | 物理细节最全 | 需要通道/plane/GC 策略等内部参数，工具链重 | 未来"半理论"标定来源（§6.6） |
| E. 进程内 mini-FTL（segment 回收模型） | 中（B 之后） | segment 粒度离散、GC 写回馈、u 可由仿真内生 | 中等实现成本 | B 验证有效后的 v2 |

#### 6.7.5 结论

在"只有理论峰值带宽和容量"约束下，最可行的是 **B：WA 闭式模型 + 设备级守恒
推导全部 GC 参数**。它把不可实测的不确定性收敛到 3~4 个三档假设（u、c、B_gc、
sigma）并做敏感性报告，同时保留 DES 的 per-request TTFT 与 Perfetto 可观测性；
C 作为解析交叉验证，D 作为未来标定来源，E 作为后续升级路径。`explicit` 与
`theory` 两模式共存：获得实测后只切换参数来源并替换数值即可，机制代码不变。

#### 6.7.6 结合 KV cache 实际场景的适用性修正（触发语义与 WA 取值）

**触发与否的实证**：GC 写量计数器只累计真正完成的 SSD store。以当前示例
（`dense_ssd_gc_prefix_caching_gc_off`）为证：整场 3 请求仅
`store_bytes = 1024` B（`ssd_store_count = 2`），而 theory 推导的
`write_volume` 阈值 T 至少为几 MiB（base 档 16 MiB）——**该负载下
write_volume 永远不会触发 GC**。因此"会不会触发"完全取决于
`累计 store 量 vs T`：短小负载不触发是诚实结果，而不是缺陷；审计输出必须
显式给出 `expected_gc_count = store_bytes / T`，让用户知道未触发是负载不足
还是参数档位问题。

**KV cache 负载与经典随机覆盖模型的差异**：

- KV store 是**追加/顺序写主导**：block 写一次、被读多次、LRU 淘汰后逻辑槽位
  被覆盖（物理页失效累积）。低占用 + 低 churn 时 WA → 1；只有缓存区接近满且
  持续换入换出时 WA 才接近 `1/(1-u)`。无条件取 `WA = 1/(1-u)` 会系统性高估
  GC 频率与拷贝量。
- 真实 FTL 的 GC 触发是**空闲空间/水位驱动**，不是字节数驱动：缓存区只有少量
  数据时物理上几乎不需要前台 GC。纯 `write_volume` 在低占用时也会"按字节
  强行触发"，与物理不符。
- 仿真器已实时跟踪 SSD 占用：`TieredCacheManager.usage(SSD) =
  ssd_used_blocks / ssd_capacity_blocks`，可直接作为水位触发输入，无需新状态。

**修正后的推荐配置（theory v1.1）**：

1. 新增 `occupancy` 触发语义（KV serving 场景默认）：

   ```text
   占用率 u(t) = TieredCacheManager.usage(SSD)
   u(t) >= u_high 时触发 GC，持续到 u(t) <= u_low（高低水位回差）
   B_gc = (u_high - u_low) × capacity_bytes
   stall = B_gc / copy_bw（+ jitter）
   ```

   水位即理论档位（u_high ∈ {0.7, 0.8, 0.9}），与物理触发机制一致，且保证
   缓存接近满时必然触发、低占用时自然不触发。
2. `write_volume` 保留作工作量敏感性，但 WA 取三档敏感性
   `{1.0, 1.5, 1/(1-u)}`（顺序追加 → 满盘 churn 最坏），不再把 `1/(1-u)`
   作为唯一默认。
3. 审计输出增加：`expected_gc_count`（write_volume）或水位轨迹
   （occupancy）、`observed_store_bytes`、未触发原因分类
   （负载不足 / 未达水位 / 参数档位过高）。
4. `periodic` 仅保留为机制验证入口（确定性重叠 fixture 仍依赖它）。

**适用性结论**：推荐的 DES + theory 推导结构对项目目的（观测 TTFT/整体服务
性能受 GC 长尾影响）**适用**，但默认触发语义应从"纯 write_volume +
`WA=1/(1-u)`"修正为 **occupancy 水位触发 + WA 低档（append 型）**，
`write_volume + WA=1/(1-u)` 保留为最坏情况敏感性档。短小示例（如 3 请求
1 KB store）在任何物理合理配置下都不会触发 GC；需要演示/验证 GC 行为时，
应使用小容量 SSD + 高填充负载、显式调低水位/阈值（审计标注为假设），或
`periodic` 机制验证，三者的输出边界必须在报告中区分。

## 7. 路径规划

### M0：配置 + 状态机（无事件）

交付：

- `AnalyticalMultiLevelCacheConfig` 新增字段与校验；
- `frontier/kv_cache_transfer/ssd_gc_state.py`：触发、stall 抽样、队列、释放计算的纯逻辑；
- `tests/unit/test_ssd_gc_state.py`：状态机单测。

验收：

- `enable_ssd_gc=False` 下现有测试全部通过；
- 单测覆盖阈值触发、busy 互斥、链式 fire、队列释放公式、分布抽样、确定性。

### M1：事件与接入

交付：

- `SSDGcStartEvent` / `SSDGcEndEvent` + `EventType` 注册；
- `KVCacheLoadStartEvent` / `KVCacheStoreStartEvent` 的 `plan_io` 接入；
- `KVCacheStoreEndEvent` 写量累计；
- `MetricsStore` 扩展与 trace span 补差。

验收：

- 端到端因果链成立：确定性注入 GC 窗口与 load 重叠 -> TTFT 增加 ≈ gc_wait；
- layerwise 掩不掉 GC 等待（集成测试断言）；
- `python -m frontier.trace check` 通过；Perfetto 可见 `SSD_GC` span；
- `enable_ssd_gc=False` 输出与基线一致。

### M2：服务模型增强

交付：

- `degraded_bandwidth` 完整实现（含跨边界语义）；
- `reads_first` 优先级、store defer；
- `periodic` 触发 + 多 domain 相位错开；
- `gc_max_consecutive_passes` 防御。

验收：

- 各策略单测 + 集成测试；degraded 与 full_block 行为差异可解释；
- 多 domain 场景下 GC 相位互不重叠（或按配置重叠）。

### M3：示例与实验

交付：

- 示例脚本：`dense_layerwise_prefix_caching.sh` 增加 `SSD_GC` 开关参数（或新增独立脚本）；
- GC fixture trace（确保 load 与 GC 窗口可确定性重叠）；
- `scripts/sweep_ssd_gc.py`：三档参数 + GC on/off × layerwise on/off 矩阵；
- 本文档配套实验说明与 theory-only 结论模板。

验收：

- 矩阵全部跑通；指标齐全（TTFT p50/p95/p99、gc_wait、queue depth、store defer）；
- 结果输出自带 theory-only 标注；回归门全绿。

### M4：theory 参数推导模式（已实现）

独立详细设计、实现与验证见
[`ssd-gc-theory-mode-design.md`](./ssd-gc-theory-mode-design.md)。

交付：

- `gc_parameter_source: "explicit" | "theory"`（默认 `explicit`，行为不变）；
- `SsdGcState` 增加 `derive_theory_parameters` 纯函数 + 一致性审计（守恒断言）；
- 新增 `occupancy` 触发语义（高低水位，基于 `TieredCacheManager.usage(SSD)`）；
- `write_volume` 的 WA 三档敏感性 `{1.0, 1.5, 1/(1-u)}`；
- metrics/trace 输出推导中间量与假设档位；
- 单测：推导正确性、守恒校验、三档敏感性；
- 示例脚本支持 `GC_PARAMETER_SOURCE=theory`。

验收：

- `explicit` 模式全量回归（字节级不变）；
- `theory` 模式下 GC 次数与 stall 符合推导，守恒审计成立；
- occupancy 模式：低占用不触发、跨水位必触发，B_gc 与水位差一致；
- Perfetto 可见 GC span 且 TTFT 影响与理论区间一致；
- 输出固定带 theory-only 标注。

## 8. 验证方案

### 8.1 单元测试

| 类别 | 用例 |
| --- | --- |
| 分布 | lognormal 抽样 KS 检验（多 seed）；quantile p50/p99 与理论值对齐 |
| 触发 | 写量跨阈值 fire；busy 不重复 fire；GC 期间新增写量链式 fire；阈值滑动不死循环 |
| 服务 | full_block 入队/释放公式 `max(emit_at, gc_end) + duration`；degraded `base/r`；跨边界 |
| 优先级 | reads_first 下 load 先于 store 释放；FIFO 稳定序 |
| 确定性 | 同 seed 位级一致；不同 seed 仅 stall 值变化；fire 次数/时刻不变 |
| 配置 | 所有校验规则；非法组合报错 |
| 回归 | `enable_ssd_gc=False` 字节级一致 |

### 8.2 集成与端到端

- 复用 `examples/fixtures/prefix_cache_eviction_trace.csv`（强制 CPU/SSD 命中）+ layerwise 示例；
- `periodic` 或极低 `gc_trigger_write_gb` 确保 GC 与目标 load 确定性重叠；
- 断言：
  - `TTFT(gc on) - TTFT(gc off) ≈ gc_wait`（同 seed 对照）；
  - layerwise 开启时 GC 等待仍然进入 TTFT（不被掩盖）；
  - store 在 GC 期间延迟，`HIT_PENDING` 请求完成时间相应后移；
  - `enable_ssd_gc=False` 输出与基线一致；
- trace 验证：`python -m frontier.trace check <run_dir>` + `export --format perfetto` 检查 `SSD_GC` span。

### 8.3 实验矩阵

```text
GC:                 off / on
layerwise:          off / on
trigger mode:       write_volume / periodic
service policy:     degraded_bandwidth / full_block
参数档:             low / base / high（§6.4）
seed:               >= 3 个（matched seeds）
```

核心指标：TTFT / TPOT 的 p50/p95/p99、完成吞吐、`ssd_gc_blocked`、`ssd_io_queue_depth_peak`、
`ssd_store_defer_count`、layerwise 掩盖失败率（`gc_wait > 0` 的层/请求比例）。

统计：matched seeds 对比；样本充足时 bootstrap 95% CI；结论必须标注 theory-only。

### 8.4 回归门

1. 现有全部单元/集成测试（多级缓存 phase0-3c、layerwise M0-M6、trace）通过；
2. `enable_ssd_gc=False` 的示例输出与基线字节级一致；
3. 默认示例脚本（不带 GC 参数）行为不变；
4. `frontier.trace check` 新 invariant 全部通过。

## 9. 风险与开放问题

1. **无实测标定**：触发频率与 stall 分布只能假设区间，结论强度受限；获取实测前禁止外推硬件分位数。
2. **服务形态不确定**：`degraded_bandwidth` 与 `full_block` 哪个更接近目标盘未知；两档保留并分别报告。
3. **domain 聚合 vs 每物理盘**：第一版按 cache domain 聚合；多 SSD 条带、per-drive 错相需引入设备拓扑，
   作为后续扩展（架构上 `SsdGcState` 可替换为"多盘控制器"而不改事件接口）。
4. **store defer 的副作用**：GC 期间 store 延后可能导致 lower-tier 副本缺失、后续命中率下降；需监控
   `ssd_store_defer_count` 与命中率指标的交互。
5. **GC 写放大回馈**：GC 迁移有效页产生的额外写量是否计入写计数，第一版不计；若需要"GC 自我维持"
   场景，可在 `on_gc_end` 中按 `valid_bytes` 追加写量（开放）。
6. **EventType 编号**：新增事件需与现有枚举值（26-30 已占用）对齐，避免与 `PREFILL_LAYER_END` 冲突。
7. **metrics 补差复杂度**：GC 影响的传输需要"计划时长 + 真实时长"两套记账，避免统计口径漂移；
   实现时以 end 事件为准，start 仅保留计划 span。

## 10. 文件改动清单

新增：

```text
frontier/kv_cache_transfer/ssd_gc_state.py        # GC 状态机（核心）
frontier/events/ssd_gc_events.py                  # GCStartEvent / GCEndEvent
tests/unit/test_ssd_gc_state.py                   # 状态机单测
tests/unit/test_ssd_gc_events.py                  # 事件/排队/释放单测
tests/unit/test_ssd_gc_e2e.py                     # 端到端因果与回归
scripts/sweep_ssd_gc.py                           # 参数扫描
examples/fixtures/ssd_gc_overlap_trace.csv        # GC 确定性重叠 fixture
docs/roadmap/ssd-gc-long-tail-latency-design.md   # 本文档
examples/architecture/co-location/offline/dense_ssd_gc_prefix_caching.sh  # GC 示例
```

修改：

```text
frontier/config/multi_level_cache_config.py       # 新增字段 + 校验
frontier/config/config.py                         # 顶层约束（如需）
frontier/types/event_type.py                      # 新增事件枚举
frontier/events/__init__.py                       # 导出
frontier/events/kv_cache_load_start_event.py      # ssd_to_cpu 走 plan_io
frontier/events/kv_cache_store_start_event.py     # SSD store 走 plan_io
frontier/events/kv_cache_store_end_event.py       # 写量累计
frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py  # 仅初始化 SsdGcState（事件生成不改）
frontier/metrics/metrics_store.py                 # GC 指标 + 真实时延补差 + SSD_GC span
frontier/metrics/constants.py                     # 指标名
frontier/trace/check.py                           # GC invariant（如适用）
frontier/trace/schema.py                          # TRACE_SPAN_KINDS 增加 "GC"、span_id 规则
frontier/trace/export/perfetto.py                 # GC span 的 lane/分类（tid=domain_id, cat=gc）
frontier/trace/export/csv.py                      # 如需展开 gc_wait 列
examples/architecture/co-location/offline/dense_layerwise_prefix_caching.sh  # SSD_GC 开关参数
```

## 11. 参考

- 项目代码：`frontier/kv_cache_transfer/bandwidth_ledger.py`、`analytical_tier_transfer_predictor.py`、
  `frontier/kv_cache/tiered_cache_manager.py`、`frontier/events/kv_cache_load_start_event.py`、
  `frontier/events/kv_cache_store_start_event.py`、`vllm_v1_engine_replica_scheduler.py`
  （store 约 2100-2200 行、load/layerwise 约 2300-2760 行）；
- 项目文档：[multi-level-kv-cache-phase3a.md](./multi-level-kv-cache-phase3a.md)（带宽竞争）、
  [layerwise-kv-load-design.md](./layerwise-kv-load-design.md)（逐层流水线）；
- 写放大与超配：[Modelling and Managing SSD Write-amplification](https://ar5iv.labs.arxiv.org/html/1504.00229)
  （`WA ≈ 1/(1-u)` 近似）；
- GC stall 量级：FAST '13 相关 GC pause 测量（median 1-20ms、尾数十 ms）、
  [FAST '21 Jiang et al.](https://www.usenix.net/system/files/fast21-jiang.pdf)（持续写压 GC 下
  I/O 可超 100ms）；
- 测量与建模工具：[SSD-iq: Uncovering the Hidden Side of SSD Performance (VLDB 2025)](https://www.vldb.org/pvldb/vol18/p4295-haas.pdf)；
- GC 排队放大：[GC Bypass: Decoupling GC from the Flash Translation Layer to Eliminate GC-Induced
  Long-Tail Latency Inside SSD (FITEE 2025)](https://www.fitee.zjujournals.com/en/article/doi/10.1631/ENG.ITEE.2025.0152/)。
- M4 独立设计：[`ssd-gc-theory-mode-design.md`](./ssd-gc-theory-mode-design.md)。
