# RPS（远端池化存储）多级 KV Cache 设计规格与实施路线图

> 状态：已实现（M0–M6 完成，2026-08-04；端到端验收见第 10 节）
> 适用范围：`co-location`（MONOLITHIC）+ `vllm_v1` replica scheduler +
> `enable_prefix_caching=True` + `analytical` 多级缓存后端
> 参考实现：LMCache `RemoteBackend` / L2 adapter / transfer channel（NIXL/RDMA）、
> Mooncake 分布式 KV 池（详见第 12 节）
> 前置文档：`multi-level-kv-cache-design.md`、`multi-level-kv-cache-phase3c.md`、
> `gds-multi-level-cache-design.md`、`ssd-gc-long-tail-latency-design.md`、
> `layerwise-kv-load-design.md`、`deepseek-v4-kimi-k3-simulation-design.md`

## 1. 背景与目标

### 1.1 现状

Frontier 多级 KV cache 当前支持 **GPU -> CPU -> SSD** 三层：CPU/SSD 为节点本地池
（cache domain 语义，3C 已实现），写穿 fan-out、按序查询、读时提升、带宽争用、
layerwise 异步 load、GDS 直读传输模式与 SSD GC 长尾均已落地。

3C 阶段明确声明的边界是：**跨域读取 / 远端层（对应 LMCache remote connector）不做**
（`multi-level-kv-cache-phase3c.md` 第 2.3 节）。本设计在该边界上新增第三低层——
远端池化存储（Remote Pooled Storage，RPS）。

### 1.2 RPS 是什么

RPS 是**跨 cache domain 共享的存储池**：一台或多台存储服务器经 **L1 switch** 与计算
集群通信；每台服务器由 N 块同构 SSD 聚合而成（92 / 192 或任意数）。它与本地 SSD 的
本质区别是：副本不再属于某个节点，所有域共享同一池；KV 命中与写穿都要经过网络。

目标部署形态：

| 场景 | 拓扑 | 域 | RPS 预期角色 |
| --- | --- | --- | --- |
| DeepSeek-V4-Pro x Ascend 950PR | 64 NPU = 8 机 x 8 卡，TP8 机内 x DP8，EP64 | 8（session_hash） | 远端池替代/扩展本地低层 |
| Kimi-K3 x Ascend 950PR | 128 NPU = 16 机 x 8 卡，TP8 机内 x DP16，EP128 | 16（session_hash） | 远端池承载 KDA/MLA 状态缓存 |

### 1.3 目标

1. 新增 **RPS tier**（`KVCacheTier.RPS`）：跨域共享、多服务器可配、每服务器
   N 块 SSD 聚合、经 L1 switch 通信；
2. 提供 `rps_io_mode` 两种传输语义：`staged`（默认，两段读 + CPU 副本提升）与
   `rdma`（单段直读直写，零 CPU 副本）；
3. 数值模型坚持「理论峰值参数 + 数值建模」：无实测数据时给出可标定锚点与
   敏感性分析口径；
4. **A' 字节口径**：节点链路按「本机 rank 数 x per-rank 块字节」记账，共享
   服务器池 / L1 switch 按「整 replica 字节」记账，使配平带宽场景下各链路
   流经字节与真实部署一致；
5. RPS GC 长尾时延纳入 v1（复用 SSD GC 机制，per-server 粒度，默认关）；
6. 与现有增强正交：带宽争用、layerwise load 流水线、GDS 模式、cache domain、
   structured trace / Perfetto / trace check；
7. 默认关闭：`rps_ssds_per_server = 0` 时行为零变化，既有测试零 diff；
8. 验收覆盖通用 dense/MoE 示例与 V4/K3 端到端变体（staged / rdma 各一组）。

### 1.4 非目标（v1 明确不做）

- RPS 网络不接入 CC backend（astra / collective-sim）：L1 switch 用专用双层
  账本建模，不与其他 collective 流量叠加争用；
- 跨服务器副本复制 / 高可用：每块 KV 在所属服务器只有一份，服务器失效不建模；
- 对象存储或更深的第四层：RPS 是 v1 最低层；
- per-rank KV 块分片：沿用「请求级域归属 + A' 字节口径」近似（独立后续项）；
- RPS store 的 layerwise：store 保持 batch-end 全块写穿，只有 load 支持逐层流水；
- `pd-disaggregation` / `sglang` / DECODE cluster：沿用现有 guard；
- 真实 profiling 标定：无实测数据，用理论值 + 敏感性分析；
- 每节点上行口与交换机构造细节（oversubscription 用效率系数近似）；
- 远端故障注入 / 超时重试 / 连接管理（LMCache `blocking_timeout_secs` 等不建模）。

## 2. 关键架构决策

以下决策已逐项与需求方确认（记录于 `.scratch/rps-tier/map.md`），本规格直接采用：

| # | 决策点 | 结论 | 备选（未采用） |
| --- | --- | --- | --- |
| D1 | 拓扑与归属 | RPS = 跨域共享「存储池」抽象；服务器数与每台 SSD 数可配置；多服务器按 `domain`（默认）/ `session_hash` / `round_robin` 分片路由 | 每域独占一台服务器；固定单台服务器 |
| D2 | 传输模式 | `rps_io_mode`：`staged`（默认）两段读写 + CPU 副本提升；`rdma` 单段直读直写 | 只做 staged；只做 rdma |
| D3 | 服务器数值模型 | 单盘参数 x 盘数 + `rps_pooling_efficiency`（默认 1.0）；容量 = N x 单盘容量；服务器级池带宽账本 | 只暴露服务器级总带宽；逐盘建模 |
| D4 | L1 switch | 服务器池 + 交换机**双层账本**；固定网络延迟；不建模节点上行/构造细节 | 只建模服务器池；全拓扑 |
| D5 | 提升语义 | `staged` 命中提升 CPU 副本为 READY；`rdma` 命中不提升；任何模式不回填 SSD | 可配回填 SSD；任何模式不提升 |
| D6 | 状态机架构 | tier 枚举参数化轻度泛化（CPU/SSD/RPS 共用状态机与 LRU/容量记账）；RPS 私有物外挂（服务器路由、双层账本、I/O 模式） | 硬编码第三层；独立 RemotePoolManager |
| D7 | 配置面 | 全部并入 `AnalyticalMultiLevelCacheConfig`（`rps_*` / `l1_switch_*`），扁平 CLI，不新建 poly 类型 | 新建 poly 类型；独立 `rps_config` |
| D8 | 启用组合与 guard | 允许 RPS-only；`rdma` 要求 `enable_async_load=True`；`staged` 兼容同步近似；架构 guard 不变 | 强制至少一层本地缓存；rdma 不设异步要求 |
| D9 | 多服务器路由 | `rps_server_assignment` 默认 `domain`，另提供 `session_hash` / `round_robin` | 只做 domain；固定单服务器 |
| D10 | 验收边界 | RPS 通用层完整验收 + V4/K3 端到端 RPS 变体（staged/rdma 各一组）；V4/K3 数值建模（P8-P11）已完成，不重复 | 只做通用层；V4/K3 端到端由本规格覆盖 |
| D11 | RPS GC | 长尾时延纳入 v1：复用 SSD GC 机制（`SsdGcState` + `gc_*` 参数族），per-server 粒度，默认 `enable_rps_gc=False` | v1 不做 GC |
| D12 | 字节口径 A' | 节点链路记「本机 rank 数 x per-rank 字节」；共享池 / switch 记整 replica 字节；不做 per-rank 分片 | 纯请求级字节；完整 per-rank 分片 |
| D13 | 网络定位 | 目标场景带宽配平，不仿真 switch 饱和现象；双层账本用于**尽量准确**地计算各链路流经字节与时延 | 以 switch 饱和为研究现象 |

## 3. 总体架构

```mermaid
flowchart LR
    subgraph Cluster["计算集群 (MONOLITHIC, vllm_v1)"]
        A["ReplicaScheduler<br/>admission / lookup / store fan-out"]
        B["TieredCacheManager<br/>(per-domain: GPU/CPU/SSD)"]
        C["RpsPoolRegistry<br/>(per-server TieredCacheManager, tier=RPS)"]
        D["TransferBandwidthLedger<br/>cpu / ssd_* / gds_*"]
        E["RpsServerLedgers<br/>rps_read / rps_write (per server)"]
        F["SwitchLedger<br/>rps_switch_read / rps_switch_write (全局)"]
        G["RpsIoBudget<br/>(rdma 注册缓冲, per domain)"]
        H["RpsGcState<br/>(SsdGcState 复用, per server)"]
    end
    subgraph Fabric["L1 switch (共享网络)"]
        S1["Storage Server 0<br/>N x SSD 聚合池"]
        S2["Storage Server 1<br/>N x SSD 聚合池"]
    end
    B --> C
    C --> E
    C --> F
    C --> G
    C --> H
    A <--> C
    E <--> S1
    E <--> S2
    F <--> S1
    F <--> S2
```

分层原则：

1. **tier 层泛化**：`TierBlockRecord` 以 `tier=RPS` 记录副本；状态机、LRU、
   容量记账、pin/驱逐与 CPU/SSD 共用一套参数化实现；
2. **RPS 私有物外挂**：服务器路由、双层账本、`rps_io_mode`、rdma 缓冲预算、
   per-server GC 是 RPS 独有的运行时组件，挂在调度器与事件层，不进 tier 核心；
3. **事件层扩展而非新建**：复用 `KV_CACHE_LOAD_START/END` 与
   `KV_CACHE_STORE_START/END`，新增 segment 与属性，不新增 `EventType`；
4. **传输层新增两套组件**：per-server 账本 + 全局 switch 账本（双层）；rdma
   模式新增 `RpsIoBudget`（注册缓冲池）；
5. **GC 面向物理设备**：per-server `SsdGcState.plan_io(direction)` 对
   `rps_read`/`rps_write` 同样生效，不影响 switch 账本；
6. **A' 字节口径是传输层语义**：只改 RPS 传输的字节数，不触及 KV 块归属、
   域映射与状态机。

## 4. 数据模型与数值模型

### 4.1 存储服务器聚合模型（D3）

每台服务器：

```text
server_pool_read_bw_gbps  = rps_per_ssd_read_bandwidth_gbps * rps_ssds_per_server * rps_pooling_efficiency
server_pool_write_bw_gbps = rps_per_ssd_write_bandwidth_gbps * rps_ssds_per_server * rps_pooling_efficiency
server_capacity_gb        = rps_per_ssd_capacity_gb * rps_ssds_per_server
server_read_latency_ms    = rps_per_ssd_read_latency_ms
server_write_latency_ms   = rps_per_ssd_write_latency_ms
```

- 争用按**服务器级池带宽**共享：每台服务器一个 `TransferBandwidthLedger`，
  所有域命中同一服务器的传输共同分带宽；不逐盘记账；
- 容量按块数折算：`num_rps_blocks = server_capacity_bytes // bytes_per_block`，
  per-server LRU 独立驱逐；
- 集群总容量 = `rps_num_servers * server_capacity_gb`；
- `rps_pooling_efficiency` 是聚合盘池有效带宽相对「盘数 x 单盘带宽」的折减
  系数（默认 1.0 线性聚合，可调 0.85 之类模拟非理想聚合），是无实测数据时的
  校准口。

### 4.2 L1 switch 网络模型（D4）

- 一个**全局共享账本**：所有 RPS 传输（staged 与 rdma）共享
  `l1_switch_bandwidth_gbps * l1_switch_efficiency`；
- 每段跨网络传输固定加一次 `rps_network_latency_ms`；
- 不建模单节点上行口、服务器上行口与交换机构造细节（oversubscription 用
  `l1_switch_efficiency` 近似）；
- **配平场景定位**：目标场景各口径带宽配平，双层账本用于精确计算各链路
  流经字节与串行时延，而非制造 switch 饱和现象（D13）。
- **配平锚点（`docs/deepseek-kimi建模信息.xlsx`）**：V4 = 96 SSD × 40/20 GB/s
  （池读 3840 GB/s）、NPU 上行 4096 GB/s、switch 有效 2867.2 GB/s
  （= 上行 × 0.7）；K3 = 192 SSD（池读 7680 GB/s）、上行 8192 GB/s、switch
  有效 5734.4 GB/s。Frontier 配置：`l1_switch_bandwidth_gbps = 上行理论 × 8`
  （V4 32768 / K3 65536）、`l1_switch_efficiency = 1.0`，0.7 由全局
  `bandwidth_efficiency` 施加；staged 节点侧暂存按每节点 DDR 32 GB/s 折算
  （`gpu_to_cpu_bandwidth_gbps = 256`，按文件 DDR 集群总量 256/512 GB/s
  除以节点数 8/16）。

### 4.3 时间模型公式

基础传输时长沿用 `AnalyticalTierTransferPredictor.get_transfer_time_ms`：

```text
transfer_time = latency_ms + size_bytes / (bw_gbps * bandwidth_efficiency / concurrency)
```

RPS 传输同时经过服务器池与 L1 switch 两个串行资源，总时长 = 两段之和：

```text
rps_net_time(size, pool_bw, switch_bw, concurrency_pool, concurrency_switch)
  = rps_pool_time(size, pool_bw, server_latency, concurrency_pool)
  + rps_switch_time(size, switch_bw, rps_network_latency_ms, concurrency_switch)
```

其中 `rps_switch_time` 的 `concurrency_switch` 取自全局 switch 账本，`rps_pool_time`
的 `concurrency_pool` 取自目标服务器的池账本。

各路径：

| 路径 | 段 | 链路（账本） | 字节口径 |
| --- | --- | --- | --- |
| staged load | 1：rps -> cpu | server 池 `rps_read` + switch `rps_switch_read` | 整 replica 字节 |
| staged load | 2：cpu -> gpu | domain `cpu` 账本 | `ranks_per_node` x per-rank 字节 |
| rdma load | 1：rps -> gpu | server 池 `rps_read` + switch `rps_switch_read` | 整 replica 字节 |
| store（staged / rdma 均为单段） | gpu -> rps | server 池 `rps_write` + switch `rps_switch_write` | 整 replica 字节 |

- 压缩复用全局 `enable_compression` / `compression_ratio`，作用于 RPS 传输
  字节（先压缩后计账）；
- rdma 模式沿用 GDS 的**对齐量化**（`rps_alignment_bytes`，默认 4096）与
  **串行 chunk**（`rps_chunk_size_mb`，0 = 按 `rps_buffer_pool_mb` 切），
  对齐只影响时长，不影响容量与字节统计；
- staged 的 store 不产生独立 CPU 事件（隐含 CPU 暂存，与现有 `gpu->ssd`
  单段语义一致，D2 先例）；
- 同步近似路径（`enable_async_load=False` + staged）：沿现有
  `_record_multi_level_cache_load` 的同步语义，RPS 时延按
  `rps_pool + switch + cpu` 三段之和直接计入 admission。

### 4.4 A' 字节口径（D12，含拓扑修正说明）

`bytes_per_block`（`get_kv_cache_bytes_per_block`，vllm_v1 scheduler `:369`）是
**per-rank 单 worker 字节**（V4 的 fp8 sparse-MLA、K3 的 KDA/MLA 状态均按
TP 分片）。RPS 传输按以下口径记账：

```text
shared_ledger_bytes  = attn_tp * per_rank_bytes            # 整 replica 字节（池 / switch）
node_link_bytes      = ranks_per_node * per_rank_bytes     # 节点侧链路（cpu 段）
```

`ranks_per_node` 沿用 vLLM 的惯用做法：不设独立配置项，从节点拓扑推导
（vLLM 以 `node_rank` / `nnodes_within_dp` 表达节点布局、以
`gpus_per_node = device_count` 得到每节点卡数，见 `vllm/config/parallel.py` 与
`vllm/distributed/device_communicators/all2all.py`）。Frontier 直接用既有
拓扑字段：

```text
ranks_per_node = world_size // (num_replicas * cache_domains_per_replica)
```

校验：必须整除且 `>= 1`（v1 同构节点假设）。V4 = 64 / (1 x 8) = 8，
K3 = 128 / (1 x 16) = 8。跨机 TP（每机 1 rank）时按实际拓扑设置
`cache_domains_per_replica`（如 8 机、每机 1 卡 -> domains=8，推导为 1），
无需额外开关。

> **拓扑确认**：V4（64 NPU = 8 机 x 8 卡）与 K3（128 NPU = 16 机 x 8 卡）
> 均为 **TP8 机内、DP 跨机**，每 domain 8 rank，故两个场景的节点链路字节与
> 共享账本字节均为 `8 x per-rank`（跨机 TP 部署时二者才不同）。
> A' 决策本身不变。

该口径只作用于 RPS 传输；既有 CPU/SSD 路径保持 3C 的 per-rank 字节语义不变
（默认零回归）。对既有 CPU/SSD 层做同样修正列为后续项。

## 5. 状态机与 tier 泛化

### 5.1 tier 枚举参数化（D6）

`TieredCacheManager` 从 CPU/SSD 双硬编码改为按 `KVCacheTier` 枚举参数化：

- `KVCacheTier` 新增 `RPS = "rps"`；
- 容量、LRU、used/write-pending 计数、lookup/hit/evict 计数改为
  `Dict[KVCacheTier, ...]`；`is_tier_enabled` / `num_blocks` / `usage` /
  `_lru` / `begin_store` / `complete_store` / `_evict_lru_block` 全部参数化；
- load 链保留 CPU/SSD 专用兼容方法（`begin_cpu_load` 等）作为参数化实现的
  薄壳，避免大范围调用点改动；
- GPU block pool、`PrefixLookupResult`（新增 `rps_tokens` / `rps_hashes`）、
  调度语义与事件类形态不变。

### 5.2 RPS 副本状态机

与 SSD 完全同构的 `ABSENT/READY/WRITING/LOADING` 状态机，转移表：

| 事件 | 前置状态 | 后置状态 | 说明 |
| --- | --- | --- | --- |
| StoreStart | RPS ABSENT | RPS WRITING | `begin_store(hashes, RPS)`（per-server 实例） |
| StoreEnd 成功 | RPS WRITING | RPS READY | `complete_store(hashes, RPS)` |
| LoadStart（staged 段 1） | RPS READY | RPS LOADING | `begin_rps_load`（rps -> cpu） |
| 段 1 完成 | RPS LOADING | RPS READY（全部层） / LOADING（部分层） | `on_rps_to_cpu_complete`：推进 `layer_progress`，并创建/推进 CPU 提升副本 |
| LoadStart（rdma） | RPS READY | RPS LOADING | `begin_rps_load`（rps -> gpu 单段） |
| 单段完成 | RPS LOADING | RPS READY | `on_rps_load_complete`：**不创建 CPU 副本**（镜像 `on_gds_load_complete`） |
| Load 失败 | RPS LOADING | RPS READY | `on_rps_load_failed`（镜像 `on_ssd_load_failed`） |

关键语义：

- `staged` 命中在 `rps -> cpu` 段完成后把 CPU 副本置为 READY（`cpu_capacity_gb=0`
  时为瞬态暂存，不保留持久副本，与 SSD-only 语义一致）；
- `rdma` 命中不产生 CPU 副本（`num_cpu_used_blocks` 不变）；
- 任何模式**不回填 SSD**（写放大保持 2：GPU + RPS，不做 SSD 第三份）；
- LOADING 副本 pin 不可驱逐，layerwise 全部层完成才解 pin；
- 驱逐为 per-server LRU（RPS 副本只存在于其所属服务器）。

### 5.3 per-server 注册表与路由（D9）

调度器持有 `_rps_servers: Dict[int, TieredCacheManager]`（每服务器一个实例，
`num_rps_blocks` 为该服务器容量折算），以及 `_rps_server_ledgers`（每服务器
一个池账本）、全局 `_rps_switch_ledger`、`_rps_io_budgets`（per domain）、
`_rps_gc_states`（per server）。

请求 -> 服务器映射：

```python
rps_server_id = resolve_rps_server_id(
    assignment=rps_server_assignment,       # "domain" | "session_hash" | "round_robin"
    domain_id=request.cache_domain_id,
    session_id=request.session_id,
    request_id=request.id,
    num_servers=rps_num_servers,
)
```

- `domain`（默认）：`domain_id % num_servers`，同一节点/域稳定命中同一服务器；
- `session_hash`：`session_id % num_servers`，同一 session 跨域稳定同服务器
  （与 `cache_domain_assignment=session_hash` 联动时前缀可复用）；
- `round_robin`：`request_id % num_servers`，负载均衡研究用。

lookup 顺序：GPU -> CPU -> SSD -> RPS；RPS miss 即最终 miss（无更深层）。

## 6. 配置设计（D7）

全部字段并入 `AnalyticalMultiLevelCacheConfig`（`frontier/config/multi_level_cache_config.py`），
扁平 CLI 前缀 `--analytical_multi_level_cache_config_*`：

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `rps_ssds_per_server` | `0` | 每服务器 SSD 数；`> 0` 即启用 RPS tier |
| `rps_num_servers` | `1` | 存储服务器数量 |
| `rps_per_ssd_capacity_gb` | `65536.0` | 单盘容量（GiB）；用户口径 64 TB 按 64 x 1024 GiB 折算（十进制 64,000 GB ≈ 59,604.6 GiB 可另配）；容量 = N x 盘数 x 服务器数 |
| `rps_per_ssd_read_bandwidth_gbps` | `320.0` | 单盘理论读带宽 = 40 GB/s（字段单位 Gbps；注意 B 非 b） |
| `rps_per_ssd_write_bandwidth_gbps` | `160.0` | 单盘理论写带宽 = 20 GB/s |
| `rps_per_ssd_read_latency_ms` | `0.2` | 单盘读固定延迟 |
| `rps_per_ssd_write_latency_ms` | `0.2` | 单盘写固定延迟 |
| `rps_pooling_efficiency` | `1.0` | 聚合盘池效率 `(0,1]` |
| `rps_io_mode` | `"staged"` | `"staged"` / `"rdma"` |
| `rps_server_assignment` | `"domain"` | `"domain"` / `"session_hash"` / `"round_robin"` |
| `rps_network_latency_ms` | `0.05` | 每段跨网络传输固定延迟 |
| `l1_switch_bandwidth_gbps` | `30000.0` | L1 switch 理论总带宽（V4/K3 配平锚点：32768 / 65536，即 NPU 上行 4096/8192 GB/s × 8；配平需 >= 池聚合读带宽，按部署调整） |
| `l1_switch_efficiency` | `0.8` | switch 有效带宽效率 `(0,1]` |
| `rps_buffer_pool_mb` | `128.0` | rdma 注册缓冲池（per domain，LMCache 同量级） |
| `rps_chunk_size_mb` | `0.0` | rdma 显式 chunk；`0` = 按缓冲池切 |
| `rps_alignment_bytes` | `4096` | rdma 对齐（2 的幂 >= 512） |
| `enable_rps_gc` | `False` | 启用 RPS GC 长尾（复用 `gc_*` 参数族，per server） |

复用现有字段（不重复造）：`eviction_policy`、`store_threshold`、
`blocks_per_transfer`、`bandwidth_efficiency`、`enable_bandwidth_contention`、
`enable_compression` / `compression_ratio`、`enable_async_load`、
`enable_layerwise_load` / `load_pipeline_depth` / `load_compute_interference_factor`、
`gc_*` 族（RPS GC 共用，见 8.6）。

`__post_init__` 校验（新增）：

- `rps_ssds_per_server >= 0`；启用时 `rps_num_servers >= 1`、
  `rps_per_ssd_capacity_gb > 0`、单盘读写带宽 `> 0`、延迟 `>= 0`；
- `rps_pooling_efficiency in (0,1]`；`l1_switch_bandwidth_gbps > 0`；
  `l1_switch_efficiency in (0,1]`；`rps_network_latency_ms >= 0`；
- `rps_io_mode in ("staged","rdma")`；`rps_server_assignment in
  ("domain","session_hash","round_robin")`；
- `rps_buffer_pool_mb > 0`；
  `rps_chunk_size_mb >= 0`；`rps_alignment_bytes` 为 2 的幂且 `>= 512`；
- `rps_io_mode == "rdma"` 时要求 `enable_async_load=True`（镜像 GDS）；
- `enable_rps_gc=True` 时要求 RPS 启用且 `enable_async_load=True`；
  `gc_*` 族沿用现有校验。

## 7. 启用组合与 guard（D8）

支持的组合：

| CPU | SSD | RPS | 语义 |
| --- | --- | --- | --- |
| off | off | on | **RPS-only**：staged 时 CPU 为瞬态暂存；rdma 时无 CPU 参与 |
| on | off | on | CPU + RPS（CPU 为最高低层，RPS 命中提升 CPU） |
| off | on | on | SSD + RPS（SSD 为中间层；RPS 命中**不回填** SSD） |
| on | on | on | 三层全开（写穿 fan-out 三层；查询 GPU->CPU->SSD->RPS） |

`SimulationConfig._validate_multi_level_cache_config`（`frontier/config/config.py:6137`）
的「至少一层容量 > 0」检查扩展为 `cpu_capacity_gb > 0 or ssd_capacity_gb > 0
or rps_ssds_per_server > 0`；架构 guard（co-location + vllm_v1 +
`enable_prefix_caching=True`）不变。

## 8. 事件与调度集成

### 8.1 事件类改动（量级：小）

- `KVCacheLoadStartEvent` / `KVCacheLoadEndEvent`：新增 `server_id: int = -1`
  字段与 `to_dict` 输出；`segment` 新增 `"rps_to_cpu"`、`"rps_to_gpu"`；
  GC 分支从 `segment in ("ssd_to_cpu","ssd_to_gpu")` 扩展出
  `segment in ("rps_to_cpu","rps_to_gpu")`，改查 `get_rps_gc_state(server_id)`；
- `KVCacheStoreStartEvent` / `KVCacheStoreEndEvent`：新增 `server_id`；
  `tier == RPS` 时走 RPS GC（`get_rps_gc_state(server_id)`），
  `transport` 取 `"rps_staged"` / `"rps_rdma"`；
- 不新增 `EventType`，trace schema 不变（attrs 扩展）。

### 8.2 store fan-out（`on_cluster_stage_end`，量级：中）

batch 结束写穿时，对每个启用低层追加 store 条目：

```python
# RPS 条目（单段，staged/rdma 同构）
(
    KVCacheTier.RPS,
    ("rps_write", "rps_switch_write"),          # 双层账本
    get_rps_store_time_ms,                       # = pool + switch 两段时长
    "rps_staged" | "rps_rdma",
)
```

- 先 `resolve_rps_server_id(...)` 得到目标服务器，再
  `server_manager.begin_store(hashes, RPS)`；
- 同时 `ledger_pool.begin("rps_write")` 与 `ledger_switch.begin("rps_switch_write")`；
- rdma 模式经 `RpsIoBudget.try_reserve(full_replica_bytes)` 门控，预算不足则
  推迟到下一调度事件（镜像 GDS 的 deferred 语义）；
- 完成回调 `on_multi_level_cache_store_complete`：按 tier 释放两层账本与
  预算；`tier == RPS` 时累计服务器写量（GC 触发源）。

### 8.3 async load 链（量级：中）

- **staged**：`rps_hashes` 发 `KVCacheLoadStartEvent(tier=RPS,
  segment="rps_to_cpu", first_segment=True, server_id=...)`；段完成走
  `on_rps_to_cpu_complete`（推进 RPS `layer_progress`，创建/推进 CPU 提升
  副本），随后发 `cpu_to_gpu` 段（链路 `cpu`，字节 `ranks_per_node x
  per-rank`）；CPU 命中部分仍直接 `cpu_to_gpu`；
- **rdma**：只发一个 `segment="rps_to_gpu"` 段（链路 `rps_read` +
  `rps_switch_read`，字节整 replica），段完成走 `on_rps_load_complete`，
  不产生 CPU 副本；CPU+RPS 混合命中时两条链并行（与 CPU+GDS 一致）；
- **同步近似**（staged + `enable_async_load=False`）：沿
  `_record_multi_level_cache_load` 同步计入三段时长；
- 失败回滚：`on_rps_load_failed` 把 RPS LOADING 置回 READY；staged 模式已
  创建的 CPU 提升副本按现有失败语义处理。

### 8.4 layerwise（量级：小）

`LayerwiseLoadPlan.transport` 扩展为 `"rps_staged"` / `"rps_rdma"`：

- **rps_staged**：双链流水，`rps_loaded_upto`（rps -> cpu，pool + switch 账本，
  整 replica 单层字节）+ `loaded_upto`（cpu -> gpu，cpu 账本，
  `ranks_per_node x` 单层字节）；`cpu->gpu` 层 i 依赖 `rps->cpu` 层 i
  完成，跨链按 `load_pipeline_depth` 预取；
- **rps_rdma**：单链，`rps_loaded_upto` 直读链（pool + switch），层 i 完成
  才放行 prefill 层 i 计算（镜像 GDS）；
- 混合 CPU + RPS：CPU 命中走 `loaded_upto`，RPS 命中按模式并入对应链，
  `promoted_hashes` 机制复用；
- 每层字节沿用现有「总字节 / num_layers 均匀近似」（V4 层间 ±11%、K3 的
  KDA/MLA 差异较大，精确逐层表列为后续项）。

### 8.5 `RpsIoBudget`（rdma，量级：中）

镜像 `GdsIoBudget`（`frontier/kv_cache_transfer/gds_io_budget.py`），per domain：

- `try_reserve(full_replica_bytes)` 门控在途字节 <= `rps_buffer_pool_mb`；
- 单次传输超过预算时按 `rps_chunk_size_mb`（0 = 池大小）串行切块，块间不
  与自身争用；
- `end/release` 唤醒排队；统计 `pool_peak_usage_mb`、`chunk_count`、
  `queued_transfer_count`。

### 8.6 RPS GC（D11，量级：中）

- 每台服务器一个 `SsdGcState` 实例（`_rps_gc_states: Dict[int, SsdGcState]`），
  配置复用 `gc_*` 参数族（`gc_trigger_mode`：`write_volume` / `periodic` /
  `occupancy` / `off`；`gc_service_policy`：`degraded_bandwidth` / `full_block`；
  `gc_stall_mode`：`structured_jitter` / `lognormal`；`gc_parameter_source`：
  `explicit` / `theory`）；
- 触发源：RPS store 完成量（write_volume / occupancy）或仿真时钟（periodic）；
  服务器写量只累计 RPS 写完成事件；
- GC 服务模型作用于**服务器池账本**的 `rps_read` / `rps_write`（staged 与
  rdma 都经过服务器），**不占 switch 带宽**；
- `plan_io` 返回排队/降速后的 End 事件；full_block 排队期间释放池账本槽位
  （`release_rps_io_slot(server_id, direction)`）；
- 确定性：seed = `42 + server_id`（`gc_random_seed` 为全局覆盖），与 SSD GC
  同 seed 位级可复现；
- `enable_rps_gc=False` 时零行为变化。

## 9. 指标与 trace

### 9.1 指标

`TieredCacheManager.make_stats` 增加 per-server RPS 计数：
`rps_capacity_blocks` / `rps_used_blocks` / `rps_write_pending` /
`rps_lookup_count` / `rps_hit_count` / `rps_evict_count`。

`multi_level_cache_metrics` 增加：

- `rps_store_count` / `rps_store_bytes` / `rps_store_time_ms`
  （`total_store_bytes` 计入 RPS store 字节）；
- `rps_load_count` / `rps_load_bytes` / `rps_load_time_ms`；
- 传输分解：`rps_staged_*` / `rps_rdma_*`（store/load 计数与字节）；
- per-server 统计块 `per_server`：lookup/hit/evict、store/load 字节、
  capacity/used、GC 次数；
- 双层账本：`rps_switch_read_peak` / `rps_switch_write_peak`（并发峰值）、
  `rps_server_*_peak`（per-server）；
- rdma 预算：`rps_pool_peak_usage_mb` / `rps_chunk_count` /
  `rps_queued_transfer_count`；
- RPS GC：`rps_gc_count`、per-server GC 明细（写量、stall、排队深度）。

`system_metrics["multi_level_kv_cache_statistics"]` 增加 `rps` 小节与
`per_server`；请求级 TTFT 分解新增 `rps_load_time_ms`（staged 两段之和 /
rdma 单段），`multi_level_cache_load_time` 语义不变（RPS 计入其中）。

### 9.2 trace / Perfetto

- `kv_cache_load` / `kv_cache_store` span attrs 增加：
  `tier="rps"`、`transport="staged"|"rdma"`、`server_id`、`segment`
  （`rps_to_cpu` / `rps_to_gpu`）；
- layerwise 时 `layer_id` 沿用现有 lane 导出，无需改导出器；
- trace check 新增两个不变量：
  - **R25**：RPS layerwise 的 `rps_to_cpu` / `rps_to_gpu` 层 i 完成时间
    不晚于 prefill 计算层 i 开始时间（扩展 R16 语义至 RPS 段）；
  - **R26**：`gc_blocked=true` 的 RPS 传输 span `end_ms` 不早于其所在
    `rps_gc` span 的 `end_ms`（按 server_id 关联，扩展 R22 语义）。

## 10. 验收与测试

> 配平参数下的数值验收已闭环，详见
> [`rps-numerical-acceptance.md`](./rps-numerical-acceptance.md)。

### 10.1 单元测试（新增 `tests/unit/test_rps_multilevel_cache.py`）

- 配置/guard：RPS-only 通过；rdma 要求异步；非法值（池化效率、switch 带宽、
  对齐、路由策略）报错；默认 `rps_ssds_per_server=0` 零行为变化；
- predictor：pool + switch 两段时长；A' 字节（拓扑推导的 `ranks_per_node` 与整
  replica 乘数）；rdma 对齐/chunk；逐层变体；
- 状态机：RPS `READY->LOADING->READY`、LOADING pin 不可驱逐、staged 提升
  CPU（`num_cpu_used_blocks` 增加）、rdma 不提升（不变）、失败回滚、
  per-server LRU 驱逐；
- 路由：`domain` / `session_hash` / `round_robin` 的确定性；
- 双层账本：同服务器争用、switch 争用、字节统计；
- 预算：rdma 切块串行、池满排队、峰值统计；
- GC：per-server 触发（write_volume / periodic / occupancy）、
  degraded/full_block、R26 一致性；
- layerwise：rps_staged 跨链流水、rps_rdma 单链门闩、TTFT 解析解对照；
- 回归：RPS 关闭时全量既有测试零 diff（含 GDS、SSD GC、layerwise 套件）。

### 10.2 通用集成场景

- dense / MoE 各一组：RPS-only（staged + rdma）与 CPU/SSD+RPS 同开
  （复用 `examples/fixtures/prefix_cache_shared_session_trace.csv`）；
- 预期：gpu/cpu/ssd/rps hit 计数与 store/load 事件数一致；`per_server` 与
  `per_node` 统计可解释；Perfetto 可见 `tier=rps` + `server_id` span；
- 数值 sanity（配平带宽）：同参数下 rdma 单段 TTFT 增量 <= staged 两段之和；
  switch 字节 = `attn_tp x per_rank_bytes x blocks`；瓶颈位置（pool vs
  switch）与配置带宽一致。

### 10.3 V4/K3 端到端验收

在现有 Ascend 脚本基础上新增 RPS 变体（各脚本结构复用，flags 替换低层配置）：

| 变体 | 基线脚本 | RPS 配置要点 | 预期 |
| --- | --- | --- | --- |
| V4 staged | `deepseek_v4_pro_ascend_rps.sh` | `rps_ssds_per_server=96, rps_io_mode=staged, l1_switch_bandwidth_gbps=32768, l1_switch_efficiency=1.0, gpu_to_cpu_bandwidth_gbps=256, domains=8, layerwise` | store 16 块；layerwise 488 层（8x61）；trace check 全绿 |
| V4 rdma | 同上，`RPS_IO_MODE=rdma` | `rps_io_mode=rdma, rps_buffer_pool_mb=256` | store 16；layerwise 488；`rps_pool_*` 统计正确 |
| K3 staged | `kimi_k3_ascend_rps.sh` | `rps_ssds_per_server=192, rps_io_mode=staged, l1_switch_bandwidth_gbps=65536, l1_switch_efficiency=1.0, gpu_to_cpu_bandwidth_gbps=256, domains=16, layerwise` | store 16（含 KDA 状态）；layerwise 744 层（8x93）；trace check 全绿 |
| K3 rdma | 同上，`RPS_IO_MODE=rdma` | `rps_io_mode=rdma` | store 16；layerwise 744；KDA/MLA 状态字节口径正确 |

通过口径：

1. 单元/回归全绿（默认关闭零 diff）；
2. 上述 4 个变体 + 2 个通用 dense/MoE 场景跑通，trace check 全绿；
3. 配平带宽下 staged vs rdma A/B：rdma TTFT <= staged，且差值落在
   「单段 vs 两段」的解析界内；
4. 字节口径可审计：共享账本字节 = `TP x per-rank`，节点链路字节 =
   `ranks_per_node x per-rank`（由 `world // (replicas x domains)` 推导）；
5. V4/K3 验收数字与 P8-P11 基线（`deepseek-v4-kimi-k3-numerical-acceptance.md`）
   可比（同 fixture、同拓扑，仅低层替换）。

## 11. 实施路线图

| 里程碑 | 内容 | 验收 |
| --- | --- | --- |
| **M0 骨架与 tier 泛化** | `KVCacheTier.RPS` + `TieredCacheManager` 枚举参数化（容量/LRU/计数/store 分支）；配置字段 + `__post_init__` 校验 + guard 扩展；predictor `rps_*` 方法骨架；链路键 | 默认 RPS 关闭，全量既有测试零 diff；配置校验单测通过 |
| **M1 staged 核心路径** | per-server 注册表与路由；store 单段 fan-out（双层账本）；async load `rps_to_cpu -> cpu_to_gpu` + CPU 提升；同步近似路径；基础 metrics/trace | RPS-only 与 CPU+RPS 集成场景跑通；span 带 `tier=rps` / `server_id`；staged 回归零 diff |
| **M2 rdma 模式** | 单段 `rps_to_gpu` 直读/直写；`RpsIoBudget`（池/切块/队列）；无 CPU 副本 | rdma 集成场景跑通；预算统计正确；`num_cpu_used_blocks` 不变 |
| **M3 layerwise + A'** | `LayerwiseLoadPlan` transport 扩展；双链/单链流水；A' 字节乘数（拓扑推导的 `ranks_per_node`、整 replica）落地到所有 RPS 传输 | layerwise 解析解对照；配平带宽字节口径审计；R25 不变量 |
| **M4 RPS GC** | per-server `SsdGcState`；触发/服务/stall 全策略；`release_rps_io_slot`；metrics 与 R26 | GC 因果链成立（写量 -> GC -> 降速 -> TTFT 尾部）；默认关零 diff |
| **M5 示例与端到端验收** | 通用 dense/MoE 示例（RPS-only + 三层同开）；V4/K3 四个变体脚本；trace check 与 A/B 数值 sanity | 10.2 / 10.3 全部通过 |
| **M6 文档与 release** | `docs/cli/README.md` flags 表；AGENTS.md release surface；V4/K3 设计文档「RPS 接入与验收」节；地图/票收口 | 文档与实现一致；评审通过 |

依赖：M0 -> M1 -> M2 -> M3 -> M4 串行推进（M2/M3/M4 可在 M1 后并行小步）；
M5 依赖 M1-M4；M6 依赖 M5。

## 12. 参考实现（LMCache / Mooncake）

| LMCache 语义 | 位置 | Frontier RPS 对应 |
| --- | --- | --- |
| RemoteBackend 异步 put / blocking & non-blocking get | `lmcache/v1/storage_backend/remote_backend.py:158-460` | staged 两段读写 + DES 事件链 |
| 远端读必须经本地 CPU 分配器 | `remote_backend.py:212-216`；`storage_manager.py:478-497` | staged 的 rps -> cpu -> gpu + CPU 提升 |
| MLA worker-id-as-0（远端只存一份整块 KV） | `remote_backend.py:48-57,107-110` | A' 整 replica 字节口径 |
| L2 adapter `lookup_and_lock` / StoreController / PrefetchController | `docs/design/v1/distributed/l2_adapters/overall.md:52-196` | per-server 账本隔离 + LOADING pin（不做远端锁） |
| transfer channel NIXL/RDMA 直读 + 注册缓冲 + 对齐契约 | `docs/design/v1/distributed/transfer_channel/overall.md:10-145`；`config.py:314-335` | rdma 单段 + `rps_buffer_pool_mb` + 对齐量化 |
| Mooncake 池化/分片/lookup | `lmcache/v1/lookup_client/mooncake_lookup_client.py:22-88`；`csrc/storage_backends/mooncake/` | 服务器路由 + per-server 容量账本（不建模 master） |
| per-rank key + `split_layers` + `layerwise_batched_get` | `lmcache/utils.py:400-466,587-600`；`storage_manager.py:515-535` | A' rank 乘数 + layerwise 逐层门闩 |
| `gds_buffer_size` / `nixl_buffer_size` / `blocking_timeout_secs` | `config.py:314-386` | `rps_buffer_pool_mb`；故障/超时不建模 |

## 13. 风险与开放问题

1. **参数标定**：单盘带宽、`rps_pooling_efficiency`、`l1_switch_bandwidth_gbps`
   均为理论锚点（无实测）；验收以「三档敏感性扫描 + 趋势结论」为准，不做单点外推；
2. **节点上行近似**：未建模每节点上行口，配平场景下误差有界；非配平 / 上行
   瓶颈研究需后续增加 per-domain 上行账本；
3. **per-rank 分片粒度**：整块命中 vs 分片部分命中的粒度近似仍在（A' 只修正
   字节口径）；需要精确命中率研究时立项 per-rank KV 层；
4. **layerwise 逐层字节均匀近似**：K3 的 KDA/MLA 层间差异大，后续可加精确
   逐层传输表；
5. **`gc_*` 参数族共享**：SSD 与 RPS 同时开启时共用一套 GC 参数，后续如需
   独立调优可拆 `rps_gc_*` 前缀字段；
6. **ranks_per_node 拓扑推导**：`world_size // (num_replicas * cache_domains_per_replica)`
   假设同构节点且请求级域归属成立；异构节点或 TP 组跨机且每机多 rank 的部署
   需要显式 rank->node 映射（后续项）；
7. **rdma 预算语义**：注册缓冲按整 replica 字节预留可能偏保守，实测后可按
   per-rank 预留 + 并行度折减校准。

## 14. 变更文件清单

| 文件 | 变更 |
| --- | --- |
| `frontier/config/multi_level_cache_config.py` | `rps_*` / `l1_switch_*` 字段 + 校验 |
| `frontier/config/config.py` | guard「至少一层」扩展 |
| `frontier/kv_cache/tiered_cache_manager.py` | tier 枚举参数化 + RPS 状态机 |
| `frontier/kv_cache/types.py` | `PrefixLookupResult` 加 `rps_*` |
| `frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py` | `get_rps_*_time_ms`（双层账本、A'、对齐/chunk、逐层） |
| `frontier/kv_cache_transfer/rps_io_budget.py`（新） | rdma 注册缓冲预算 |
| `frontier/events/kv_cache_load_start_event.py` / `kv_cache_load_end_event.py` | `server_id`、RPS segment、RPS GC 分支 |
| `frontier/events/kv_cache_store_start_event.py` / `kv_cache_store_end_event.py` | `server_id`、`rps_*` transport、RPS GC 分支 |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | per-server 注册表/路由/双层账本/预算/GC、store/load/layerwise 分支、stats |
| `frontier/scheduler/replica_scheduler/layerwise_load_plan.py` | `transport="rps_staged"|"rps_rdma"`、`rps_loaded_upto` |
| `frontier/kv_cache/shared_multi_level_cache.py` | 共享上下文挂 RPS 组件 |
| `frontier/metrics/metrics_store.py` | `rps_*` 计数、span attrs、`per_server`、TTFT 分解 |
| `frontier/trace/check.py` | R25 / R26 不变量 |
| `docs/cli/README.md`、`AGENTS.md` | release surface 与 CLI 表（M6） |
| `examples/architecture/co-location/offline/`（新脚本 x6） | 通用 dense/MoE + V4/K3 RPS 变体 |
| `tests/unit/test_rps_multilevel_cache.py`（新） | 10.1 全部用例 |
