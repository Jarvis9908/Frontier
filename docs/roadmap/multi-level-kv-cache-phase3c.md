# 多级 KV Cache — 阶段 3C：通用多机多卡部署的节点本地缓存域（设计与验证）

> 规则：每阶段先设计后开发；开发后回审视结构，再跑验证。
> 定位：3C 不做特化场景，而是实现 vLLM 式的**通用多机多卡部署**抽象——
> 任意并行配置（TP/PP/DP/EP）下，每个 GPU 只能访问**本机** CPU/SSD 缓存池。

## 1. 阶段目标

1. 引入通用 **cache domain（节点本地缓存域）** 抽象：一台机器 = 一个域，
   域内 CPU/SSD 池只被本机 GPU 读写；域与域之间互不可见（无网络层）；
2. 支持两种通用部署形态：
   - **DP 多机**：`num_replicas = 节点数`，每 replica 一个域（现状的推广）；
   - **单引擎跨机**：`num_replicas=1`，一个 replica 内多个域
     （对应 vLLM 单引擎 TP/PP 跨机 + 每 rank 本地 fs tier）；
3. 域与请求的映射策略可配置（默认保持现有行为）；
4. 指标与 trace 按“节点 × 层”输出；
5. 不做：跨域远程读取（网络层）、`pd-disaggregation`、
   per-rank KV 块分片（块级归属的真实建模，见 §2.3）。

## 2. 架构设计

### 2.1 cache domain（节点本地缓存域）

```text
一个 cache domain = 一台机器上的本地 CPU/SSD 池
  - 域内 GPU 独占读写本域 CPU/SSD
  - 跨域副本不可见（等价于没有 LMCache remote connector）
  - 每域一个 TieredCacheManager + 每域独立带宽账本（3A 账本从 per-replica
    下移到 per-domain）
```

配置（`AnalyticalMultiLevelCacheConfig` 新增）：

```python
cache_domains_per_replica: int = 1          # 每 replica 内节点数（默认 1 = 现状）
cache_domain_assignment: str = "replica"    # replica | session_hash | round_robin
```

现有 `cpu_capacity_gb / ssd_capacity_gb / 带宽` 字段语义统一为**每域值**：

```text
集群缓存总容量 = num_replicas * cache_domains_per_replica * 每域容量
```

部署示例：

| 部署 | num_replicas | world/每 replica | domains/replica | 总域数 |
| --- | --- | --- | --- | --- |
| 8 机 8 卡 DP（每机 8 卡） | 8 | TP8×DP1×PP1 | 1 | 8 |
| 8 机 8 卡单引擎（TP8×PP8 跨机） | 1 | TP8×PP8（world=64） | 8 | 8 |
| 2 机 4 卡 | 1 | TP4×PP2（world=8） | 2 | 2 |

### 2.2 请求/块 → 域映射策略

Frontier 的 KV 块池是 replica 级抽象，不追踪每块所属 GPU rank
（vLLM 是 per-rank paged tensor）。因此用**请求级域归属**作为通用桥接：

```python
cache_domain_assignment:
  "replica"      # 默认：域 = replica 的唯一域（= 现状；DP 多机部署）
  "session_hash" # 域 = session_id % 总域数（同 session 稳定同域，前缀可复用）
  "round_robin"  # 域 = request_id % 总域数（负载均衡研究）
```

语义：

- 一个请求的所有 KV 块属于同一个域（该请求被调度的 replica 内的某个域）；
- store：batch 结束时写入**请求所属域**的 CPU/SSD 池（fan-out）；
- lookup/load：只查**请求所属域**的池；跨域副本 = miss；
- 同一 session 的重复请求在 `session_hash` 策略下稳定命中同一域；
  在 `replica` 策略下由 sticky 调度器固定同一 replica/域。

> 说明（仿真抽象）：真实系统中 TP 跨机时，一个请求的 KV 按 rank 分片分布在
> 多个节点。请求级域归属把它近似为“一个请求的 KV 落在一个节点”，
> 保证域间隔离语义正确、行为可解释；块级分片建模（per-rank KV 层）列为后续项。

### 2.3 明确不做（边界）

- 跨域读取/远程层（对应 LMCache remote connector / vLLM REMOTE locality）；
- per-rank KV 块分片（需要给 KV 层引入 GPU rank 维度，另立设计）；
- PDD 与多级缓存叠加。

## 3. 代码改动清单

| 文件 | 改动 |
| --- | --- |
| `frontier/config/multi_level_cache_config.py` | `cache_domains_per_replica`、`cache_domain_assignment` + 校验 |
| `frontier/kv_cache/tiered_cache_manager.py` | 保持单域实现不变（每域一个实例） |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | 域实例化（list/dict）、请求→域映射、事件按域路由、带宽账本 per 域 |
| `frontier/events/kv_cache_store_start_event.py` / `kv_cache_load_start_event.py` | 携带 `domain_id`（metrics/span 属性） |
| `frontier/metrics/metrics_store.py` | 统计按 域×层 聚合（per_node） |
| `frontier/simulator.py` | 收集 per-domain stats |
| `docs/cli/README.md` | 每域容量/带宽语义说明 |
| `tests/unit/...` | 域映射策略、跨域隔离、默认兼容 |
| `examples/architecture/co-location/offline/multinode_multilevel.sh`（新） | 通用多机多卡验证场景（DP 与单引擎跨机两个模板） |

## 4. 验证设计

### 4.1 单元测试

- 域映射：`replica` / `session_hash` / `round_robin` 三种策略的确定性；
- 跨域隔离：域 A 的副本在域 B lookup 中不可见；
- 默认兼容：`cache_domains_per_replica=1` 且 `replica` 策略时，
  与 3A 行为完全一致（107 个既有测试零改动通过）；
- 配置校验：域数/策略非法值报错。

### 4.2 集成场景

**场景 1：DP 多机（8 机 8 卡）**

```text
num_replicas=8, world=8（TP8/EP8/PP1/DP1）, sticky RR,
cache_domains_per_replica=1（默认）
workload：8 sessions x 3 轮共享前缀
预期：每节点独立 store fan-out；同 session 第二轮本机低层命中（load）；
     跨节点互不可见；Perfetto span 的 replica_id 覆盖 0..7
```

**场景 2：单引擎跨机（TP8×PP8，world=64）**

```text
num_replicas=1, world=64, cache_domains_per_replica=8,
cache_domain_assignment=session_hash
workload：8 sessions x 3 轮共享前缀
预期：每 session 固定映射到一个域；第二轮命中本域低层；
     不同 session 的副本互不可见；span 携带 domain_id
```

### 4.3 真实 profiling（可选）

`qwen3-next-80b-a3b-instruct-reduced-l2`（a800，DeepSeek-V3 级 MLA+MoE）非 dummy
验证；profiling TP 元数据需与并行配置匹配，规模大时用 dummy 先行。

### 4.4 通过标准

1. 全部单元/回归测试通过（默认配置零行为变化）；
2. 两个集成场景跑通，域隔离与命中行为符合预期；
3. Perfetto 可辨识 `replica_id + domain_id`，system metrics 按节点×层输出；
4. 配置语义文档化（容量/带宽为每域值）。

## 5. 验证结果（2026-08-02）

### 5.1 测试结果

```text
单元（域映射策略/跨域隔离/配置校验/默认兼容）：新增 7 个
回归（阶段 0–3A 全部 + trace 三件套 + PDD guard）：114 passed
```

### 5.2 集成场景 1：DP 多机（8 replicas × TP8，dummy）

```text
num_replicas=8, world=8/replica, sticky RR, cache_domains_per_replica=1
8 sessions x 3 轮共享前缀（256 prefill）

结果：
  per_node = 8 个节点条目 ✓
  store_count = 16（8 节点 x CPU+SSD fan-out）✓
  Perfetto：每个 session 的 kv_cache_store 只出现在其固定 replica 上
    （req0->rep0, req12->rep4, req21->rep7 ...）→ 跨节点隔离 ✓
```

### 5.3 集成场景 2：单引擎跨机（1 replica × world 64，8 domains）

```text
num_replicas=1, TP8 x PP8（world=64）, cache_domains_per_replica=8,
cache_domain_assignment=session_hash

结果：
  per_node = 8（domain_id 0..7）✓
  store_count = 16, load_count = 16 ✓
  Perfetto：kv_cache_load span 携带 domain_id，且与会话映射一致
    （session1->domain1, session2->domain2, ..., session8->domain0）✓
```

### 5.4 默认兼容

`cache_domains_per_replica=1` + `replica` 策略下，单 replica 真实/dummy 场景
与 3A 行为一致（带宽争用 peak 保持，per_node 长度 1，全部既有测试零改动通过）。

### 5.5 结构审视说明

- 修复：vllm_v1 scheduler 状态初始化曾把 `_multi_level_cache_config` 覆盖为
  `None`（基类已传入），导致多 replica 下域未创建；已移除覆盖；
- 带宽账本下移到 per-domain（每机独立 SSD 带宽）；
- 指标输出：`per_tier`（全局汇总）保留，新增 `per_node`（按 replica×domain）。

### 5.6 结论

阶段 3C 验收通过：通用 cache domain 抽象落地，DP 多机与单引擎跨机两种部署
均可表达；域隔离、会话级域映射、per-node 指标与 Perfetto 属性全部验证。

## 5. 风险与开放问题

1. **请求级域归属是近似**：单引擎跨机 TP 下真实 KV 跨节点分片，
   请求级近似会高估域内局部性；如需精确建模，需要 per-rank KV 层（后续项）；
2. **跨域共享**：如果后续需要“跨机读副本”，要新增网络层
   （对应 LMCache remote connector），单独设计；
3. **异构节点**：每域容量/带宽暂为同构配置，异构节点覆盖留作扩展；
4. **真实预测规模**：多 replica 非 dummy 较慢，验证默认 dummy。
