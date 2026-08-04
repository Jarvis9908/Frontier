# RPS tier 设计规格（评审浓缩版）

> 完整规格：[docs/roadmap/rps-multi-level-cache-design.md](../../docs/roadmap/rps-multi-level-cache-design.md)
> 本文件只用于快速评审：范围、决策、配置面、验收、路线图。

## 范围

在 Frontier 多级 KV cache（GPU -> CPU -> SSD，co-location + vllm_v1 +
`enable_prefix_caching=True`）上新增第三低层 **RPS（远端池化存储）**：跨域共享
存储池，一台或多台存储服务器经 L1 switch 与计算集群通信，每台服务器由 N 块 SSD
聚合（92/192 可配）。目标场景：DeepSeek-V4-Pro 8 机 x 8 卡（64 NPU）与
Kimi-K3 16 机 x 8 卡（128 NPU）的 KV 多级缓存优化。

## 关键决策（13 条）

1. 拓扑：跨域共享存储池；`rps_num_servers` / `rps_ssds_per_server` 可配；
   路由 `domain`（默认）/ `session_hash` / `round_robin`；
2. 传输：`rps_io_mode` = `staged`（默认，两段 + CPU 提升）| `rdma`（单段直读
   直写，零 CPU 副本）；
3. 服务器数值模型：单盘参数 x 盘数 x `rps_pooling_efficiency`（默认 1.0），
   服务器级池带宽账本，不逐盘；
4. 网络：服务器池 + L1 switch 双层账本 + 固定延迟；配平场景求准确而非
   switch 饱和现象；
5. 提升：staged 提升 CPU；rdma 不提升；任何模式不回填 SSD；
6. 状态机：tier 枚举参数化（CPU/SSD/RPS 共用），RPS 私有物外挂；
7. 配置面：并入 `AnalyticalMultiLevelCacheConfig`，扁平 CLI，不新建 poly；
8. 组合：允许 RPS-only；rdma 要求异步；staged 兼容同步近似；架构 guard 不变；
9. 多服务器路由：`rps_server_assignment` 三策略；
10. 验收：通用层完整验收 + V4/K3 端到端 RPS 变体（staged/rdma 各一组）；
11. RPS GC 长尾纳入 v1：复用 `SsdGcState` + `gc_*` 参数族，per-server，
    `enable_rps_gc=False` 默认关；
12. A' 字节口径：节点链路 = `ranks_per_node x per-rank`（由
    `world // (replicas x domains)` 拓扑推导）；共享池/switch = 整 replica
    字节；per-rank 分片为后续项；
13. 网络定位：带宽配平，双层账本用于准确计算流经字节与时延。

> 拓扑确认：V4（64=8机x8卡）与 K3（128=16机x8卡）均为 TP8 机内、DP 跨机，
> 每 domain 8 rank，故节点链路与共享账本字节都是 `8 x per-rank`；
> `ranks_per_node = world_size // (num_replicas x cache_domains_per_replica)`
> （vLLM 式拓扑推导，不设独立配置）。

## 配置面（新增字段，前缀 `--analytical_multi_level_cache_config_`）

| 字段 | 默认 | 要点 |
| --- | --- | --- |
| `rps_ssds_per_server` | 0 | >0 启用 RPS |
| `rps_num_servers` | 1 | 服务器数 |
| `rps_per_ssd_capacity_gb` | 65536.0 | 64 TB（按 64 x 1024 GiB）；容量 = N x 盘数 x 服务器数 |
| `rps_per_ssd_read_bandwidth_gbps` / `_write_` | 320.0 / 160.0 | 40 / 20 GB/s（字段单位 Gbps；B 非 b） |
| `rps_per_ssd_read_latency_ms` / `_write_` | 0.2 / 0.2 | 固定延迟 |
| `rps_pooling_efficiency` | 1.0 | 聚合效率 (0,1] |
| `rps_io_mode` | staged | staged / rdma |
| `rps_server_assignment` | domain | domain / session_hash / round_robin |
| `rps_network_latency_ms` | 0.05 | 每段网络固定延迟 |
| `l1_switch_bandwidth_gbps` | 30000.0（V4/K3 配平 32768 / 65536） | 理论锚点；配平需 >= 池聚合读带宽 |
| `l1_switch_efficiency` | 0.8 | (0,1] |
| `rps_buffer_pool_mb` | 128.0 | rdma 注册缓冲（per domain） |
| `rps_chunk_size_mb` | 0.0 | 0=按池切 |
| `rps_alignment_bytes` | 4096 | 2 的幂 >=512 |
| `enable_rps_gc` | False | 复用 `gc_*` 族，per server |

复用：`bandwidth_efficiency`、`enable_bandwidth_contention`、
`enable_compression/compression_ratio`、`store_threshold`、`blocks_per_transfer`、
`enable_layerwise_load/load_pipeline_depth/load_compute_interference_factor`、
`gc_*` 族。

## guard

- 架构 guard 不变：co-location + vllm_v1 + `enable_prefix_caching=True`；
- 「至少一层」扩展：`cpu > 0 or ssd > 0 or rps_ssds_per_server > 0`；
- rdma 要求 `enable_async_load=True`；`enable_rps_gc` 要求 RPS 启用 + 异步；
- 默认 `rps_ssds_per_server=0`：零行为变化。

## 时间模型（摘要）

```text
rps_net_time = pool_time(size, server_pool_bw, server_latency, pool_concurrency)
             + switch_time(size, switch_bw, network_latency, switch_concurrency)

staged load : rps_to_cpu（整 replica，pool+switch）+ cpu_to_gpu（ranks_per_node x per-rank，cpu 账本）
rdma   load : rps_to_gpu（整 replica，pool+switch，单段）
store       : 单段（整 replica，pool+switch；staged 隐含 CPU 暂存）
```

## 验收清单（done 定义）

1. 单元测试：配置/guard、predictor（双层账本 + A' + 对齐/chunk）、状态机
   （staged 提升 CPU / rdma 不提升 / per-server LRU）、路由三策略、预算、
   per-server GC、layerwise；默认关闭全量回归零 diff；
2. 通用集成：dense + MoE 各一组（RPS-only staged/rdma、CPU/SSD+RPS），
   trace check 全绿，`per_server` 可解释；
3. V4/K3 端到端：4 个变体脚本（V4 staged/rdma、K3 staged/rdma），
   store 16 块、layerwise 488/744 层、trace check 全绿；
4. 数值 sanity（配平带宽）：rdma TTFT <= staged；共享账本字节 =
   `TP x per-rank x blocks`；瓶颈位置与配置一致；
5. 文档：CLI flags、AGENTS.md、V4/K3 接入节与实现一致。

## 实施路线图（M0-M6）

| 里程碑 | 内容 | 验收要点 |
| --- | --- | --- |
| M0 | 配置 + guard + tier 泛化 + predictor 骨架 | 默认关零 diff |
| M1 | staged 核心路径（路由、store fan-out、双段 load、CPU 提升、同步近似） | 集成跑通 + span 属性 |
| M2 | rdma（单段、RpsIoBudget） | 无 CPU 副本 + 预算统计 |
| M3 | layerwise（rps_staged/rps_rdma）+ A' 字节口径 | 解析解对照 + R25 |
| M4 | RPS GC（per-server） | 因果链 + R26 |
| M5 | 示例 + V4/K3 端到端 + 数值 sanity | 10.2/10.3 全过 |
| M6 | 文档与 release（对应票 06） | 评审通过 |

## v1 不做（边界）

CC backend 集成、跨服务器复制/HA、对象存储第四层、per-rank 分片、store
layerwise、PDD/sglang 支持、真实 profiling 标定、节点上行口明细、远端故障注入。
