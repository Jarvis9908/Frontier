# 工作负载与命中率矩阵决策

Status: resolved
Type: grilling
Blocked by: 02-online-long-context-workload

## Question

基于票 02 的调研结果，锁定正式实验的工作负载场景集：

- prompt 长度分档与混合比例（32K–1M 六档或合并档）；
- 到达负载档（低/中/高/过载，按无 GC 基线利用率标定）；
- 前缀 locality 模式（共享系统提示 + 长文档混合、session 多轮复用、独立前缀）与各自比例；
- 分层命中率矩阵：RPS 命中率档（如 0.4/0.7/0.9）、CPU(DRAM) 对照的同命中率档、全 miss 冷启动档；
- 容量/带宽配比（沿用 V4/K3 配平锚点）与 RPS staged/rdma 选择（验收推荐 rdma，staged 是否保留对照）；
- 每场景的 trace 生成参数（请求数、时长、seed）与 run_id 命名。

决策输出：场景表（每行 = 一个 workload 场景），供票 06/07 引用。

## Deliverable

场景表与 trace 生成参数（写入地图 Decisions-so-far 的 gist + 本票 Resolution 全文）。

## Answer

正式实验采用 4 个工作负载场景（完整规格见 `docs/gc_potim.md` §6）：

| 场景 | 用途 | 长度混合 | 负载档 | locality | 命中率 | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| W1 主场景 | RQ1/RQ2 主体 | 六档重尾 32K–1M（30/25/20/12/8/5%） | 70% | SHARED 60% + SESSION 30% + INDEP 10% | 名义 0.7 | 每请求共享前缀占 prompt 前 70% 块 |
| W2 命中率/介质扫描 | RQ3 命中长度×介质 | 64K/256K 两档 + 1M 抽查 | 70% | 全 SHARED 模板 | {0, 0.4, 0.7, 0.9} | 固定分层命中，介质 = RPS-rdma/staged/CPU |
| W3 负载敏感性 | 系统压力 | 同 W1 | 40/90/110% | 同 W1 | 0.7 | 按 GC-off 基线利用率标定 λ |
| W4 机制验证 | P0 冒烟/回归 | 小 trace（≤8 请求） | 低 | 手工构造 GC 与 load 重叠 | 指定 | 复用 prefix_cache_eviction 思路 + 确定性 GC 窗口 |

统一参数：block_size=128、decode ~ lognormal(median 128, σ0.5) 截断 [16,2048]、
Poisson 到达、预热 cohort 填缓存、测量 cohort 排除统计、trace seed 101/202/303、
`scripts/gen_gc_tail_trace.py` 生成 CSV（列
`arrived_at,num_prefill_tokens,num_decode_tokens,session_id,block_hash_ids`）。
GPU 容量刻意小于前缀长度（8–16 blocks），使下层命中可控；分层命中率用
per-tier lookup/hit 计数审计，不依赖名义值。
