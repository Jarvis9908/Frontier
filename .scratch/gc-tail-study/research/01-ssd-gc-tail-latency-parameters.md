# 真实 SSD/RPS GC 长尾参数调研（票 01 findings）

> 状态：resolved（2026-08-05，主代理直接调研；公开资料 + 仓库既有文献整理）
> 用途：为 `gc_*` 参数族提供低/中/高三档 + 优化地板参数集，并给出映射到 Frontier
> 仿真参数的对照表。所有数值均为 **theory-only 假设**（无目标硬件实测），
> 报告结论禁止外推为真实硬件分位数。

## 1. 公开数据锚点

| # | 事实 | 数值 | 来源 | 置信度 |
| --- | --- | --- | --- | --- |
| G1 | NVMe 读平均延迟约 100µs；p99 约 200–500µs | mean≈100µs, p99=200–500µs | SSD-iq (VLDB 2025) | high |
| G2 | 持续写负载下 GC 触发后单次 I/O 延迟远超 100ms，劣化持续约 60s，且尖峰无法严格分割（前一个未完、后一个已到） | >100ms, ~60s window | FAST'21 Jiang et al. | high |
| G3 | GC 长尾幅度常见量级：中位 1–20ms，尾部数十 ms | 1–100ms | FAST'13 相关 GC pause 测量（仓库 `ssd-gc-long-tail-latency-design.md` §11 引用） | medium |
| G4 | GC 旁路（GC 与 FTL 解耦）可把 p99.99 长尾降低最高 25% | p99.99 -25% | GC Bypass (FITEE 2025) | medium |
| G5 | 有效页迁移削减类方案可使 GC 长尾 p99 降低 8%–83% | p99 -8%..-83% | Nie et al. 2025 | medium |
| G6 | WA 与超配关系：随机写 WA≈1/(1−u)，u 为有效数据占容量比 | u=0.7→WA≈3.3, 0.8→5, 0.9→10 | Dayan et al. (arXiv 1504.00229) | high |
| G7 | ZNS / host-aware GC 把 GC 决策交给主机，可降低长尾与 WA；分区粒度使单次回收更可控 | 幅度/频率可显著下降 | ZNS/TuneReset 2025 等 | medium |

## 2. 推荐参数档（theory-only）

| 档位 | 极端 stall 幅度 A（p99 量级） | 每 I/O 被阻塞概率 p（名义） | lognormal σ | 服务策略 | 对应硬件/工程假设 |
| --- | --- | --- | --- | --- | --- |
| baseline | 100 ms | 5e-4 | 1.0 | full_block | 高填充率 u≈0.8–0.9、无后台调度优化的企业盘（G2/G3） |
| low（幅度优化） | 30 ms | 5e-4 | 1.0 | full_block | 增大超配/后台 GC 错相 |
| medium（概率优化） | 100 ms | 1e-4 | 1.0 | full_block | 降低写放大与触发频率（u≈0.7，WA≈3.3） |
| 优化地板 | 10 ms | 1e-4 | 0.5–1.0 | full_block | ZNS/host-aware、GC 旁路、前台 I/O 优先级隔离（G4/G5/G7） |
| 理论极限地板 | 1 ms | 1e-5 | 0.5 | full_block | 假设长尾几乎消除的极端假设（仅机制研究） |
| off | 0 | 0 | - | - | 无 GC 对照（`enable_rps_gc=False`） |

用户 `docs/gc_potim.md` 原 6 行表格对应：baseline（100ms/5e-4）、幅度优化（10ms/5e-4）、
概率优化（100ms/1e-4）、概率+重算、整体优化（10ms/1e-4）、整体优化+重算。
本调研将「整体优化」锚定为 **10ms/1e-4**（同时落在 G4/G5/G7 可达区间内），
另加 3ms/1ms 两档作更激进的下探。

## 3. 概率换算（Frontier 触发机制）

名义每 I/O 阻塞概率 `p` 在 `full_block` 服务策略下等价于 **GC 忙占空比**：

```text
p ≈ E[stall] / T_cycle            （periodic：T_cycle = gc_interval_sec）
p ≈ E[stall] × GC_fire_rate      （write_volume：fire_rate = store_bytes / threshold）
```

换算定稿（票 04）：A = p99 stall 目标，`gc_lognormal_mu = ln(A) − 2.326σ`；
`gc_interval_sec = E[stall]/p`，`E[stall] = exp(mu + σ²/2)` ms。σ=1.0 时 E≈A×0.1611，
periodic 映射表（`gc_trigger_mode=periodic`）：

| A | p=5e-4 | p=1e-4 | p=1e-5 |
| --- | --- | --- | --- |
| 100 ms | interval=32.2 s | interval=161.1 s | interval=1610.6 s |
| 10 ms | interval=3.2 s | interval=16.1 s | interval=161.1 s |

注意：真实负载下到达与 GC 窗口相关性会偏离名义 p，报告中以 **observed
blocked 占比**（`ssd_gc_blocked_load_count / rps_load_count` 与
`gc_wait>0` 请求占比）为准，名义 p 仅作配置输入。

`write_volume` / `occupancy` 模式为**负载耦合模式**：写量/水位自然决定 GC 频率，
用于「命中率高→写量少→GC 少」与命中率耦合的真实性检验；正式因子实验用 periodic
解耦。

## 4. 映射到 Frontier `gc_*` 参数（explicit 模式）

```text
--analytical_multi_level_cache_config_enable_rps_gc
--analytical_multi_level_cache_config_gc_parameter_source explicit
--analytical_multi_level_cache_config_gc_trigger_mode periodic
--analytical_multi_level_cache_config_gc_interval_sec <A/p>
--analytical_multi_level_cache_config_gc_service_policy full_block
--analytical_multi_level_cache_config_gc_stall_mode lognormal
--analytical_multi_level_cache_config_gc_lognormal_mu ln(A)
--analytical_multi_level_cache_config_gc_lognormal_sigma <0.5|1.0|1.5>
--analytical_multi_level_cache_config_gc_random_seed <seed>
```

`degraded_bandwidth` 作为后台 GC 形态的对照：`gc_degraded_bandwidth_ratio=1-c`，
c 由 theory 档给出（0.2/0.35/0.5）。`theory` 模式（`gc_parameter_source=theory`）
由容量/带宽推导 stall 与阈值，作为自洽真实档。

## 5. RPS 聚合池多盘影响

- V4 池 = 96 盘、K3 池 = 192 盘；Frontier 按服务器聚合为单池账本，GC 为
  **per-server `SsdGcState`**（seed=42+server_id），GC 忙只作用于池账本
  `rps_read/rps_write`，不占 switch。
- 多盘错相对服务器池级长尾有平滑/放大两种效应（取决于 GC 是否并发触发），
  v1 不建模逐盘拓扑；机制实验建议 `rps_num_servers=1` 保证确定性，
  多服务器（如 4 台 + phase 错相）作为扩展实验。
- 单服务器 96–192 盘聚合后，单次 GC pass 的时长（B_gc/copy_bw）与池写量
  成正比；本调研档位以单盘文献锚点为参照，聚合效应按 `rps_pooling_efficiency`
  与 `gc_copy_bandwidth_gbps` 敏感性覆盖。

## 6. CPU(DRAM) 对照数量级

| 介质 | 平均延迟 | p99 尾部 | GC 长尾 | Frontier 对应 |
| --- | --- | --- | --- | --- |
| CPU DRAM | 50–100 ns（DDR5） | µs 级 | 无 | `cpu_capacity_gb>0`、`ssd/rps=0`、layerwise 同开 |
| 节点内 PCIe 拷贝 | ~1–10 µs/次 + 带宽项 | 几十 µs | 无 | `gpu_to_cpu_bandwidth_gbps` |
| NVMe（本地/池） | ~100 µs | 200–500 µs | 1–100 ms+（GC） | `ssd_*` / `rps_*` + `gc_*` |

结论：CPU 对照组是「无 GC、低且稳定时延」的掩码上限参照，用于量化
GC 长尾在 layerwise 掩盖体系中的**边际危害**。

## 7. 边界

- 无实测标定：所有 A/p/σ 为假设；获得目标盘实测后切 `gc_parameter_source=explicit`
  替换数值即可，机制代码不变。
- 本调研不承诺真实硬件分位数；报告固定携带 theory-only 标注。
