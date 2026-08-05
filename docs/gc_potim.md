# SSD GC 长尾时延 × RPS + Layerwise 异步 KV Load 在线推理服务影响研究 — 实验方案

> 状态：方案 v0.2（draft，合并票 01–07 已决议；待 P0–P3 运行后填充结果章节）
> wayfinder 地图：`.scratch/gc-tail-study/map.md`；日期：2026-08-05；分支：`codex/ssd`
> 结论边界：所有 GC 参数均为 **theory-only**（无实测标定），正式报告只做机制与趋势结论，
> 禁止外推真实硬件分位数；负载/SLO 数值除标注来源外均为可执行假设。
> 章节对应：本文件 §4 工作负载 = 票 03 引用“§6”；§5 GC 矩阵 = 票 04 引用“§8”；
> §6 策略 = 票 05 引用“§9”；§7 指标/SLO = 票 06 引用“§10”；§8 执行 = 票 07 引用“§12”。

## 0. 方案摘要

在 Frontier（co-location + `vllm_v1` + prefix caching + RPS 多级缓存 + layerwise 异步 load）
上仿真 DeepSeek-V4-Pro（64 NPU）与 Kimi-K3（128 NPU）× 配平昇腾 950PR 集群，回答：

- **Q1**：RPS 存储的 GC 长尾从“单次影响单个请求”升级到“频繁发生”时，是否劣化整体在线推理
  服务性能，甚至退化到不可用；
- **Q2**：降低长尾幅度、降低 GC 概率（或两者同时）相对不优化带来多少收益；当两者压到优化
  地板后，等待/重算（wait-vs-recompute）决策能否补回剩余损失。

| 维度 | 结论（推荐） |
| --- | --- |
| 系统 | co-location + vllm_v1 + prefix caching；RPS 主实验（rdma 主、staged 对照），CPU(DRAM) 对照组 |
| 模型 | V4-Pro（61 层，TP8×DP8，EP64）与 Kimi-K3（93 层，TP8×DP16，EP128），Ascend 950PR roofline（compute eff 0.35 / bw eff 0.7，FP8） |
| 负载 | 32K–1M 六档重尾；Poisson；W1 主场景（70% 负载，SHARED 60%+SESSION 30%+INDEP 10%，名义命中 0.7）；W2 命中率/介质；W3 负载敏感性；W4 机制验证 |
| GC 因素 | A∈{100,30,10,3,1}ms × p∈{0,1e-5,…,5e-2} × σ∈{0.5,1.0,1.5}；periodic 解耦主 + write_volume/occupancy/theory 耦合档 |
| 策略 | `always_wait`（baseline）/ `oracle_recompute`（上界）/ `threshold(α)`；层粒度决策 |
| 指标 | TTFT p50/p90/p95/p99/p99.9（按长度档）、SLO 达标率、吞吐、GPU bubble 比率、GC 审计、trace R1–R26 全量 debug 产物 |
| 执行 | P0 冒烟（~12 run）→ P1 单因素（~270 run）→ P2 全矩阵（~270 run）→ P3 统计；总预算 ~550 run（≈12+270+270），首批（P0+P1）≈280 覆盖 Q1/Q2 主体 |

## 1. 背景与机制

### 1.1 存算权衡与多级缓存

LLM 参数与 KV cache 持续增长，重算（recompute）成本昂贵，因此“存储换计算”：把 KV cache 写入
远端池化存储（RPS），命中时避免重算 prefill，优化 TTFT。HBM 容量有限，RPS 扩展容量；
layerwise 异步 load 让逐层 KV 传输与 prefill 计算在 DES 时间线上重叠，TTFT 逼近
`max(总 load, 总计算) + 流水线填充`。

### 1.2 GC 长尾如何暴露 GPU bubble

SSD GC 周期占用 NAND 介质，产生低频长尾时延。Frontier 已实现（`codex/ssd`）：

- `SsdGcState`（per-domain / per-RPS-server）状态机：写量/周期/占用率触发 → stall 抽样 →
  I/O 排队（`full_block`）或降速（`degraded_bandwidth`）；
- 因果链：RPS store 完成 → 写量累计 → GC pass → 窗口内 `rps_read`/`rps_write` 排队/降速 →
  load 等待进入 prefill 关键路径 → TTFT 尾部劣化；
- **layerwise 只掩盖带宽传输时间，不掩盖 GC 排队等待**（设计文档 §2.2；机制实验已验证：
  100ms full_block stall → 命中请求 TTFT 精确 +100ms，见 `docs/experiments/ssd_gc_comparison.md`）。

当单次 I/O 等待超出计算可掩盖的余量，prefill 计算链出现空闲，即 **GPU bubble**；频繁 GC 使
该现象放大，系统可能从 compute-bound 翻转为 I/O-bound。

## 2. 研究问题、可证伪假设与判定标准

### 2.1 Q1：频繁 GC 是否导致服务不可用

| 编号 | 假设 | 判定规则（接受） |
| --- | --- | --- |
| H1.1 | 单次 GC 长尾使受影响请求 TTFT 增量 ≈ 暴露的 `gc_wait`（layerwise 掩不掉） | 同 seed 对照下 `ΔTTFT ≈ gc_wait`（相对误差 < 5%） |
| H1.2 | GC 频率上升时：受影响请求比例与 TTFT p95/p99 单调上升；SLO 达标率单调下降；存在“临界频率” | 频率阶梯中 p95/p99 与达标率的拐点可识别（二阶差分变号），3-seed 一致 |
| H1.3 | 持续高频 GC 使服务退化到不可用 | 全局 SLO 达标率 < 90%，或相对 GC-off goodput 降幅 ≥ 50%（§7.2） |
| H1.4 | 长提示（512K–1M）对 GC 长尾更敏感（等待更难掩盖、排队放大更显著） | 按长度档分组的 `ΔTTFT/TTFT` 随长度档单调上升 |

### 2.2 Q2：优化收益与等待/重算补回

| 编号 | 假设 | 判定规则 |
| --- | --- | --- |
| H2.1 | 降低幅度 a% 的收益 ≈ 暴露等待减少量（非线性：被计算掩盖的部分不产生收益） | 幅度档 100→30→10→1ms 的 ΔTTFT 变化与解析暴露量对照（相对误差 < 10%） |
| H2.2 | 降低概率 p% 的收益 ≈ 受影响请求比例下降（近似线性） | 概率档 5e-4→1e-4→1e-5 的尾部指标相对变化 ≈ 比例因子 |
| H2.3 | 幅度+概率联合优化收益接近乘性（1-(1-a)(1-b)） | 联合档实测收益 ∈ 乘性预测 ± 20% |
| H2.4 | 优化地板（10ms/1e-4，理论极限 1ms/1e-5）下始终等待已接近无损失，重算决策只能补回排队放大部分 | 地板下 oracle/阈值策略的 SLO 达标率增益 ≤ 2pp 或相对 TTFT 增益 ≤ 5% |
| H2.5 | 在基线/高概率档，Oracle token 段重算优于始终等待；阈值策略可达 Oracle 大部分收益 | Oracle 相对等待的 TTFT/达标率增益显著（>5%）；阈值策略 ≥ Oracle 收益的 60% |

## 3. 仿真系统配置

### 3.1 架构约束（沿用 release guard）

`co-location` + `vllm_v1` + `enable_prefix_caching=True` + analytical 多级缓存；
不做 `pd-disaggregation` / `sglang` / AFD。

### 3.2 模型与集群拓扑

| 项 | DeepSeek-V4-Pro | Kimi-K3 |
| --- | --- | --- |
| 集群 | 64 NPU = 8 机 × 8 卡 | 128 NPU = 16 机 × 8 卡 |
| 并行 | TP8（机内）× DP8，EP64，PP1 | TP8（机内）× DP16，EP128，PP1 |
| 层 | 61（30×C4 + 31×C128，sparse-MLA + SWA + mHC） | 93（69 KDA + 24 Gated-MLA，Latent MoE） |
| KV 量级 | 584 B/token/rank 压缩布局；128-token 块全 replica ≈ 5.14 MB | MLA 1024 B/token × 24 层 + KDA 状态 ≈ 222 MiB/请求 + 前缀边界状态 |
| 设备 | Ascend 950PR（FP8 1P，计算效率 0.35，带宽效率 0.7，灵衢网络） | 同左 |

### 3.3 RPS 配平锚点（沿用 `rps-numerical-acceptance.md` 验收值）

| 链路 | V4 | K3 | Frontier 配置 |
| --- | --- | --- | --- |
| 单盘读/写 | 40/20 GB/s | 同左 | `rps_per_ssd_read/write_bandwidth_gbps=320/160` |
| 池 | 96 SSD，池读 3840 GB/s | 192 SSD，池读 7680 GB/s | `rps_ssds_per_server=96/192`、`rps_pooling_efficiency=1.0` |
| L1 switch | 有效 2867.2 GB/s | 有效 5734.4 GB/s | `l1_switch_bandwidth_gbps=32768/65536`、`l1_switch_efficiency=1.0`（0.7 由全局带宽效率施加） |
| DDR（staged） | 每节点 32 GB/s → 集群 256 | 512 | `gpu_to_cpu_bandwidth_gbps=256` |
| 传输模式 | **rdma 主实验**；staged 对照 | 同左 | `rps_io_mode=rdma/staged` |
| RPS GC | per-server `SsdGcState`，复用 `gc_*` 参数族；v1 主实验 `rps_num_servers=1` 保确定性 | 同左 | `enable_rps_gc=True` + `gc_*` |

### 3.4 缓存与运行时配置（正式实验默认值）

| 配置项 | 值 | 说明 |
| --- | --- | --- |
| `block_size` | 128 | 长上下文建议；1M token → 7,812 块 |
| GPU block pool | **刻意小于前缀长度（8–16 blocks）** | 使低层（RPS/CPU）命中可控、可观测 |
| RPS 容量 | 96×64 TiB / 192×64 TiB（默认单盘容量） | 近似无限 |
| CPU 对照 | `cpu_capacity_gb` 按与 RPS 命中场景等容量标定（建议 512 GiB–2 TiB） | SSD/RPS off |
| `enable_async_load` / `enable_layerwise_load` | true / true，`load_pipeline_depth=2` | 流水线 |
| `load_compute_interference_factor` | 0.0（主）；0.1/0.3 敏感性 | 保持纯重叠模型 |
| `enable_bandwidth_contention` | true | 配平场景 |
| `decode_cuda_graph_mode` | none | V4/K3 + GC 路径约束 |
| chunked prefill | on（`max_tokens_in_batch` 2048–4096，`long_prefill_token_threshold` 1024） | 真实 vLLM V1 长提示调度；P0 验证与 layerwise 兼容 |
| CC backend | `astra_sim_analytical`（16000/16000 Gbps） | 与 V4/K3 RPS 配方一致 |
| 全局 seed | 42（仿真）；trace seed 101/202/303；`gc_random_seed` 固定 | 确定性 |

## 4. 工作负载设计

（依据票 02/03 调研，findings：`.scratch/gc-tail-study/research/02-*.md`）

### 4.1 场景集（W1–W4）

| 场景 | 用途 | 长度混合 | 负载档 | locality | 名义命中率 |
| --- | --- | --- | --- | --- | --- |
| **W1 主场景** | RQ1/RQ2 主体 | 六档重尾 32K–1M（30/25/20/12/8/5%） | 70% | SHARED 60% + SESSION 30% + INDEP 10% | 0.7 |
| **W2 命中率/介质扫描** | 命中长度 × 介质 | 64K/256K 两档 + 1M 抽查 | 70% | 全 SHARED 模板 | {0, 0.4, 0.7, 0.9} |
| **W3 负载敏感性** | 系统压力 | 同 W1 | 40 / 90 / 110% | 同 W1 | 0.7 |
| **W4 机制验证** | P0 冒烟/回归 | 小 trace（≤8 请求） | 低 | 手工构造 GC 与 load 重叠 | 指定 |

### 4.2 trace 统一规格

- 列：`arrived_at,num_prefill_tokens,num_decode_tokens,session_id,block_hash_ids`；
- 每请求 `block_hash_ids` 数 = ceil(prefill/128)；共享前缀占 prompt **前 70% 块**（固定 block ID），
  私有后缀唯一 ID；SESSION 场景跨轮复用前缀；
- 解码长度 `lognormal(median=128, σ=0.5)` 截断 [16, 2048]；Poisson 到达；
- **预热 cohort 填缓存 + 测量 cohort 排除统计**；trace seed 101/202/303；
- 分层命中率用 per-tier lookup/hit 计数审计（`system_metrics.json`），不依赖名义值；
- 生成脚本：`scripts/gen_gc_tail_trace.py`。

## 5. GC 因素矩阵

（依据票 01/04 调研，findings：`.scratch/gc-tail-study/research/01-*.md`）

### 5.1 参数档位（theory-only）

| 档位 | 幅度 A | 名义概率 p | σ | 服务策略 | 硬件/工程假设 |
| --- | --- | --- | --- | --- | --- |
| off | 0 | 0 | - | - | `enable_rps_gc=False` 对照 |
| baseline | 100ms | 5e-4 | 1.0 | full_block | 高填充 u≈0.8–0.9、无后台优化（FAST'21 >100ms） |
| 幅度优化 | 30ms / 10ms | 5e-4 | 1.0 | full_block | 超配/错相缓解 |
| 概率优化 | 100ms | 1e-4 | 1.0 | full_block | 降 WA/触发频率（u≈0.7） |
| 优化地板 | 10ms | 1e-4 | 0.5–1.0 | full_block | ZNS/host-aware、GC 旁路（G4/G5/G7） |
| 理论极限 | 1ms | 1e-5 | 0.5 | full_block | 长尾几乎消除的极端假设 |

用户原 6 行表对应：baseline（100ms/5e-4）、幅度优化（10ms/5e-4）、概率优化（100ms/1e-4）、
概率+重算、整体优化（10ms/1e-4）、整体优化+重算；另加 3ms/1ms 下探。

### 5.2 概率→仿真参数换算（periodic 主控）

**约定（定稿）**：A = p99 stall 目标（极端尾值），lognormal 配置
`gc_lognormal_mu = ln(A) − q99·σ`（q99 = 2.326，σ 默认 1.0），使采样 stall 的 p99≈A；
名义 p = 每 I/O 阻塞概率，按忙占空比换算 `gc_interval_sec = E[stall] / p`，
其中 `E[stall] = exp(mu + σ²/2)` ms。σ=1.0 时 E[stall] ≈ A×0.1611，因此：

| A（p99 目标） | p=5e-4 | p=1e-4 | p=1e-5 |
| --- | --- | --- | --- |
| 100ms | 32.2s | 161.1s | 1610.6s |
| 10ms | 3.2s | 16.1s | 161.1s |

正式因子实验用 `gc_parameter_source=explicit` + `periodic` + `full_block` + `lognormal`
（`gc_lognormal_mu=ln(A)−2.326σ`、`gc_lognormal_sigma=σ`）解耦 A 与 p；
`write_volume` / `occupancy` / `theory` 为负载耦合档（命中率高→写量少→GC 少，验证耦合真实性）；
报告以 **observed blocked 占比**（`ssd_gc_blocked_load_count / rps_load_count`、
`gc_wait>0` 请求占比）为准，名义 p 仅作配置输入。

### 5.3 run 清单

- **Q1 频率阶梯**：A=100ms 固定，p ∈ {0, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2}（8 档）；
- **Q2 2×2+地板**：A∈{100,10} × p∈{5e-4,1e-4} 四格 + 地板 10ms/1e-4 + 理论极限 1ms/1e-5，
  每格 × 策略（wait / oracle / threshold）；
- **σ 敏感性**：0.5/1.0/1.5 单独扫描；**degraded_bandwidth** 对照（`gc_degraded_bandwidth_ratio=1-c`，
  c 由 theory 档 0.2/0.35/0.5 给出）；
- **run_id 约定**：

```text
{media}_{gc_off|A{amp}ms_p{p}}_sigma{σ}_policy{wait|recompute|threshold}_seed{s}
例：rps_rdma_gc_A100ms_p5e-4_sigma1.0_policy_wait_seed101
    cpu_gc_off_policy_wait_seed202
```

## 6. 等待/重算策略设计

（依据票 05 决议）

### 6.1 决策点与粒度

- 决策点：layerwise load 的**层粒度**（`KVCacheLoadStartEvent(layer_i)` 发出前）；
- 三档策略：`always_wait`（现行为）/ `oracle_recompute`（理想上界，已知剩余 stall 与重算成本）/
  `threshold(α)`（预测等待 > α×重算成本时放弃 load）；
- 重算成本 = 未缓存 token 的 prefill 计算时间；
- **P0 前提验证**：确认命中 prefill 计算按未缓存 token 缩减
  （检查 `num_prefill_tokens_cached` / `num_computed_tokens` 语义）；
  若命中不缩减计算，则策略退化为“始终重算”，该结论作为发现写入报告。

### 6.2 成本模型

```text
等待成本 W = 剩余 GC stall + 排队传输时长（full_block：stall + 传输）
重算成本 R = segment_prefill_compute_ms × α
决策：R < W 时重算（放弃该层 RPS 命中，不写低层）；否则等待
```

Oracle 用精确剩余 stall（上界）；阈值策略用可观测 `SsdGcState` 剩余时间（可实现）。

### 6.3 实现面（先反事实、后落地）

1. **trace 反事实上界（不改代码）**：从 `frontier_trace.jsonl` 的 `gc_wait`/load span 后处理，
   估计 oracle 收益；收益显著才落 scheduler 分支；
2. **scheduler 钩子**：在 load start 前加决策钩子（`SsdGcState.plan_io` 已返回 `gc_wait_ms`）；
   新增配置 `gc_wait_policy` / `gc_wait_recompute_ratio`；
3. **trace attrs**：`decision=wait|recompute`、`predicted_wait_ms`、`recompute_cost_ms`；
4. **粒度 v1**：逐层放弃 + 保留已加载层（小扩展）；回退方案为整请求放弃
   （复用现有 load 失败 recompute path）。

## 7. 指标、SLO 与 debug 产物

（依据票 06 决议）

### 7.1 指标字典

**请求级**：TTFT 分位（p50/p90/p95/p99/p99.9，按长度档分组）、TTFT 分解
（prefill / multi_level_load / layerwise total/overlap/serial）、TPOT、E2E、
`gc_wait_ms` / `gc_load_wait_ms` / `gc_store_wait_ms`。

**系统级**：吞吐（req/s、token/s）、SLO 达标率、`rps_gc` 统计（pass 数、stall 分位、
blocked load/store、extra ms、audit）、per-tier lookup/hit/evict、利用率
busy_time_percent、队列/账本峰值。

**GPU bubble 操作定义**：

```text
请求级：gc_load_wait_ms 中落在 prefill 关键路径的部分
批/副本级：trace 中 prefill_layer 链因 gc_blocked load span 造成的计算间隙之和
bubble_ratio = 暴露间隙 / (makespan × lanes)
由 scripts/analyze_gc_tail.py 从 frontier_trace.jsonl + metrics 推导
一致性检查：bubble_ratio ≤ 1 − busy_time_ratio；Σ 请求级暴露 ≈ 批级气泡（±容差）
```

### 7.2 SLO 与不可用判定

| 长度档 | TTFT p95 SLO | 长度档 | TTFT p95 SLO |
| --- | --- | --- | --- |
| 32K | 2.0s | 256K | 8.0s |
| 64K | 3.0s | 512K | 15.0s |
| 128K | 5.0s | 1M | 30.0s |

TPOT p95 < 150ms；总体达标阈值 **95%**；
「不可用」= 全局达标率 < **90%** 或相对 GC-off goodput 降幅 ≥ **50%**。

### 7.3 debug/可视化产物清单

| 产物 | 生成方式 | 用途 |
| --- | --- | --- |
| `config.json` | 自动 | 参数审计/复现 |
| `system_metrics.json` | `--metrics_config_write_metrics` | 系统/GC/审计指标 |
| `request_metrics.csv` / `batch_metrics.csv` / utilization CSVs | metrics flags | 请求/批/利用率 |
| `frontier_trace.jsonl` | `--metrics_config_enable_structured_trace` | span 因果、gc_wait 归因 |
| `frontier_stage_batch_ledger.jsonl` | `--metrics_config_store_frontier_stage_batch_ledger` | batch/stage 时序 |
| `export/perfetto_trace.json` | `python -m frontier.trace export --format perfetto` | 层 lane load vs compute、GC span |
| `export/speedscope_trace.json` / `spans.csv` / `events.csv` | `export --format all` | 时间线/表格 |
| `export/trace_report.html` | `python -m frontier.trace report` | 自包含 HTML 时间线+回放 |
| trace check | `python -m frontier.trace check`（R1–R26） | 不变量验证 |
| SQLite query | `python -m frontier.trace query` | 任意 SQL 抽查 |
| `run.log` | stdout 重定向 | 错误定位 |
| plots | `--metrics_config_store_plots` | 快速可视化 |

### 7.4 图表清单

| # | 图 | 数据源 | 问题 |
| --- | --- | --- | --- |
| G1 | TTFT CDF/分位（GC off vs 各档，按长度档） | request_metrics | Q1 劣化形态 |
| G2 | p95/p99/达标率 vs p 曲线 | summary_wide | Q1 临界频率 |
| G3 | SLO 达标率热图（A × p，含 6 行矩阵） | summary_wide | Q2 收益面 |
| G4 | GPU bubble 比率对比（off/base/高频/地板/策略） | trace 派生 | Q1/Q2 机制 |
| G5 | 代表性请求 waterfall（prefill_layer vs load vs ssd_gc） | Perfetto/CSV | 定位等待 |
| G6 | GC 事件时间线 + 队列深度（per server） | trace/ledger | 正确性 |
| G7 | RPS vs CPU(DRAM) 对照（同命中率/负载） | request_metrics | 介质对比 |
| G8 | 长度档敏感性（ΔTTFT/TTFT by L1–L6） | summary_wide | H1.4 |
| G9 | 策略对比（wait vs oracle vs threshold）收益表/图 | summary_wide | H2.4/H2.5 |
| G10 | theory 审计守恒（expected vs observed GC、stall×copy_bw） | rps_gc_audit | 参数自洽 |

## 8. 实验执行计划

（依据票 07 决议）

### 8.1 阶段与规模

| 阶段 | 内容 | 规模（估算） | 验收 |
| --- | --- | --- | --- |
| **P0 冒烟** | W4 小 trace + V4：GC 事件与 layerwise 交互、chunked prefill 兼容、命中计算缩减前提、在线终止/死锁、trace check | ~12 run | 因果链成立；R1–R26 全绿；GC-off 零 diff；死锁回归通过 |
| **P1 单因素** | Q1 频率阶梯（8 档×模型×seed×介质）~96；幅度扫描 ~30；W2 命中率×介质 ~144 | ~270 run | 单调性/趋势与解析预期一致 |
| **P2 全矩阵** | Q2 2×2+地板 ~144；threshold 扫描 ~18；staged/rdma A/B ~24；theory 耦合 ~36；W3 负载敏感性 ~48 | ~270 run | 全部跑通；summary_wide.csv 生成 |
| **P3 统计** | 头条单元 3-seed matched、bootstrap CI、图 G1–G10 | 复用+汇总 | 假设判定（§2） |

总预算约 **550 run**（P0 ≈12 + P1 ≈270 + P2 ≈270）；**首批（P0+P1）≈ 280 run**
覆盖 Q1/Q2 主体。

### 8.2 运行预算与并发

- 单次 ≤ 15 min（roofline + 500 请求/60 min 仿真时间）；超时 30 min 重试 1 次；
- 批量 run 仅开 metrics（不开 trace）；每 (model, media, GC 档) 单元 1 run 开结构化 trace+check，
  另选 ~10 个代表 run 导出 Perfetto/HTML；
- 本机 2–4 并发 worker；失败重试幂等（run_id 覆盖）；
- 低频档（I≥1000s）仿真时长 ≥ 3×I 或保证 ≥ 20 次 GC pass、≥ 100 blocked I/O 事件。
- **事件量控制**：layerwise 事件 ≈ 请求数 × 前缀块数 × 层数（64K≈512×61≈3.1 万/请求、
  1M≈7812×61≈47.6 万/请求）；主矩阵用 64K/128K，512K/1M 只做 10–20 请求抽查；
  若需全量 1M 主实验，先实现“按层合并多块为单事件”的 load 事件优化。

### 8.3 验证门禁

1. `enable_rps_gc=False`（含 `enable_ssd_gc=False`）与基线输出零 diff（同 seed）；
2. `frontier.trace check` R1–R26 全绿（代表性 run）；GC 因果断言 ΔTTFT ≥ gc_wait；
   layerwise 掩不掉 GC 等待；
3. 解析对照：layerwise `TTFT = max_i(L_i + Σ_{j≥i} C_j)` 在无 GC 对照成立（<1% 容差）；
4. 在线模式终止/死锁回归：复用 `outputs/debug_ssd_deadlock.py` 与 `outputs/rps_diag.log`
   的「Sequential simulation ended with non-empty scheduler state」复现，P0 修复或绕过后方可进 P1；
5. theory 守恒：`sum(stall)×copy_bw ≈ (WA-1)×store_bytes`；
6. 字节口径（A'）：RPS 共享账本 = TP×per-rank；节点链路 = ranks_per_node×per-rank。

### 8.4 输出目录与脚本

```text
outputs/gc_tail_study/{model}/{scenario}/{run_id}/
  config.json  system_metrics.json  request_metrics.csv  batch_metrics.csv
  frontier_trace.jsonl  frontier_stage_batch_ledger.jsonl  export/  run.log
outputs/gc_tail_study/summary_wide.csv
```

| 脚本 | 职责 |
| --- | --- |
| `scripts/gen_gc_tail_trace.py` | 按 §4 规格生成 trace（seed、长度、locality、命中率模板） |
| `scripts/run_gc_tail_study.py` | 单 run 封装（frontier.main + 门禁） |
| `scripts/sweep_gc_tail_study.py` | 矩阵编排（场景×因素×seed、超时重试） |
| `scripts/analyze_gc_tail.py` | bubble/分位/SLO/图/报告片段 |

## 9. 分析与统计方法

- **matched-seed**：同一 trace/seed 下 GC on/off、策略 A/B 逐请求配对；
- **bootstrap 95% CI**：分位与达标率（≥500 resamples）；
- **归因**：请求级 `gc_wait_ms` 直接归因；bubble 按 §7.1 推导并校验
  `Σbubble ≥ GC-attributed wait`；
- **分组**：长度档 × 命中率 × 介质 × 负载档；效应量用相对变化；
- **临界频率**：达标率 vs log(p) 分段线性拟合，拐点即临界；3-seed 一致；
- **敏感性**：σ、degraded、多 server 相位（扩展）、theory 三档。

## 10. 报告结构与验收

运行完成后本文件扩展为《实验方案 + 研究报告》：

| 章 | 内容 | 验收 |
| --- | --- | --- |
| 0 摘要 | 定性结论 + 关键定量表 | 每个结论可回溯图/表编号 |
| 1 背景与机制 | 存算权衡、layerwise 掩盖边界、GC→GPU bubble 因果链 | 引用机制实验与 trace 证据 |
| 2 模型与验证 | V4/K3 配置、RPS/GC/layerwise 机制、R1–R26、字节口径、解析对照 | 验证节全过 |
| 3 实验设计 | 工作负载、GC 矩阵、对照、策略、指标 | 与 §3–§9 一致 |
| 4 Q1 结果 | 劣化曲线形态、临界频率、是否不可用 | 回答“劣化到不可用”的定性+定量判定 |
| 5 Q2 结果 | 幅度/概率/联合收益百分比表；地板行为；重算补回比例 | 收益表 + H2.4/H2.5 判定 |
| 6 CPU(DRAM) 对照 | 同命中率/负载下介质尾部分布 | 量化 GC 长尾边际危害 |
| 7 结论与理论边界 | theory-only 声明、参数假设表、外推禁令 | 无未标注假设 |
| 8 复现说明 | 命令、配置、seed、run_id、产物位置 | 一键复现 |
| 附录 | 参数档、trace 规格、GC 审计样例 | — |

## 11. 开放决策点（待用户确认）

1. **SLO/不可用阈值**（§7.2）：95% 达标阈值、90%/50% 不可用判据是否可接受；
2. **负载与 locality 比例**（§4.1）：W1 六档占比与 60/30/10 locality 比例；
3. **GC 档位**（§5.1）：A/p/σ 按文献区间是否合适（3ms/1ms 下探是否保留）；
4. **重算粒度与 α**（§6）：层粒度；α∈{0.5,1.0,2.0}；
5. **staged 是否保留正式对照**：验收推荐 rdma；
6. **运行预算**：~550 run（首批 P0+P1 ≈280）是否可接受；
7. **重算落地方式**：先 trace 反事实上界，收益显著再落 scheduler 钩子（推荐顺序）。

## 12. 附录：命令模板

### A. V4 RPS + GC（rdma，主实验）

> 注意：现有 `deepseek_v4_pro_ascend_rps.sh` 尚未暴露 `enable_rps_gc` / `gc_*`
> 参数且不转发额外参数，正式执行由 `scripts/run_gc_tail_study.py` 直接调用
> `frontier.main`（或先给示例脚本增加 `ENABLE_RPS_GC` 等环境变量）。

```bash
export PYTHONPATH=$PWD
python -m frontier.main \
  --simulation_mode online --sys_arch co-location \
  --cc_backend_config_type astra_sim_analytical \
  --cluster_config_num_replicas 1 \
  --replica_config_model_name deepseek-ai/DeepSeek-V4-Pro \
  --replica_config_device ascend_950pr \
  --replica_config_network_device ascend_950pr_lingqu \
  --replica_config_attn_tensor_parallel_size 8 \
  --replica_config_attn_data_parallel_size 8 \
  --replica_config_moe_expert_parallel_size 64 \
  --replica_config_total_expert_num 384 --replica_config_router_topk 6 \
  --replica_scheduler_config_type vllm_v1 --decode_cuda_graph_mode none \
  --vllm_v1_scheduler_config_block_size 128 \
  --vllm_v1_scheduler_config_num_blocks 16 \
  --vllm_v1_scheduler_config_enable_prefix_caching \
  --request_generator_config_type trace_replay \
  --trace_request_generator_config_trace_file outputs/gc_tail_study/traces/w1_v4_seed101.csv \
  --trace_request_generator_config_max_tokens 1050000 \
  --execution_time_predictor_config_type theoretical \
  --theoretical_execution_time_predictor_config_compute_efficiency 0.35 \
  --theoretical_execution_time_predictor_config_bandwidth_efficiency 0.7 \
  --theoretical_execution_time_predictor_config_precision fp8 \
  --multi_level_cache_config_type analytical \
  --analytical_multi_level_cache_config_cpu_capacity_gb 0 \
  --analytical_multi_level_cache_config_ssd_capacity_gb 0 \
  --analytical_multi_level_cache_config_rps_ssds_per_server 96 \
  --analytical_multi_level_cache_config_rps_io_mode rdma \
  --analytical_multi_level_cache_config_l1_switch_bandwidth_gbps 32768 \
  --analytical_multi_level_cache_config_l1_switch_efficiency 1.0 \
  --analytical_multi_level_cache_config_rps_buffer_pool_mb 256 \
  --analytical_multi_level_cache_config_enable_async_load \
  --analytical_multi_level_cache_config_enable_layerwise_load \
  --analytical_multi_level_cache_config_load_pipeline_depth 2 \
  --analytical_multi_level_cache_config_bandwidth_efficiency 0.7 \
  --analytical_multi_level_cache_config_cache_domains_per_replica 8 \
  --analytical_multi_level_cache_config_cache_domain_assignment session_hash \
  --analytical_multi_level_cache_config_enable_rps_gc \
  --analytical_multi_level_cache_config_gc_parameter_source explicit \
  --analytical_multi_level_cache_config_gc_trigger_mode periodic \
  --analytical_multi_level_cache_config_gc_interval_sec 32.2 \
  --analytical_multi_level_cache_config_gc_service_policy full_block \
  --analytical_multi_level_cache_config_gc_stall_mode lognormal \
  --analytical_multi_level_cache_config_gc_lognormal_mu 2.27917 \
  --analytical_multi_level_cache_config_gc_lognormal_sigma 1.0 \
  --analytical_multi_level_cache_config_gc_random_seed 101 \
  --vllm_v1_scheduler_config_enable_chunked_prefill \
  --vllm_v1_scheduler_config_max_tokens_in_batch 4096 \
  --vllm_v1_scheduler_config_long_prefill_token_threshold 1024 \
  --metrics_config_output_dir outputs/gc_tail_study/v4/w1 \
  --metrics_config_run_id rps_rdma_gc_A100ms_p5e-4_sigma1.0_policy_wait_seed101 \
  --metrics_config_write_metrics \
  --metrics_config_store_request_metrics \
  --metrics_config_store_batch_metrics \
  --metrics_config_store_utilization_metrics \
  --metrics_config_store_token_completion_metrics \
  --metrics_config_enable_structured_trace \
  --metrics_config_structured_trace_check_fail_on_error
```

（A=100ms → p99 目标：`gc_lognormal_mu=ln(100)−2.326×1.0=2.27917`；
概率 5e-4 → `gc_interval_sec=E[stall]/p≈32.2s`，见 §5.2。）

### B. K3 RPS + GC

同 A，替换为 K3 参数：`moonshotai/Kimi-K3`、`attn_data_parallel_size=16`、
`moe_expert_parallel_size=128`、`total_expert_num=896`、`router_topk=16`、
`rps_ssds_per_server=192`、`l1_switch_bandwidth_gbps=65536`、
`cache_domains_per_replica=16`。

### C. CPU(DRAM) 对照组

```bash
--analytical_multi_level_cache_config_cpu_capacity_gb 1024 \
--analytical_multi_level_cache_config_ssd_capacity_gb 0 \
--analytical_multi_level_cache_config_rps_ssds_per_server 0 \
--analytical_multi_level_cache_config_enable_async_load \
--analytical_multi_level_cache_config_enable_layerwise_load
```

（不传 `enable_rps_gc`/`enable_ssd_gc`；CPU 介质无长尾，为“无长尾上界”对照。）

### D. 验证与导出

```bash
python -m frontier.trace check  outputs/gc_tail_study/v4/w1/<run_id>
python -m frontier.trace export outputs/gc_tail_study/v4/w1/<run_id> --format all
python -m frontier.trace report outputs/gc_tail_study/v4/w1/<run_id>
python -m frontier.trace query outputs/gc_tail_study/v4/w1/<run_id> \
  "SELECT layer_id, ts_ms, dur_ms FROM spans WHERE name='kv_cache_load' ORDER BY ts_ms"
```

### E. 参考索引

- `docs/roadmap/ssd-gc-long-tail-latency-design.md`、`ssd-gc-theory-mode-design.md`
- `docs/roadmap/rps-multi-level-cache-design.md`（D11 RPS GC、R25/R26）、`rps-numerical-acceptance.md`
- `docs/roadmap/layerwise-kv-load-design.md`（R10–R13）
- `docs/roadmap/deepseek-v4-kimi-k3-simulation-design.md` / `-numerical-acceptance.md`
- `docs/experiments/ssd_gc_comparison.md`、`scripts/sweep_ssd_gc.py`
- 地图与票：`.scratch/gc-tail-study/`
