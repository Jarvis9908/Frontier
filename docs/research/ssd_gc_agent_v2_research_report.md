# SSD GC 长尾对 Agent 长上下文推理服务的影响与 GC 优化收益：Frontier v2 仿真研究完整报告

> 日期：2026-08-07　版本：v1.0（基于 140 个 run 的完整成果）
> 数据与产物：`outputs/experiments/ssd_gc_longtail_v2/`；图：`docs/experiments/figures/`
> 配套文档：设计 `docs/experiments/ssd_gc_longtail_online.md` §13；机理综述 `docs/research/ssd_gc_kv_cache_impact.md`

## 摘要

Agent 长输入短输出（长上下文、高前缀命中、短输出）正成为 LLM 推理的主导负载形态，其 KV cache 大量驻留于 SSD/远程存储池，SSD 垃圾回收（GC）的长尾停顿因此直接落在 KV 读取路径上。本研究报告基于 Frontier 离散事件仿真器（DeepSeek-V4-Pro / Kimi-K3 理论 roofline、co-location + vllm_v1 + 多级 KV cache + layerwise 异步加载），完成 140 个配对仿真 run，系统回答两个问题：

- **Q1**：GC 长尾是否造成可观察的服务劣化？成立区间在哪里？
- **Q2**：优化 GC（降低极端概率 p、极端幅度 M）带来多少可量化收益？

主要发现：(1) GC 效应随 (p,M) 单调放大，且在短上下文（32K–64K）与强 GC（p=1e-1、M=1000ms）交汇处最严重——V4 32K 的 warm 请求 ΔTTFT 中位数达 **31.3s**（正常服务 ~0.2s），goodput 从 100% 降至 91.3%；(2) 临界曲线随上下文长度右移：32K 在 (1e-2,100ms) 即开始可见，1M 需要 (1e-1,1000ms) 才达到边缘可见（p99 比率 1.11），机理是 warm 每层计算时间随长度增大（3ms→116ms）吸收停顿；(3) 优化收益在可观察区间显著——从 (1e-1,1000ms) 优化到极限档 (1e-4,10ms)，V4 每 warm 请求节省 21–31s、等效 NPU 利用率从 54.6% 恢复到 100%；但 realistic 长尾（p=5e-4、M=100ms）本身无可见影响，继续优化收益≈0；(4) 收益构成不对称：概率优化（p 降 10×）贡献 20–30s，幅度优化（M 1000→100）仅 0–3s。

结论：**GC 对推理服务的影响是条件性的**——是否存在、以及优化 GC 是否值得，取决于系统实际所处的 (p,M) 区间与上下文长度；本报告给出了该条件的量化临界曲线。

## 1. 研究背景与动机

### 1.1 Agent 负载的存储化趋势

- Coding agent（Claude Code / Codex）会话上下文中位数约 86K–123K token、输出中位数约 252 token，前缀缓存命中率 token 加权 95.7%、用户发起步骤 84.4% [TraceLab, arXiv:2606.30560]；Claude Code 连续调用命中 85–97%，swarm 场景 97.2%，缓存读/写比约 11.7:1（写一次、读多次）[Dynamo agentic-inference digest]。
- 高命中 + 长上下文意味着：计算只发生在少量新 token 上，而 KV 数据大量从低层存储读取——**存储读取路径成为 TTFT 的关键路径**。

### 1.2 SSD GC 长尾

- NAND 写前擦除约束使 SSD 必须做垃圾回收；GC 期间请求被阻塞，实测延迟可远超 100ms、劣化持续约 60s，RAID/池化场景进一步放大（GC 盘 P999 高 23×）[FusionRAID, FAST'21]。
- GC 造成 90–99.99 百分位的"性能悬崖"；主动 GC（PreGC）、GC 解耦（GC bypass，p99.99 −25%）、多租户 GC 调度（iGC，p99 −46%）等优化已被证明有效——**这些优化收益是本研究 Q2 的现实依据**。

### 1.3 为什么需要因果链实验

推理服务是否真的受 GC 影响、影响多大、优化值不值，取决于：(a) GC 停顿是否落在关键路径（KV 读取）；(b) 停顿是否被计算/流水线掩盖；(c) 停顿频率 × 单次幅度是否达到可观察量级。这些问题无法仅靠硬件测量回答，需要端到端仿真给出可量化的临界条件。

## 2. 理论基础与对齐验证

### 2.1 暴露公式与四个区间

对 warm（前缀命中）请求：

```
C_i ≈ f·(1−h)·S_cold / N        # 每层计算（f≈0.43 为实测系数）
L_i ≈ h·L·ρ·N / BW_eff          # 每层加载（远小于 C_i，带宽充裕时）
exposed ≈ max(0, M − α·C_i)     # 单次停顿暴露（α≈1，Phase 0 验证）
λ_s = N·p                        # 每请求期望停顿次数
```

由此得到四个影响区间：**掩蔽区**（S ≤ C_i，无影响）、**尾延迟区**（S > C_i 但事件稀疏）、**排队放大区**（高利用率下车队效应）、**不可用区**（goodput 下降）。Phase 0 确定性注入验证：预测 ΔTTFT=5.92s vs 实测 5.93s。

### 2.2 Frontier 与 vLLM 的对齐验证

- **计算路径**：理论 roofline 已覆盖 V4 稀疏 MLA（CSA/C128/SWA、压缩 KV）与 K3 KDA/Gated-MLA、FP4 latent MoE、共享专家、门控；已知近似（逐层字节均匀化、latent MoE 折叠、MTP 排除）记录在案。
- **通信路径**：per-layer 仅 TP all-reduce + prefill DP all-reduce；co-location 路径未建模 EP all-to-all dispatch/combine（`expert_parallel_communication_time` 恒 0）。量级评估：prefill 每层 +0.6%–3%、decode 每步 +0.5%–5%，不改变掩蔽方向。
- **命中省计算语义**：执行批次使用 `num_new_tokens = num_prefill_tokens − cached_tokens`，与 vLLM APC 语义一致（实证：v1 数据 warm 128K TTFT 2.06s vs 冷 41.3s）。
- **执行期修复**：定位并修复 vllm_v1 孤儿 pending-load 死锁（`_cleanup_orphaned_pending_loads` + 空队列有界恢复），最小复现 6 请求即可触发；修复后 Phase 0 与全矩阵 0 死锁。

## 3. 实验设计

### 3.1 仿真基线

- `co-location` + `vllm_v1` + prefix caching + analytical 多级缓存（RPS-only、layerwise、async、rdma）；理论 roofline；DeepSeek-V4-Pro（64 NPU，61 层）与 Kimi-K3（128 NPU，93 层）；`decode_cuda_graph_mode=none`；SSD 峰值带宽锚点固定读 40 / 写 20 GB/s。

### 3.2 工作负载

- 长度 32K/64K/128K/256K/512K/1M；命中率 h95（h85 敏感性）；输出 256 token；Poisson 到达，QPS 按实测 busy 利用率二阶标定 {50,75,90}%；trace 三级前缀 + 文档组先冷后热（warm 占比 77–87%）。

### 3.3 GC 参数与判定指标

**GC 参数测试范围（方位）**

| 维度 | 参数/取值 | 状态 |
| --- | --- | --- |
| 停顿模式 | `mixture`（逐 I/O 概率 p、幅度 M）为主；`lognormal`/`structured_jitter` 作 Phase 0 对照 | 已执行 |
| 极端概率 p | 1e-4（极限优化档）、5e-4（realistic 边界）、1e-2、1e-1（主网格） | 已执行 |
| 极端幅度 M | 10 ms（极限档）、100 ms（弱档/边界）、500 ms、1000 ms（主网格） | 已执行 |
| 固定开销 | `gc_fixed_overhead_ms=10` ms/次 pass | 已执行（全 cell） |
| 触发方式 | `periodic`（按 run 时长换算，默认 30 次/run）；`write_volume`（阈值 1/5/20/100 GB） | periodic 已执行；write_volume 待跑（D 臂） |
| 服务/优先级 | `full_block`、`reads_first` | 已执行 |
| 随机种子 | `gc_random_seed` = workload seed（独立分离） | 已执行 |
| 存储服务器 | 1 台；4 台（多租户共享尾延迟） | 1 台已执行；4 台待跑 |
| 带宽效率 | 0.7；0.5/0.9 | 0.7 已执行；0.5/0.9 待跑 |
| SSD 峰值带宽 | 读 40 / 写 20 GB/s（设计锚点，不可更改） | 全 cell |
| 参数来源 | theory-only（基于 SSD 文献量级设定，未经实测标定） | 结论为机制与趋势级 |

- 判定：配对 ΔTTFT（同 trace/seed/QPS，按 Request Id 配对）、warm/cold 分层、暴露率（Δ > M 的严格阈值）、p99 比率、相对 goodput（1.5× 基线 warm p99）、等效 NPU 利用率（GC/无 GC 的 tokens/s 比）。

### 3.4 执行

| 阶段 | cells | 状态 |
| --- | ---: | ---: |
| v2_gc_grid（主网格） | 60 | 60/60 ok |
| v2_boundary（realistic 边界） | 24 | 24/24 ok |
| v2_gc_grid_sens（h85 + u50/u75） | 28 | 28/28 ok |
| v2_u90_verify（强 GC × u50/u90） | 16 | 16/16 ok |
| v2_opt_pairs（极限优化档） | 12 | 12/12 ok |
| 合计 | 140 | 140/140 ok |

### 3.5 仿真集群网络拓扑

本实验模拟的是**单引擎 co-location 部署**：一个推理引擎独占一组 NPU，KV cache 低层全部放在远程存储池（RPS），GPU KV 容量被刻意压小（约 2 个并发请求），迫使 prefix 溢出到 RPS——这是本研究的前提（GC 停顿作用于 RPS 读路径）。

**DeepSeek-V4-Pro（64 NPU）**

| 维度 | 配置 |
| --- | --- |
| 节点/算力 | 8 节点 × 8 NPU = 64 NPU；PP1 × (Attn_TP8 × Attn_DP8) × (MoE_TP1 × MoE_EP64)；61 层 |
| 机内/机间网络 | intra/inter 16000 Gbps（≈2 TB/s），RDMA |
| RPS 存储池 | 1 台存储服务器 × 96 SSD；每 SSD 读 40 / 写 20 GB/s（锚点）；池聚合读 3840 / 写 1920 GB/s |
| L1 交换机 | 32768 Gbps（≈4096 GB/s），有效 2867.2 GB/s（×0.7 效率） |
| 缓存域 | 8 个（session_hash 映射）；CPU/SSD 层关闭，RPS-only |
| GPU KV | block=128 token；num_blocks 512–16384（按长度 32K–1M），容量 ≈2 并发请求 |
| 加载管线 | layerwise 逐层加载 + 管道深度 2 + async；rdma 主、staged 对照；带宽效率 0.7 |
| KV 字节 | 584 B/token/层（稀疏 MLA + SWA + 压缩 KV），全模型 ≈40 KB/token |

**Kimi-K3（128 NPU）**

| 维度 | 配置 |
| --- | --- |
| 节点/算力 | 16 节点 × 8 NPU = 128 NPU；PP1 × (Attn_TP8 × Attn_DP16) × (MoE_EP128)；93 层（69 KDA + 24 Gated-MLA） |
| 网络 | intra/inter 16000 Gbps，RDMA |
| RPS 存储池 | 1 台服务器 × 192 SSD；池聚合读 7680 / 写 3840 GB/s |
| L1 交换机 | 65536 Gbps（≈8192 GB/s），有效 5734.4 GB/s |
| 缓存域 | 16 个；RPS-only |
| KV 字节 | MLA 1024 B/token/层 + KDA 循环/卷积状态 ≈22 MiB/请求 + 边界状态 |

**字节计费（A'）**：节点链路上按 `ranks_per_node = world_size/(replicas×domains)` 计费（V4=8、K3=8），存储池/交换机台账按全副本字节计费；带宽争用与效率（0.7）作用于池、PCIe 与交换机台账。

## 4. 结果

### 4.1 QPS 利用率标定（验证通过）

| 组合 | u50 实测 | u75 实测 | u90 实测 |
| --- | ---: | ---: | ---: |
| V4 32K | 53.5% | 76.3% | 89.0% |
| V4 128K | 50.1% | 70.8% | 82.1% |
| K3 32K | 52.5% | 75.5% | 88.4% |
| K3 128K | 50.9% | 72.6% | 84.5% |

### 4.2 Q1：主网格（h95；ΔTTFT 单位 ms，warm 请求）

![相对 TTFT 膨胀（线性，%）——GC 强度 × 长度（绿虚线=极限优化≈0）](../experiments/figures/fig1_critical_curve.png)

![相对 TTFT 膨胀热力图（线性 0–160%，末行=极限优化≈0）](../experiments/figures/fig2_p99_ratio_heatmap.png)

![V4 warm TTFT ECDF（线性轴）：强 GC 右移，1M 位移最小，弱 GC/极限优化重合](../experiments/figures/fig3_ecdf.png)

![warm 暴露率（绿虚线=极限优化）](../experiments/figures/fig4_exposure.png)

**DeepSeek-V4-Pro（代表性行）**

| 长度 | (p,M) | Δp50 | Δp99 | p99 比率 | 暴露率 | goodput |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | (1e-2,100) | 400 | 797 | 1.014 | 0.83 | 100% |
| 32K | (1e-2,1000) | 3,075 | 7,816 | 1.038 | 0.91 | 100% |
| 32K | (1e-1,1000) | **31,271** | 51,530 | **1.673** | 0.95 | **91.3%** |
| 128K | (1e-2,1000) | 2,015 | 6,270 | 1.010 | 0.92 | 100% |
| 128K | (1e-1,1000) | 28,760 | 55,822 | 1.056 | 0.96 | 100% |
| 1M | (1e-2,1000) | 775 | 12,828 | 1.016 | 0.78 | 100% |
| 1M | (1e-1,1000) | 21,407 | 90,297 | 1.110 | 0.86 | 100% |

**Kimi-K3（代表性行）**

| 长度 | (p,M) | Δp50 | Δp99 | p99 比率 | 暴露率 | goodput |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | (1e-1,1000) | 27,354 | 67,600 | 1.070 | 0.96 | 100% |
| 128K | (1e-1,1000) | 21,655 | 38,565 | 1.016 | 0.93 | 100% |
| 1M | (1e-1,1000) | 255 | 53,137 | 1.001 | 0.25 | 100% |

（完整 48 行表见 `outputs/experiments/ssd_gc_longtail_v2/report_v2_grid_boundary.md`。）

**关键读数**：效应随 (p,M) 单调放大；短长度 × 强 GC 最严重；1M 仅在最强参数下边缘可见（比率 1.11），符合"每层计算吸收停顿"的理论预测。

### 4.3 realistic 边界（p=5e-4, M=100ms）

V4/K3 × 32K/128K × 3 seeds：p99 比率≈1.0、暴露率 0–4%——**真实长尾参数下 GC 对整体服务无可见影响**（与 v1 一致，是诚实边界而非实验失败）。

### 4.4 敏感性

- **h85 vs h95**：无本质差异（V4 32K Δp50=2.9s、128K=0.77s、256K=3.3s），排除命中率假设造成的假象。
- **u50/u75 vs u90**（(1e-2,1000)）：Δp50/Δp99 几乎相同（V4 32K≈3.1s、128K≈2.0s）——该强度下劣化由**每请求直接暴露**主导，利用率不放大。

### 4.5 u90 验证组（(1e-1,1000) × {u50,u90}）

- V4 32K：u50 Δp50=31.3s vs u90 30.3s——**Δp50 不随利用率放大**（直接暴露主导）；u90 基线高方差使部分单元格 p50 配对不稳定，d99 稳定。
- 实测利用率 u50=50–54%、u90=82–89%，二阶标定有效。
- **"u90 车队放大"主张在当前样本量下证据不足**，报告如实陈述（可用 d99 作为稳健尾指标）。

### 4.6 Q2：GC 优化收益

![GC 优化效果（统一尺度 0–35s）：竖线跨度 = 每 warm 请求可节省的 TTFT](../experiments/figures/fig7_optimization_dumbbell.png)

![Q2 相对降幅：强档 → 部分优化 → 极限优化](../experiments/figures/fig9_relative_reduction.png)

![Q2 优化收益百分比热力图（行=各 GC 状态，列=长度，数值=该状态优化到极限档 (1e-4,10ms) 的收益占同负载 no-GC 基线 warm TTFT p50 的 %；末行=极限档基线）](../experiments/figures/fig10_opt_benefit_pct.png)

**收益（Δp50 节省，s/请求；极限档 = (1e-4,10ms)）**

| 模型 | 长度 | 强→极限 | 弱→极限 |
| --- | --- | ---: | ---: |
| V4 | 32K | **31.26** | 0.39 |
| V4 | 128K | 28.75 | 0.06 |
| V4 | 1M | 21.40 | 0.31 |
| K3 | 32K | 27.34 | 0.43 |
| K3 | 128K | 21.64 | 0.14 |

**收益百分比（占同负载 no-GC 基线 warm TTFT p50）**

| 模型 | 32K | 64K | 128K | 256K | 512K | 1M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V4 | **152.4%** | 85.1% | 29.8% | 15.4% | 17.4% | 12.0% |
| K3 | 30.5% | 22.5% | 12.7% | 0.7% | 0.1% | ≈0 |

- **极限优化档实测**：warm Δp50≈10ms（`gc_fixed_overhead_ms=10` 建模固定开销，`ssd_gc_extreme_io_count=0`）、warm p50 比率=1.00、goodput 100%——分布上不可见。
- **收益构成不对称**：概率优化贡献 20–30s，幅度优化仅 0–3s——**治理停顿发生频率比压低单次停顿时长更有效**（在可观察区间）。
- **收益是条件性的**：系统接近掩蔽时（弱档→极限档）边际收益骤减（V4 32K 仅 0.39s）；realistic 边界本身无影响。
- **收益百分比解读**：V4 32K 的优化收益相当于基线 warm TTFT 的 152%（即把强 GC 造成的 1.52 倍额外等待全部消除），随长度衰减到 1M 的 12%；K3 长档（256K–1M）GC 本身不暴露，收益≈0。

### 4.7 系统性能与 NPU 利用率

![系统性能面板（蓝=弱、红=强、绿虚线=极限优化）](../experiments/figures/fig8_system_perf.png)

| 模型 | 长度 | 档位 | 时长膨胀 | 等效利用率 | 相对 TTFT 膨胀 | RPS load 时间 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| V4 | 32K | 弱 | 1.1% | 98.9% | 1.9% | 1,497ms |
| V4 | 32K | 强 | **83.1%** | **54.6%** | **152.5%** | **73,647ms（145×）** |
| V4 | 128K | 强 | 18.4% | 84.4% | 29.8% | 83,974ms |
| V4 | 1M | 强 | 2.1% | 98.0% | 12.0% | 64,991ms |
| K3 | 32K | 强 | 24.7% | 80.2% | 30.5% | 95,335ms |
| V4 | 32K | 极限优化 | 0.0% | 100.0% | ≈0 | 519ms |

**解读**：(1) GC 代价在系统层与请求层不同步——强 GC 下 V4 32K 时长膨胀 83%（吞吐 −45%）而 warm TTFT 相对膨胀 152%（排队/重试放大）；(2) 1M 档 load 时间同样放大 145× 却几乎不体现（计算掩蔽）；(3) load 时间是机制铁证——强档 RPS load 时间放大 73–95×，直接对应 GC 停顿注入读路径。

## 5. 讨论

1. **因果链成立且条件性**：GC → KV 读路径停顿 → TTFT 劣化 → 不可用，在 (p,M) 与长度的交汇区完整成立；V4 32K 最强档的 goodput 首次跌破 100%（91.3%）。
2. **临界曲线的物理来源**：warm 每层计算 C_i 随长度线性增长（3ms→116ms），单次停顿暴露 `max(0, M−C_i)` 随之衰减；因此"长上下文天然免疫"只在 M≤C_i 时成立，强 GC（M=1000ms）仍可击穿 1M。
3. **指标方法论**：高负载下绝对比率（p99 比率）被基线排队稀释，**ΔTTFT 与暴露率是主判定**；暴露率阈值必须严格化（Δ>M），否则固定开销会造成假暴露；p50 在高方差单元格不稳定，d99 更稳健。
4. **与 v1 的关系**：v1 在 p=5e-4/M=100ms 下得到"无影响"，本报告将该结论解释为**掩蔽区的边界证据**，并用网格给出完整的临界曲线；v1 的"长上下文完全掩蔽"被修正为"仅在弱 GC 下成立"。
5. **优化含义**：若真实 SSD 长尾处于 p=5e-4/100ms 量级，直接优化尾部收益≈0，真正的风险在"写量耦合使 GC 频率上升"与"多租户共享放大"（D 补充臂待验证）；若系统观察到 p≥1e-2 量级的停顿，则优化收益巨大（21–31s/请求）。

## 6. 结论

1. **GC 长尾对 agent 长上下文推理服务的影响是条件性的、可量化的**：在短上下文 + 强 GC 区间，warm 请求 TTFT 中位数多等 21–31s、goodput 降至 91.3%、等效 NPU 利用率降至 54.6%；在 realistic 长尾参数下无可见影响。
2. **存在 (p,M) × 长度 的临界曲线**：32K 在 (1e-2,100ms) 可见，1M 需 (1e-1,1000ms)；机理为每层计算吸收能力。
3. **优化 GC 的收益集中于可观察区间**：从强档优化到极限档 V4 每请求省 21–31s；概率优化 ≫ 幅度优化；系统接近掩蔽时边际收益≈0。
4. **报告给出了可复用的方法论**：配对 ΔTTFT + 严格暴露率 + 等效利用率 + 二阶 QPS 标定 + 解析临界预测，可在其他模型/存储参数上复现。

## 7. 局限与未来工作

- 样本量：网格 1 seed、n=15–30；p=1e-2 每 run ≈15 事件，p99 可控；p=5e-4 需 pooling（边界用 3 seeds）；u90 基线高方差使部分 p50 不稳定（d99 稳健）。
- 模型近似：EP/SP 通信低估（prefill +0.6–3%、decode +0.5–5%）；GC 长尾按逐 I/O 独立抽样（mixture），真实 GC 为相关突发（pass 对照仅 Phase 0 展示）；SSD 峰值 40/20 GB/s 为设计锚点。
- 建模细节：所有 GC cell 含 `gc_fixed_overhead_ms=10` 固定开销，极限档 Δp50≈10ms 即该开销（extreme_io=0）。
- 未执行：GC 触发频率（periodic/write_volume）、多租户隔离（1 vs 4 服务器）、带宽效率、突发到达四组补充臂（D）；gc_potim 四档优化（v2_opt_tiers，36 cells）。
- 未来：更大种子 pooling 验证车队效应；真实 SSD GC 分布标定（替换 mixture 参数）；K3 长档样本增强；多租户共享池的尾延迟污染实验。

## 8. 参考文献

1. Jiang et al., FusionRAID: Achieving Consistent Low Latency for Commodity SSD Arrays, FAST'21. https://www.usenix.org/system/files/fast21-jiang.pdf
2. Observation and Optimization on Garbage Collection of Flash Memories: The View in Performance Cliff, Micromachines 2021. https://pmc.ncbi.nlm.nih.gov/articles/PMC8307601/
3. GC Bypass: Decoupling GC from the Flash Translation Layer, IEEE 2026. https://ieeexplore.ieee.org/document/11397511
4. iGC: Reinforcement learning-guided intelligent garbage collection strategy for multi-tenant SSDs, 2025. https://www.sciencedirect.com/science/article/abs/pii/S0950705125020519
5. Providing QoS through host controlled flash SSD garbage collection and multiple SSDs.
6. vLLM Automatic Prefix Caching. https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html
7. vLLM multi-tier KV cache offloading (TieringOffloadingManager). https://docs.vllm.ai/en/v0.22.1/api/vllm/v1/kv_offload/tiering/manager/
8. Cheng et al., LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference, arXiv:2510.09665.
9. Qin et al., Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving, arXiv:2407.00079.
10. Lee et al., InfiniGen, OSDI'24. https://www.usenix.org/system/files/osdi24-lee.pdf
11. Zheng et al., SGLang: Efficient Execution of Structured Language Model Programs, arXiv:2312.07104.
12. Zhong et al., DistServe, OSDI'24, arXiv:2401.09670.
13. Zhu et al., TraceLab: Characterizing Coding Agent Workloads for LLM Serving, arXiv:2606.30560.
14. Dynamo agentic-inference digest. https://raw.githubusercontent.com/ai-dynamo/dynamo/ce0cb901bd0b75cca996d9541e981f47f490b77a/docs/digest/agentic-inference/agentic-inference.md
15. vLLM DeepSeek-V4 prefix caching PR #43447. https://github.com/vllm-project/vllm/pull/43447
