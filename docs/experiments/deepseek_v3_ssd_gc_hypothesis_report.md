# SSD GC 长尾对整体集群推理性能的影响

## 1. 先给结论

本报告只回答一个问题：

> 当 Prefix KV Cache 所在 SSD 发生 GC，并产生超过 layer-wise 计算重叠窗口的长尾时，整体集群的推理性能会怎样？

基于当前 216 个 S1 仿真 run，结论是：**秒级 SSD GC 长尾会把集群从“计算/服务能力受限”推入“GC 阻塞和请求排队主导”的状态，导致吞吐大幅下降、TTFT P99 进入几十秒，并且这种退化会在高并发下放大。**

在 85% S0 饱和负载、layer-wise overlap 关闭的对照下，severe GC 相比 GC-off 的集群级结果为：

| 指标 | GC-off | Severe GC | 变化 |
|---|---:|---:|---:|
| Achieved throughput | 9.36 QPS | 1.36 QPS | **下降 85.5%** |
| TTFT P99 | 5.58 s | 86.62 s | **增加 81.0 s，约 15.9 倍** |
| GC-blocked KV load 比例 | 0 | 50% | 大量 KV load 进入 GC 阻塞 |

这里的 severe GC 是人为构造的秒级压力上界，不是某一款真实 SSD 的实测参数。因此，报告支持的是“GC 长尾如何导致集群级退化”的机制和数量级，不是对真实设备 QPS 的预测。

## 2. 分析视角：从 SSD 对比改为集群性能退化

原始矩阵同时改变了介质带宽、GDS/CPU bounce 路径、GC 触发频率和 GC stall 分布。因此，`a_native` 与 `b_native` 不能被解释为单独的 SSD、GDS 或 GC 因果对比。

本次重新分析固定以下口径：

- 只使用 `layerwise=false`，直接观察 GC 是否暴露在关键路径上；
- 每个 GC run 与相同 profile、负载、seed 的 `GC-off` run 配对；
- 重点指标改为：
  - **吞吐保留率** = `GC achieved QPS / GC-off achieved QPS`；
  - **吞吐损失** = `1 - 吞吐保留率`；
  - **TTFT P99 增量** = `GC TTFT P99 - GC-off TTFT P99`；
  - **TTFT P99 放大倍数** = `GC TTFT P99 / GC-off TTFT P99`；
- 集群结论将两个 compound SSD profile 合并展示；A/B 的单独结果保留在分析 CSV 中。

S1 矩阵仍为：6 个负载点 × 2 个 profile × 3 个 GC 档位 × 2 个 overlap 设置 × 3 个 seed，共 216 runs。每个 run 包含 128 个 measurement requests，输入 512 tokens、输出 2 tokens、Prefix reuse 75%。

## 3. 图一：吞吐保留率

![Cluster throughput retention](../../outputs/deepseek_v3_formal_sensitivity/analysis/plots/cluster_throughput_retention_vs_load.svg)

图一的含义不是 SSD 的绝对带宽，而是相对于同条件 GC-off 集群吞吐还剩多少能力：

- Mild GC：吞吐保留率基本为 100%，当前实验中没有形成可观测的集群吞吐损失；
- Severe GC：30% 负载时仅保留约 24.3% 吞吐；
- 负载达到 50% 及以上后，吞吐保留率约为 14.5%–16.0%；
- 当 offered load 从 70% 提高到 110% 时，severe GC 的 achieved throughput 仍停留在约 1.36 QPS，说明集群已经被 GC/排队瓶颈钳住，而不是继续随负载增长。

### 各负载点的集群级 severe GC 结果

下表是 A/B profile 合并后的 paired 结果。区间为基于配对样本的 bootstrap 95% CI；由于只有 3 个 seed，区间只用于表达不确定性范围，不作为高精度统计推断。

| S0 负载 | GC-off QPS | Severe GC QPS | 吞吐保留率 | 吞吐损失 | TTFT P99 增量 |
|---:|---:|---:|---:|---:|---:|
| 30% | 5.62 | 1.36 | 24.3% | 75.7% | +72.8 s |
| 50% | 8.53 | 1.36 | 16.0% | 84.0% | +79.6 s |
| 70% | 9.35 | 1.36 | 14.6% | 85.4% | +80.9 s |
| 85% | 9.36 | 1.36 | 14.5% | 85.5% | +81.0 s |
| 95% | 9.37 | 1.36 | 14.5% | 85.5% | +81.0 s |
| 110% | 9.38 | 1.36 | 14.5% | 85.5% | +81.0 s |

## 4. 图二：TTFT P99 的集群级放大

![Cluster TTFT P99 delta](../../outputs/deepseek_v3_formal_sensitivity/analysis/plots/cluster_ttft_p99_delta_vs_load.svg)

图二显示，severe GC 的主要后果不是某几个请求多等待几毫秒，而是请求级尾延迟整体进入几十秒：

- 30% 负载时，TTFT P99 已增加约 72.8 秒；
- 50% 负载后，增量稳定在约 80–81 秒；
- 85% 负载时，TTFT P99 从约 5.58 秒变为约 86.62 秒，放大约 15.9 倍；
- Mild GC 的 TTFT P99 增量只有毫秒级，且没有稳定的集群级吞吐退化。

这说明 GC 长尾一旦超过 layer-wise 的隐藏窗口，就会由“可被计算覆盖的 I/O”转变成“暴露在请求关键路径上的 stall”。随后，受阻请求占用调度和 KV 资源，新的请求继续到达，排队延迟进一步放大尾部。

## 5. 图三：集群 offered load 与 achieved throughput

![Offered versus achieved throughput](../../outputs/deepseek_v3_formal_sensitivity/analysis/plots/cluster_offered_vs_achieved_qps.svg)

图三用于区分两个状态：

1. **GC-off / Mild GC**：集群在约 70% 负载后进入约 9.36 QPS 的正常平台；继续提高 offered QPS 主要增加排队和 TTFT P99，吞吐不再明显增长。
2. **Severe GC**：集群平台直接下降到约 1.36 QPS；提高 offered QPS 不会恢复吞吐，只会增加等待和尾延迟。

因此，从集群容量角度看，秒级 GC 长尾相当于把可用服务容量从约 9.36 QPS 压缩到约 1.36 QPS，而不是只给 SSD I/O 增加一段局部延迟。

## 6. 机制解释

当前仿真中，正常 layer-wise load 的隐藏 P99 约为：

| Profile | Hidden P99 |
|---|---:|
| SSD-A | 1.06 ms |
| SSD-B | 3.41 ms |

这类毫秒级 I/O 可以被后续层的计算窗口覆盖。severe GC 则使用秒级 lognormal stall，数量级上远大于毫秒级 overlap 窗口，因此会经历以下链路：

```text
SSD GC 长尾
  -> KV load 无法被 layer-wise 计算覆盖
  -> 请求在关键路径阻塞
  -> 集群内请求排队和资源占用增加
  -> TTFT P99 放大
  -> achieved throughput 被 GC 服务能力钳制
```

本实验中 severe GC 的 GC-blocked KV load 比例约为 50%，与吞吐从 9.36 QPS 下降到 1.36 QPS、TTFT P99 增加约 81 秒相互印证。它支持“长尾会通过排队扩散为集群级退化”的原始假设。

## 7. Mild GC 与 Severe GC 必须分开解释

不能把所有 GC 都直接解释为集群崩溃：

- Mild GC 的 blocked-rate 在 A profile 约为 2.1%–20.0%，B profile 约为 13.4%–66.7%；
- 但是本矩阵中 Mild GC 的 achieved throughput 基本与 GC-off 相同，TTFT P99 变化只有毫秒级；
- 这表示当前 mild stall 大部分仍被计算、调度或请求间隙吸收，没有形成稳定的系统级排队级联；
- 真正决定系统是否发生集群级退化的关键变量，不只是 GC 触发比例，还包括 **stall 时长是否超过 overlap 窗口、同时受阻的 KV load 数量，以及当前集群负载是否接近容量平台**。

## 8. 最终结论

在本实验的模拟假设下，可以直接回答：

> SSD 发生 GC 并产生超过计算重叠窗口的长尾时延，会显著降低整体集群的推理能力。集群吞吐可能从约 9.36 QPS 降至约 1.36 QPS，保留约 14.5% 的吞吐能力；TTFT P99 则从约 5.6 秒上升到约 86.6 秒，增加约 81 秒。提高 offered load 不会恢复吞吐，反而会进一步加剧排队和尾延迟。

更准确地说，GC 长尾的系统影响表现为：

1. 先突破 layer-wise overlap，暴露到 KV load 关键路径；
2. 再通过共享资源和请求排队扩散到整个集群；
3. 最终使集群进入 GC/排队主导的低吞吐、高尾延迟状态。

## 9. 结论边界

本报告不能据此声称真实 SSD-A 或 SSD-B 会产生上述绝对 QPS 或 TTFT，因为：

- severe GC 是人为构造的极端上界，不是设备实测分布；
- `a_native`/`b_native` 同时改变带宽、路径和 GC 参数，无法拆出 GDS 或 GC 缓解的独立收益；
- 使用 dummy execution predictor，且当前 workload 为 512 input / 2 output tokens；
- 每个条件只有 3 个 seed，不能支持可靠的 P999 或产品级尾延迟估计；
- 当前模型是逻辑 SSD 状态机，尚未建模真实多盘独立队列、CPU/DRAM/NUMA、交换机 oversubscription 和热管理。

因此，本实验的正确表述是：**验证了 SSD GC 长尾导致集群级吞吐塌缩和 TTFT 尾部放大的机制，并给出了当前压力假设下的数量级；真实设备影响需要用 latency trace、fio/cuFile、NPU operator profiling 和更多 seeds 重新标定。**

## 10. 可复现分析

重新分析脚本：

```powershell
.\.venv\Scripts\python.exe scripts\analyze_deepseek_v3_cluster_gc_impact.py
```

主要输出：

- `outputs/deepseek_v3_formal_sensitivity/analysis/cluster_gc_impact_by_profile.csv`
- `outputs/deepseek_v3_formal_sensitivity/analysis/cluster_gc_impact_pooled.csv`
- `outputs/deepseek_v3_formal_sensitivity/analysis/cluster_gc_impact_report.json`
- `outputs/deepseek_v3_formal_sensitivity/analysis/plots/cluster_throughput_retention_vs_load.svg`
- `outputs/deepseek_v3_formal_sensitivity/analysis/plots/cluster_ttft_p99_delta_vs_load.svg`
- `outputs/deepseek_v3_formal_sensitivity/analysis/plots/cluster_offered_vs_achieved_qps.svg`
