# DeepSeek V3 SSD KV Cache 实验：解析模型重跑报告

## 1. 本轮结论

本轮已用面向目标 NPU 的解析模型替换 dummy execution-time 模式，并重新完成 S0 容量标定与 216 组 S1 敏感性实验。

结论分为两层：

1. **机制结论成立**：当 SSD GC 长尾超过 layer-wise 计算窗口后，I/O 无法再被计算掩盖；高并发下阻塞会传播到请求队列，使吞吐下降、TTFT P99 上升。
2. **绝对性能仍不是实机预测**：NPU 没有实测算子数据，当前结果来自理论峰值、显存带宽与显式效率系数。它适合验证趋势、机制和参数敏感性，不应被解释为目标设备的准确 QPS。

在最重的 `110% load + SSD-B + layer-wise off` 场景中：

| 指标 | GC-off | Severe GC | 变化 |
|---|---:|---:|---:|
| Achieved QPS | 16.57 | 1.52 | 下降约 90.8% |
| TTFT P99 | 0.741 s | 78.030 s | 增加约 77.29 s |
| Severe GC 的配对 TTFT 增量 95% CI | - | - | `[70.88 s, 85.71 s]` |

`severe` 是人为构造的秒级 GC 压力上界，不是真实 SSD 的标称或实测结果。

## 2. Attention 与 MoE 时延如何计算

解析模型按 DeepSeek V3 的 MLA、稠密 FFN、路由专家和共享专家拆分计算量与数据搬运量。单个算子采用 roofline 形式：

```text
latency = launch_overhead
        + max(FLOPs / effective_compute,
              bytes / effective_HBM_bandwidth)
```

当前硬件参数与假设：

| 参数 | 数值 |
|---|---:|
| FP8 matmul 峰值 | 1890 TFLOPS/NPU |
| FP16 vector 峰值 | 59 TFLOPS/NPU |
| HBM 带宽 | 8000 GB/s/NPU |
| matmul 效率 | 45% |
| vector 效率 | 35% |
| HBM 效率 | 65% |
| kernel launch | 5 us |
| 权重精度 | FP8，1 byte/element |
| 激活与 KV 精度 | BF16，2 bytes/element |

Attention 不再使用固定随机时延：

- Prefill 包含 MLA 投影、RoPE、注意力核心与输出投影。
- Decode 的注意力核心和 KV 读取随已处理上下文长度增长。
- 不相关阶段的 MLA 项置零，避免 prefill/decode 两个阶段被重复计费。

MoE 不再用 dummy 值：

- 计算部分包含路由专家 grouped GEMM 与 shared expert。
- 通信部分包含 attention TP all-reduce、EP dispatch all-to-all 和 EP combine all-to-all。
- 专家计算按每 token 激活的 routed expert 数建模，不按全部专家同时计算。

## 3. 通信时延校验

通信域已按当前实验并行方式显式区分：

- Attention TP：`TP=8`，局限在单节点 8 NPU 域内。
- MoE EP：`EP=64`，跨 8 节点，按跨节点网络计算。
- PP：`PP=1`，没有流水段通信。
- DP 是副本维度，不与 attention/MoE 分别设置成两个互相矛盾的 DP。

链路采用用户提供的单向 56 GB/s 原始带宽，并使用 70% 链路效率：

```text
effective bandwidth = 56 GB/s × 70% = 39.2 GB/s = 313.6 Gbps
```

解析后端现在按 collective 算法步数累计每步延迟和带宽开销：

- Ring all-reduce：`2 × (N - 1)` 步。
- All-gather / reduce-scatter / all-to-all：`N - 1` 步。
- 每步固定延迟：5 us。

这修正了旧实现只计算一次链路延迟、从而低估大规模 collective 的问题。当前单层、1K prefill 的代表性分解为：

| 组成 | 时延 |
|---|---:|
| MLA attention compute | 0.129 ms |
| MoE compute | 0.247 ms |
| TP8 all-reduce | 0.725 ms |
| EP64 dispatch | 3.264 ms |
| EP64 combine | 3.264 ms |
| 合计 | 7.629 ms |

因此当前配置下，单层主要瓶颈是跨节点 EP，而不是 attention 数学计算。这与 `EP=64` 跨 8 节点且每层进行两次 all-to-all 的配置一致。

## 4. Trace 校验

本轮还修复了两个会误导 Chrome Trace 解读的问题：

1. 调度器修正执行时间时曾丢失 `op_times`，导致结构化 attention/MoE 子项在最终 trace 中退化为平均拆分。
2. Chrome Trace 最小时长曾被强制钳制到 0.1 ms，解析模型中真实的小算子会被视觉放大。

修复后，trace 保留原始结构化算子时间，最小时长仅设为 1 ns。最终 216 个 S1 run 的实验标准验证报告全部通过。

代表性 trace：

`outputs/deepseek_v3_analytical_sensitivity_v2/deepseek_v3/online_serving/s1_b_native_severe_lw1_load0p85_seed102/op_chrome_trace.json`

该 trace 中可以观察到：

- `attn_mla_prefill`、`attn_mla_decode`
- `moe_grouped_gemm`
- attention TP all-reduce
- EP dispatch/combine all-to-all
- KV cache layer-wise load、异步 store 与 GC 阻塞事件

部分事件代表多个连续模型层，阅读时必须同时查看事件参数中的 `num_layers`，不能把聚合事件误认为单层。

## 5. 重跑实验结果

### 5.1 S0：无 GC 容量标定

S0 共运行 45 组：15 个到达速率点 × 3 个随机种子。

| 指标 | 解析模型结果 |
|---|---:|
| 饱和参考 QPS | 16.12 |
| 最大 achieved QPS | 16.19 |
| 平台增益判据 | 0.81% |

旧 dummy 模型的参考值约为 19.42 QPS。变化说明绝对容量对 compute model 很敏感，也证明 dummy 结果不能作为真实性能结论。

### 5.2 S1：SSD、GC、负载与 layer-wise 敏感性

S1 共运行 216 组：

```text
6 loads × 2 SSD profiles × 3 GC modes ×
2 layer-wise modes × 3 seeds
```

代表性结果（layer-wise off，三种子均值）：

| 负载 | SSD | GC | QPS | TTFT P99 | GC-blocked load |
|---:|---|---|---:|---:|---:|
| 30% | A | off | 5.072 | 0.361 s | 0 |
| 30% | B | off | 5.072 | 0.368 s | 0 |
| 70% | A | mild | 11.348 | 0.639 s | 2.0% |
| 70% | B | mild | 11.347 | 0.652 s | 4.2% |
| 110% | A | mild | 16.692 | 0.731 s | 4.4% |
| 110% | B | mild | 16.570 | 0.744 s | 16.3% |
| 110% | A | severe | 1.525 | 77.938 s | 50% |
| 110% | B | severe | 1.523 | 78.030 s | 50% |

所有 load 点下，severe GC 相对 GC-off 的 TTFT P99 增量约为 61–77 秒；负载越高，排队传播越明显。

在 110% load、mild GC、layer-wise off 下，SSD-A 相对 SSD-B：

- GC-blocked load 比例减少 11.9 个百分点；
- 95% bootstrap CI 为 `[-14.8, -7.6]` 个百分点；
- 但 TTFT P99 差异较小，三种子不足以对轻度 GC 下的尾延迟收益作强因果结论。

### 5.3 Layer-wise overlap

Layer-wise overlap 能隐藏正常 I/O 或短尾，但对于秒级 severe GC，最大 TTFT P99 改善只有约 68 ms，而 GC 造成的退化约为 77 s。

因此结论不是“layer-wise 无效”，而是：

```text
若 I/O ≤ 当前层计算窗口，I/O 可被掩盖；
若 GC stall ≫ 当前层计算窗口，overlap 只能隐藏很小的一部分。
```

## 6. 可以与不可以得出的结论

当前实验可以支持：

- SSD GC 长尾突破计算重叠窗口后，会转化为请求级排队和集群级吞吐退化。
- SSD-A 的 GC 缓解假设可显著降低 mild GC 下的 blocked-load 比例。
- `EP=64` 的跨节点通信是当前推理并行配置的重要成本，必须纳入 attention/MoE 总时延。
- dummy 模式只能做流程 smoke test，不能用于本实验的性能结论。

当前实验不能支持：

- 预测任意真实 NPU 或 SSD 的准确 QPS/TTFT。
- 把 SSD-A 与 SSD-B 的差异单独归因于 GDS、带宽或 GC 中的某一项；当前 profile 同时改变多个属性。
- 宣称 severe GC 的秒级参数就是实际企业 SSD 的分布。
- 仅凭 3 个种子对 mild GC 下数毫秒级 TTFT 差异做强统计推断。

## 7. 最终产物

- 完整统计：`outputs/deepseek_v3_analytical_sensitivity_v2/analysis/`
- S1 汇总：`outputs/deepseek_v3_analytical_sensitivity_v2/s1_sensitivity_summary.csv`
- 算子/通信审计：
  `outputs/deepseek_v3_analytical_sensitivity_v2/model_audit/`
- 逐 run Trace 与验证报告：
  `outputs/deepseek_v3_analytical_sensitivity_v2/deepseek_v3/online_serving/`

后续若取得任一目标 NPU 的 attention、MoE 与 collective 实测点，可直接用于校准效率系数或训练 predictor；若取得 SSD latency histogram，则可替换当前假设 GC 分布，把本报告从机制性实验推进为设备级定量预测。
