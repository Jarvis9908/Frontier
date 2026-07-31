# DeepSeek-V3 SSD/GC 正式敏感性实验：统计分析

完整的实验背景、方法、结果、有效性威胁和最终结论已整理到
`docs/experiments/deepseek_v3_ssd_gc_hypothesis_report.md`。本文保留为
统计分析细节记录。

## 分析口径

输入为完整的 216-run S1 矩阵：

```text
6 loads × 2 SSD profiles × 3 GC levels
× 2 layer-wise modes × 3 matched seeds
```

分析脚本：

```powershell
.\.venv\Scripts\python.exe scripts\analyze_deepseek_v3_sensitivity.py
```

脚本执行以下分析：

- 按 load、SSD profile、GC level、layer-wise 聚合三 seed 均值和标准差；
- 对 matched-seed 差值执行 20,000 次 percentile bootstrap；
- 分别计算 mild/severe 相对 GC-off、SSD-A 相对 SSD-B、layer-wise on
  相对 off 的配对效应；
- 输出可复现 CSV、JSON 和 SVG 图。

当前只有三个 seed。Bootstrap 区间可用于检查效应方向和数量级，但区间端点
精度有限，不能替代更多独立重复。

## 主要结果

### 负载与排队基线

GC-off achieved throughput 从 30% load 的约 5.62 QPS 增长到 70%
load 的约 9.35 QPS，之后稳定在约 9.36–9.39 QPS。与此同时，GC-off
TTFT P99 从约 2.21 秒增长至约 7.12 秒。

因此：

- 当前系统约在 70% 设计负载附近进入实际吞吐平台；
- 85%–110% 区间主要增加排队时延，而不再显著增加完成吞吐；
- 所有 GC 结论必须使用同 load、同 seed、同 layer-wise 的 GC-off
  结果作为基线。

### Mild GC

SSD-A 的 GC-blocked load 比例约为 2.1%–20%，SSD-B 约为
13.4%–66.7%。85% load、layer-wise off 的 matched-seed 均值差为：

```text
SSD-A - SSD-B = -0.467
bootstrap 95% CI = [-0.600, -0.200]
```

这说明当前假设参数下，SSD-A 的缓解机制显著降低了 load 碰到 GC 的概率。
但 mild GC 相对 GC-off 的 TTFT P99 差值仅约 -19.1 至 +6.5 ms，
多数比较跨过零或与仿真调度噪声同量级。当前不能声称 mild GC 已显著改善
请求级 TTFT P99，只能确认它改善了存储路径的受阻发生率。

### Severe GC 上界

Severe GC 将 achieved throughput 压低到约 1.36 QPS，并使 TTFT P99
升至约 75–88 秒。相对 matched GC-off，TTFT P99 增量约为
72.8–81.1 秒。

85% load、SSD-B、layer-wise off 的最大配对效应为：

```text
TTFT P99 delta = +81.064 s
bootstrap 95% CI = [+73.956 s, +90.121 s]
```

该结果验证了原始因果假设：当 GC 长尾远大于每层计算窗口时，layer-wise
无法继续隐藏 I/O，排队会把单次存储长尾放大为请求级系统长尾。

Severe GC 是人为设置的极端上界，不是 SSD-A 或 SSD-B 的实测参数。

### Layer-wise overlap

记录到的平均 P99 隐藏量为：

- SSD-A：约 1.06 ms；
- SSD-B：约 3.41 ms。

这说明 layer-wise 路径确实在隐藏正常媒体传输时延；但其数量级不足以抵消
秒级 GC。当前 TTFT P99 的 layer-wise on-minus-off 配对差值较小，且会受
离散事件排队次序影响，不能仅根据 TTFT 差值反推底层 overlap 是否生效；
应同时检查 trace 中的 raw load、effective load 和 hidden latency。

## 可识别性限制

当前 `a_native` 与 `b_native` 同时改变：

- SSD媒体带宽；
- GDS直连与CPU bounce路径；
- GC频率和GC长尾分布。

因此“A相对B”是一个复合profile效应，不能从当前矩阵分别识别：

```text
media bandwidth effect
GDS effect
GC mitigation effect
```

原设计中提出的四因子独立主效应模型目前不可估计。若要回答“优化究竟来自
GDS还是GC缓解”，下一阶段需要增加消融profile，例如：

- A带宽 + GDS + B的GC；
- A带宽 + CPU bounce + A的GC；
- B带宽 + GDS + B的GC。

在没有这些消融组或真实设备数据前，报告必须使用“SSD profile复合效应”，
不能写成独立的GDS因果收益。

## 输出

- `analysis/aggregate_with_bootstrap_ci.csv`：分组均值、标准差与CI；
- `analysis/paired_effects_with_bootstrap_ci.csv`：所有matched-seed效应；
- `analysis/analysis_report.json`：分析口径与限制；
- `analysis/plots/throughput_vs_load.svg`；
- `analysis/plots/ttft_p99_vs_load.svg`；
- `analysis/plots/gc_blocked_rate_vs_load.svg`；
- `analysis/plots/layerwise_hidden_vs_load.svg`。

## 下一步

主矩阵统计分析已经完成。下一步不是继续扩大同类重复，而是二选一：

1. 若目标是完成当前假设实验报告：整理图表、trace案例和结论边界；
2. 若目标是分离GDS与GC缓解贡献：增加上述消融profile后再运行扩展矩阵。
