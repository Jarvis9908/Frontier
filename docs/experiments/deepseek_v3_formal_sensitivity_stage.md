# DeepSeek-V3 SSD 正式敏感性实验：S0/S1 门控

日期：2026-07-31

状态：`hypothesis-sensitivity-not-device-calibrated`

## 实验阶段

正式敏感性实验分阶段执行：

1. S0：GC-off、无 Prefix reuse 的全局 Poisson offered-QPS 扫描。
2. S1 gate：固定长度与 Prefix reuse，验证 SSD-A/B、GC tail 和 layer-wise
   的因果交互能够稳定出现。
3. S1 full：多负载、多 GC 档、多 seed 的正式假设矩阵。
4. S2：输入长度和 Prefix reuse 切片。
5. S3：用真实 NPU/SSD 标定数据替换假设参数后复跑。

每个 run 必须满足：

- 全部请求完成；
- `op_chrome_trace.json` 自动验收通过；
- run 命令指纹与当前参数一致；
- GC 组包含 GC trace；below-hit 组包含 KV_LOAD trace。

## S0 饱和区间门控

门控参数：

- seed：101；
- 请求数：24/点；
- 输入/输出：512/2 tokens；
- offered QPS：0.25、0.5、0.75、1、2、4、8；
- GC off，SSD-A，layer-wise on；
- dummy execution time：1 ms。

关键结果：

| configured QPS | realized QPS | achieved QPS | P95 wait ms | P95 TTFT ms |
|---:|---:|---:|---:|---:|
| 0.25 | 0.292 | 0.297 | 0.0 | 1147.0 |
| 0.50 | 0.584 | 0.579 | 0.0 | 1147.0 |
| 0.75 | 0.876 | 0.847 | 0.0 | 1147.0 |
| 1.00 | 1.168 | 1.103 | 0.0 | 1147.0 |
| 2.00 | 2.336 | 2.014 | 0.0 | 1147.0 |
| 4.00 | 4.671 | 3.255 | 579.2 | 1726.2 |
| 8.00 | 9.342 | 4.438 | 889.4 | 2036.4 |

本轮已包住排队拐点，当前 dummy 假设下暂取最大 achieved throughput
`4.438 QPS` 作为 S1 负载参考。它不是目标 NPU 的真实容量；正式矩阵前仍需
用至少 3 seeds、更多请求和 3–8 QPS 的更密扫描修正。

## S1 high-tail 因果门控

参数：

- 负载：S0 参考值的 95%，configured QPS=4.216；
- seed：101；
- warmup：33 sessions；
- measurement：34 requests；
- 输入/输出：512/2 tokens；
- Prefix reuse：75%；
- HBM：每 DP 可容纳 4 个该长度 prefix，DP0 第 5 个 prefix 触发 SSD
  below-hit；
- high-tail GC：median=5 s、sigma=1、缩短触发间隔；
- SSD-A/B × layer-wise off/on。

5 秒是为了跨越同一 DP 请求间隔的极端上界假设，不是设备数据。

结果：

| SSD | layer-wise | completion | achieved QPS | TTFT P99 ms | load reqs | GC-blocked reqs | GC blocked P99 ms | hidden P99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A/GDS | off | 100% | 1.607 | 11948.8 | 4 | 2 | 8029.5 | 0.00 |
| A/GDS | on  | 100% | 1.607 | 11944.9 | 4 | 2 | 8029.5 | 1.06 |
| B/CPU | off | 100% | 1.605 | 11967.8 | 4 | 2 | 8033.9 | 0.00 |
| B/CPU | on  | 100% | 1.606 | 11955.3 | 4 | 2 | 8033.9 | 3.41 |

Trace 中每组有 3705 个事件且无校验 warning/error。A 组 4 个 KV load
均与 GC span 在时间线上相交；请求级指标中 2 个 load 记录到 GC blocked。

阶段结论：

1. 高尾 GC 能显著降低 achieved throughput 并把 TTFT P99 推到约 12 秒。
2. layer-wise 能隐藏正常带宽时间，但隐藏量相对约 8 秒 GC 阻塞可忽略。
3. SSD-B 的慢路径增加正常 load 暴露时间，但极端 GC 下差异被 GC 主效应
   淹没。
4. 该门控证明矩阵和指标能观察目标因果，不提供真实产品提升比例。

## 下一批正式矩阵

先完成 S0：

```powershell
.\.venv\Scripts\python.exe scripts\deepseek_v3_sensitivity_experiment.py `
  --phase s0 `
  --output-root outputs\deepseek_v3_formal_sensitivity `
  --seeds 101,102,103 `
  --s0-qps 2,3,4,5,6,8 `
  --s0-requests 64 `
  --input-tokens 512 `
  --output-tokens 2 `
  --execute
```

然后根据 S0 汇总自动运行 S1：

```powershell
.\.venv\Scripts\python.exe scripts\deepseek_v3_sensitivity_experiment.py `
  --phase s1 `
  --output-root outputs\deepseek_v3_formal_sensitivity `
  --seeds 101,102,103 `
  --s1-load-fractions 0.3,0.5,0.7,0.85,0.95,1.1 `
  --s1-requests 128 `
  --s1-sessions 33 `
  --input-tokens 512 `
  --output-tokens 2 `
  --prefix-reuse 0.75 `
  --gc-levels off mild severe `
  --execute
```

该 S1 主矩阵为：

```text
6 load levels × 2 SSD profiles × 3 GC levels
× 2 layer-wise modes × 3 seeds = 216 runs
```

使用 `--max-runs N` 做批次门控；默认 `--resume`，只有命令指纹完全匹配且
trace 验收通过的 run 才会跳过。

长度和 Prefix reuse 不与主矩阵一次性笛卡尔积，避免运行量失控。后续分别
使用独立 output root 运行：

- 输入长度：1K、4K、16K、64K、256K、512K、1M；
- Prefix reuse：0%、25%、50%、75%、90%、99%、100%；
- 先固定 85% load、mild/high-tail 各一档，再决定是否扩展全负载。

## 正式运行进度

### S0 正式扫描

已完成：

```text
15 configured QPS × 3 seeds = 45/45 runs passed
```

所有 run 均满足 100% completion、op Chrome trace 验收和命令指纹记录。

代表性聚合点：

| configured QPS | realized mean | achieved mean | achieved std | achieved/realized | P95 wait ms |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.535 | 0.534 | 0.067 | 0.998 | 0.0 |
| 1 | 1.071 | 1.050 | 0.130 | 0.981 | 0.0 |
| 2 | 2.141 | 2.031 | 0.243 | 0.949 | 296.3 |
| 8 | 8.566 | 6.471 | 0.660 | 0.757 | 1031.3 |
| 24 | 25.697 | 11.986 | 1.386 | 0.467 | 998.9 |
| 48 | 51.395 | 15.842 | 2.631 | 0.307 | 1037.4 |
| 64 | 68.526 | 19.323 | 0.178 | 0.285 | 1044.9 |
| 96 | 102.790 | 19.512 | 0.121 | 0.192 | 1078.9 |

64→96 QPS 的 achieved throughput 增幅为 0.98%，满足不超过 5% 的平台
判据。正式 S1 负载参考取两个平台点 achieved mean 的平均值：

```text
saturation reference = 19.417 QPS
```

这个值仅对应当前 512/2 token 和 dummy execution 假设。

### S1 第一批

已完成 30% load、seed101 的前 8 个 run：

- SSD-A：GC off/mild/high-tail × layer-wise off/on；
- SSD-B：GC off × layer-wise off/on。

8/8 均为 100% completion，trace 和命令指纹验收通过。

关键观察：

- off/mild 组 achieved throughput 约 5.07 QPS；
- SSD-A high-tail 组 achieved throughput 降至约 1.24 QPS；
- SSD-A high-tail 的 TTFT P99 约 81.9 秒；
- GC-blocked load P99 约 15.9 秒；
- layer-wise 隐藏约 1.06 ms，无法抵消秒级 GC 及其队列级联。

5 秒 high-tail 档是极端上界。它的作用是确认系统从“可掩盖 I/O”转入
“GC 主导排队”的边界，不应被解释为 SSD-A 或 SSD-B 的实际 GC 参数。

### S1 第二批

第二批新增 8 个 run，累计进度为：

```text
16 / 216 runs passed
```

新增覆盖：

- 30% load：SSD-B mild/high-tail × layer-wise off/on；
- 50% load：SSD-A GC-off/mild × layer-wise off/on。

16 个已完成 run 均为 100% completion，op Chrome trace 无
warning/error。

30% load 的 matched 配置表明：

- mild GC 下，SSD-A 有 1/16 个 load 被 GC 阻塞，最大 8.14 ms；
- mild GC 下，SSD-B 有 2/16 个 load 被 GC 阻塞，最大 10.71 ms；
- high-tail 下 A/B 都有 5/10 个 load 被 GC 阻塞；
- A/B high-tail 的最大 GC blocked 分别约 44.35/44.36 秒；
- high-tail TTFT P99 分别约 81.93/81.98 秒；
- 秒级 GC 主导时，A/B 正常路径差异被长尾队列淹没。

50% load 的 SSD-A 初步结果：

- achieved throughput 约 7.70 QPS；
- mild GC 的 blocked-load 比例为 2/13（15.4%）；
- mild GC 最大 blocked time 为 15.34 ms；
- 当前单 seed 下 GC-off 与 mild 的 TTFT P99 都约 2358 ms，说明少量
  mild stall 尚未进入 P99，需要结合最大值、受阻比例及更多 seeds 分析。

### S1 第三批

第三批新增 8 个 run，累计进度：

```text
24 / 216 runs passed
```

30% 和 50% load、seed101 现在都具备完整的：

```text
2 SSD × 3 GC levels × 2 layer-wise modes
```

24 个 run 全部达到 100% completion，op Chrome trace 无 warning/error。

50% load 的完整切片：

- GC-off：A/B achieved throughput 分别约 7.700/7.698 QPS；
- mild：A 有 2/13（15.4%）load 被 GC 阻塞，最大 15.34 ms；
- mild：B 有 6/13（46.2%）load 被 GC 阻塞，最大 16.53 ms；
- high-tail：A/B achieved throughput 都约 1.236 QPS；
- high-tail：A/B TTFT P99 分别约 90.06/90.10 秒；
- high-tail：A/B 都有 5/10 load 被 GC 阻塞，最大约 44.35 秒；
- layer-wise 隐藏量仍为 A≈1.06 ms、B≈3.41 ms。

当前单 seed 结果说明：在 mild 档下，B 的较短 GC 触发写间隔使受阻 load
比例明显高于 A；在 5 秒 high-tail 档下，GC 和级联排队完全主导结果，
GDS/正常媒体路径差异相对很小。该判断仍需 seed102/103 验证。

### S1 第四批

第四批新增 8 个 run，累计：

```text
32 / 216 runs passed
```

新增覆盖 70% load、seed101：

- SSD-A：GC off/mild/high-tail × layer-wise off/on；
- SSD-B：GC-off × layer-wise off/on。

32 个已完成 run 全部为 100% completion，op Chrome trace 无
warning/error。

70% load 初步结果：

- A/GC-off achieved throughput≈9.324 QPS，TTFT P99≈3711–3714 ms；
- B/GC-off achieved throughput≈9.322 QPS，TTFT P99≈3715–3724 ms；
- A/mild 有 2/10 load 被 GC 阻塞，最大 15.79 ms；
- A/mild TTFT P99≈3718–3721 ms；
- A/high-tail achieved throughput≈1.236 QPS；
- A/high-tail TTFT P99≈93.43 秒；
- A/high-tail 有 5/10 load 被阻塞，最大约 44.35 秒。

从 50% 增加到 70% load 后，GC-off TTFT P99 从约 2.36 秒上升到约
3.71 秒，说明即使没有 GC，系统排队也已成为 TTFT 的重要组成部分。
因此后续分析必须用 matched GC-off 基线扣除纯负载排队效应。

### S1 全矩阵收口

后续实验已一次性补齐，并通过完整矩阵断点复验：

```text
6 load levels × 2 SSD profiles × 3 GC levels
× 2 layer-wise modes × 3 seeds = 216 / 216 runs passed
```

验收结果：

- 216 个 run 全部达到 100% request completion；
- 216 个 `op_chrome_trace.json` 均存在并通过结构、类别和时间序列验证；
- 最终完整矩阵复跑时 216 项全部为 `skipped-valid`，说明命令指纹、
  指标和 trace 均满足断点复用条件；
- 所有分片 stderr 均为空；
- 最终统一汇总写入
  `outputs/deepseek_v3_formal_sensitivity/s1_sensitivity_summary.csv`。

三 seed 均值显示：

- GC-off 的 achieved QPS 在 30% load 时约 5.62，在 70% load 时约
  9.35，之后进入约 9.36–9.39 QPS 的平台；
- GC-off TTFT P99 随负载从约 2.21 秒升至 7.12 秒，确认负载排队
  必须作为 matched baseline 扣除；
- mild GC 下，SSD-A 的受阻 load 比例约 2.1%–20%，SSD-B 约
  13.4%–66.7%；二者吞吐和 TTFT P99 在当前粒度下仍接近 GC-off；
- severe GC 上界档将 achieved QPS 压低至约 1.36，并把 TTFT P99
  推高到约 75–88 秒；A/B 在该档均由极端 GC 和级联排队主导；
- layer-wise P99 隐藏量均值为 SSD-A≈1.06 ms、SSD-B≈3.41 ms，
  只能掩盖正常/短尾 I/O，无法掩盖秒级 GC 长尾。

这里的 severe 档仍是用于验证因果链的极端假设上界，不代表任一 SSD
的真实测量参数。下一阶段应转入完整矩阵的统计分析、效应量计算和绘图，
而不是继续增加同类主矩阵运行。

统计分析与图表已经生成，分析口径、主要效应和可识别性限制见
`docs/experiments/deepseek_v3_sensitivity_analysis.md`。
