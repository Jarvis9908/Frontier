# DeepSeek-V3 SSD GC/load 重叠阶段实验

## 阶段状态

当前已经完成从“框架能力判断”到“关键因果链跑通”的阶段，实验主线没有再
继续扩展并行配置。现有实现可以支持以下机制级研究：

- 8 节点、每节点 8 NPU / 2 CPU / 4 SSD 的目标拓扑；
- 固定的 DeepSeek-V3 混合并行配置；
- SSD-A 的 GDS 路径与 SSD-B 的 CPU bounce-buffer 路径；
- HBM/SSD Prefix KV 命中、layer-wise load 和异步 store；
- 多 SSD 条带化、逐盘 I/O 排队与逐盘 GC；
- GC 阻塞、正常 load、layer-wise 隐藏量和 TTFT 的请求级归因；
- 确定性微实验和完整 DES 端到端 A/B 实验。
- 每个正式 run 的 `op_chrome_trace.json` 输出、自动验收和 Perfetto 人工
  时间线复核。

因此，当前代码已经足以进入“参数敏感性与负载矩阵”阶段，但还不足以给出
两款真实 SSD 的定量优劣结论。缺口不再是主流程功能，而是 SSD-B 基线参数、
SSD-A 的 GC 缓解参数以及 NPU 算子时延等标定数据。

## 本阶段目的

在扩大 QPS、长度和 Prefix 复用率矩阵前，先验证以下因果链在完整 DES
中成立：

```text
SSD GC -> KV load 排队 -> layerwise 无法掩盖该排队 -> TTFT 上升
```

本阶段固定并行配置为：

```text
PP=1
Attention: TP=8, DP=8
MoE: TP=1, EP=64
```

## 修正的仿真语义

此前 below-hit load 虽然记录了 `ttft_kv_tier_load`，但包含该请求的
compute batch 与“已经扣除 layerwise 掩盖后的有效 I/O”再次并行，造成
二次掩盖，TTFT 不会随 load 改变。

现在包含 SSD below-hit 的 batch 由所有相关 `KVTierLoadEndEvent` 释放：

- 正常传输的 layerwise 掩盖只计算一次；
- GC/media queue 等待不能被 layerwise 掩盖；
- batch 的实际开始时间等于最后一个相关 load 的完成时间；
- load 暴露时间因此进入 TTFT。

新增请求级指标：

- `ttft_kv_tier_load_raw`
- `ttft_kv_tier_load_layerwise_hidden`
- `ttft_kv_tier_load_queue_wait`
- `ttft_kv_tier_load_gc_blocked`

## 确定性因果实验

轨迹使用 17 个唯一 session 给 8 个 DP rank 施加 HBM 压力，然后重放
session 1。每个前缀 512 tokens，HBM 每个 DP rank 限制为 64 blocks，
确保目标 prefix 从 HBM 淘汰但仍位于 SSD。

GC-on 组使用 30 秒、sigma=0 的故障注入窗口。这不是 SSD 参数估计，只是
为了保证重放 load 与 GC 窗口确定性重叠。

结果文件：

- `outputs/deepseek_v3_ssd_gc_overlap/e2e_forced_ab_summary.csv`
- `outputs/deepseek_v3_ssd_gc_overlap/microexperiment.csv`

关键结果（毫秒）：

| SSD | GC | layerwise | raw load | hidden | GC queue | replay TTFT |
|---|---:|---:|---:|---:|---:|---:|
| A / GDS | off | off | 1.799 | 0.000 | 0.000 | 1295.799 |
| A / GDS | off | on | 1.799 | 1.416 | 0.000 | 1294.383 |
| A / GDS | on | off | 1.799 | 0.000 | 14005.397 | 15301.196 |
| A / GDS | on | on | 1.799 | 1.416 | 14005.397 | 15299.780 |
| B / CPU path | off | off | 5.782 | 0.000 | 0.000 | 1300.425 |
| B / CPU path | off | on | 5.782 | 4.550 | 0.000 | 1295.875 |
| B / CPU path | on | off | 5.782 | 0.000 | 14020.945 | 15321.370 |
| B / CPU path | on | on | 5.782 | 4.550 | 14020.945 | 15316.820 |

结论仅限机制验证：

1. GDS 路径降低正常 KV load 时间；
2. layerwise 能掩盖正常带宽时间；
3. GC 阻塞产生的 queue wait 直接暴露到 TTFT；
4. GC queue 远大于正常 load 时，layerwise 的收益只占很小部分；
5. 这些数字不能作为 SSD-A 或 SSD-B 的真实性能结论，因为 compute、
   network 和 GC 分布仍未标定。

## 下一阶段

下一步不再调整并行配置，按以下顺序推进：

1. 固化当前实现和回归基线，不再改变核心事件语义；
2. 按 `deepseek_v3_experiment_validation_standard.md` 验收每个 run 的
   op Chrome trace，验证流程合理后再纳入统计；
3. 用假设区间而非单点扫描 GC 频率与尾延迟烈度；
4. 使用 Poisson 到达，先测无 GC 饱和 QPS，再取
   30%/50%/70%/85%/95%/110% 负载；
5. 扫描输入长度、Prefix 复用率和多 seed；
6. 分别报告 GDS 主效应、GC 缓解主效应及其与 layerwise、负载的交互；
7. 输出 TTFT P50/P95/P99、吞吐、SSD queue wait、GC blocked time 和
   layer-wise hidden ratio；
8. 获得 SSD 数据后替换假设分布并重新运行正式矩阵。

下一阶段开始前最有价值的新数据是：普通企业级 SSD-B 在目标块大小和队列
深度下的读/写延迟分位数、稳态随机写下的 GC 间隔与暂停分布，以及 SSD-A
在相同条件下的对应数据。若暂时无法实测，则使用明确标注的 low/base/high
三档假设区间，研究结论只表达趋势和敏感性。
