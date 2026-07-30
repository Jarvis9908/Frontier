# DeepSeek-V3 多级 KV Cache / SSD GC：理论服务级实验结果

## 结论

在无法实测 NPU、fabric、CPU staging 与 SSD GC 的约束下，本报告给出的是
**theory-only conditional** 结论，而不是目标设备的性能承诺。

在本仓库已给定的峰值带宽、算力、目标拓扑和明确的效率假设下，SSD-A 在所有
测试的效率档位、8/12 offered QPS 和 Layer-wise 开关下，均优于 SSD-B 的
native 组合。优势的直接来源是媒体带宽和 GDS 路径；native 的毫秒级 GC 假设
会增加 SSD-B 的 TTFT p99，但在该假设下不是主导因素。GC 不能从峰值带宽
推出，因此这一结论不应解释为“真实 SSD GC 不重要”。

severe-GC 包络说明了相反的条件：若 GC 更频繁（写入间隔缩小为 native 的
10%）且暂停更长（median 放大 100 倍），SSD-B 的 queueing 会使服务吞吐
从约 11 req/s 降到约 1.34 req/s，TTFT p99 放大 62.8 倍（12 QPS、
Layer-wise on）。同一包络下 SSD-A 的 p99 仅为 native-GC 的 1.08 倍。
这证明“GC 破坏 Layer-wise 掩盖并造成服务劣化”是成立的机制条件，而是否
在真实设备发生取决于真实 GC 分布。

## 模型与边界

新增的 `scripts/deepseek_v3_theoretical_service_experiment.py` 不是把峰值
算力直接当成实测时延。它为 DeepSeek-V3 的 MLA attention、3 个 dense 层、
58 个 MoE 层、TP/EP 通信建立可审计的 roofline 下界：

```text
T_operator = max(FLOPs / effective_tensor_rate,
                 bytes / effective_HBM_bandwidth)
             + effective_fabric_communication
```

模拟器为每个 DP group 建立 4 块串行 SSD、异步 store、写完成后的 full-block
GC、以及逐层 `load(l+1) || compute(l)` 预取流水。GC、NPU、HBM、fabric、
SSD 与 host efficiency 都以显式参数记录；没有任何参数来自未提供的设备实测。

本轮的请求工作负载为 matched-seed Poisson 到达，50% SSD below-hit，混合
4K/64K/256K cached prefix，分别追加 512/1024/2048 prefill tokens；每个
条件 3 个 seed、每 seed 1,500 请求。结果报告 p99；样本量不足以支持 p999
结论。

## 已运行矩阵

| 产物 | 覆盖范围 |
|---|---|
| `outputs/deepseek_v3_theoretical_service_factorial/` | 192 runs：media × GDS × GC profile 反事实组合、GC off/on、Layer-wise off/on、8/12 QPS、3 seeds、base efficiency |
| `outputs/deepseek_v3_theoretical_service_efficiency_envelope/` | 72 runs：native A/B、pessimistic/base/optimistic、GC on、Layer-wise off/on、8/12 QPS、3 seeds |
| `outputs/deepseek_v3_theoretical_service_gc_severe/` | 24 runs：native A/B 的 severe-GC 敏感度包络、8/12 QPS、Layer-wise off/on、3 seeds |
| `outputs/deepseek_v3_theoretical_service_analysis/` | matched-seed bootstrap 95% CI、GC on/off 和 severe-GC 效应表 |

## Native A/B 的服务级结果

下表为 base efficiency、GC on、Layer-wise on、三个 seed 的均值。`GC blocked`
是请求级 GC 窗口重叠的平均等待，不包含一般 SSD FIFO 排队。

| Offered QPS | SSD-A TTFT p99 | SSD-B TTFT p99 | B/A p99 | A 吞吐 | B 吞吐 | A/B GC blocked |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1,332.6 ms | 8,517.4 ms | 6.39× | 7.99 req/s | 7.77 req/s | 0.002 / 4.962 ms |
| 12 | 1,422.4 ms | 14,921.9 ms | 10.43× | 11.92 req/s | 11.10 req/s | 0.007 / 15.952 ms |

12 QPS、Layer-wise on 的 B/A TTFT p99 ratio 的 matched-seed bootstrap 95% CI
为 **[9.75×, 11.37×]**。这不是对某个商品 SSD 的预测；它是给定 A=20 GB/s
GDS、B=7 GB/s+56 GB/s host staging、base efficiency 和当前 GC 假设后的
条件结果。

Layer-wise 对两种设备均有效，但不足以抹平 SSD-B 的服务差异：12 QPS 下，
SSD-A 从 3,753.7 ms 降至 1,422.4 ms，SSD-B 从 28,828.0 ms 降至
14,921.9 ms。A 的反事实 GDS 开关进一步表明，在 A 的媒体和 GC profile
固定时，GDS 使 12 QPS / Layer-wise on 的 p99 降至 no-GDS 的 53.2%
（95% CI [45.3%, 63.6%]）。

## GC 的结论

native GC 参数下，A 的 GC on-minus-off TTFT p99 在 12 QPS / Layer-wise on
为 +0.4 ms（95% CI [0.0, 1.2] ms）；B 为 +362.5 ms（95% CI
[263.1, 424.4] ms）。将 A 的 GC profile 替换为 B 的 profile，仍只带来
约 0.1% 的 A p99 增量，说明在 A 的更快媒体/GDS 路径下，这一档 native-GC
尚未越过 Layer-wise 的可掩盖窗口。

这不是“GC 无害”的结论。severe-GC 只改变明确标注的理论 GC 参数：写入间隔
缩小到 10%，median stall 放大 100 倍。12 QPS / Layer-wise on 下：

| 条件 | native-GC TTFT p99 | severe-GC TTFT p99 | 放大倍数 | severe 吞吐 |
|---|---:|---:|---:|---:|
| SSD-A | 1,422.4 ms | 1,538.5 ms | 1.08× | 11.91 req/s |
| SSD-B | 14,921.9 ms | 921,586.0 ms | 62.84× | 1.34 req/s |

因此，数据支持的最终判断是：**SSD-A 在给定带宽和效率包络中对高并发推理服务
有稳定的条件性收益；其 GDS/媒体路径是当前 native 结果的主导来源。GC 缓解
在 native 假设中对 A 的增益较小，但在频繁、长暂停的 GC 条件下能决定服务
是否进入严重排队和吞吐崩塌。**

## 稳健性与复现

native B/A TTFT p99 ratio 在 GC on、Layer-wise on 下的效率包络为：

| Efficiency | 8 QPS B/A | 12 QPS B/A |
|---|---:|---:|
| optimistic | 4.79× | 7.45× |
| base | 6.39× | 10.43× |
| pessimistic | 10.31× | 19.85× |

方向在三档效率假设下未反转。复现命令：

```bash
python scripts/deepseek_v3_theoretical_service_experiment.py \
  --output-root outputs/deepseek_v3_theoretical_service_factorial \
  --requests 1500 --seeds 1,2,3 --qps 8,12 --efficiencies base \
  --scenarios a_native,a_no_gds,a_with_b_gc,a_no_gds_with_b_gc,b_native,b_with_gds,b_with_a_gc,b_with_gds_with_a_gc \
  --layerwise-modes 0,1 --gc-modes 0,1

python scripts/analyze_deepseek_v3_theoretical_service.py \
  --factorial-root outputs/deepseek_v3_theoretical_service_factorial \
  --efficiency-root outputs/deepseek_v3_theoretical_service_efficiency_envelope \
  --severe-root outputs/deepseek_v3_theoretical_service_gc_severe \
  --output-root outputs/deepseek_v3_theoretical_service_analysis
```

若未来取得 NPU operator/fabric/CPU staging 或 SSD read/write/GC trace，只需
替换效率与 GC 参数，重新运行同一矩阵；报告中的数值结论必须随之更新。
