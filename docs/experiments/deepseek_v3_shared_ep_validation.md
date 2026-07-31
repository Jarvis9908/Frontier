# DeepSeek-V3 Attention DP8 / MoE EP64 共享容量验证

日期：2026-07-31

分支：`codex/deepseek-v3-shared-ep-validation`

## 目的

上一版理论服务实验把 8 个 Attention DP group 当作独立计算时间线，但固定
配置中的 MoE 使用全局 EP64。为了判断该简化是否会改变 SSD-A/SSD-B 的服务级
结论，本阶段增加两个明确的容量包络：

- `independent`：原模型，8 个 DP group 不竞争全局 EP 容量；
- `shared_fcfs`：所有请求将 58 个 MoE 层的聚合专家服务需求提交给一个全局
  EP64 FCFS server。

`shared_fcfs` 是容量敏感性上界，不是逐层、可重叠、支持 batching 的精确
DP/EP 调度器。其用途是判断是否值得优先开发完整共享 EP 模型。

## 实验设计

- 场景：SSD-A native、SSD-B native；
- EP 模式：`independent`、`shared_fcfs`；
- GC：off/on；
- Layer-wise：on；
- QPS：2.8、4.7、6.6、8.0、8.9、10.4；
- Seeds：1、2、3；
- 每个单元：1,500 requests；
- 总计：144 runs。

混合 workload 的平均 EP64 专家服务需求为 105.88 ms/request，对应理论容量
约 9.45 req/s。QPS 点近似覆盖该容量的 30%、50%、70%、85%、95% 和 110%。

运行命令：

```powershell
.\.venv\Scripts\python.exe scripts\deepseek_v3_theoretical_service_experiment.py `
  --output-root outputs\deepseek_v3_shared_ep_load_sweep `
  --requests 1500 --seeds 1,2,3 `
  --qps 2.8,4.7,6.6,8.0,8.9,10.4 `
  --efficiencies base --scenarios a_native,b_native `
  --layerwise-modes 1 --gc-modes 0,1 `
  --ep-capacity-modes independent,shared_fcfs

.\.venv\Scripts\python.exe scripts\analyze_deepseek_v3_shared_ep_validation.py `
  --input-root outputs\deepseek_v3_shared_ep_load_sweep `
  --output-root docs\experiments\results\deepseek_v3_shared_ep_validation
```

## 关键结果

下表为 GC on、3 seeds 的均值。

| SSD | QPS | 独立 DP p99 | 共享 EP p99 | 共享/独立 | 共享 EP 吞吐 |
|---|---:|---:|---:|---:|---:|
| A | 2.8 | 1.33 s | 1.34 s | 1.00× | 2.80 req/s |
| A | 4.7 | 1.33 s | 1.45 s | 1.09× | 4.70 req/s |
| A | 6.6 | 1.33 s | 3.91 s | 2.94× | 6.58 req/s |
| A | 8.0 | 1.33 s | 18.17 s | 13.64× | 7.91 req/s |
| A | 8.9 | 1.33 s | 115.18 s | 86.43× | 6.59 req/s |
| A | 10.4 | 1.35 s | 1,476.52 s | 1087.51× | 0.95 req/s |
| B | 2.8 | 4.43 s | 4.46 s | 1.01× | 2.79 req/s |
| B | 4.7 | 5.15 s | 5.43 s | 1.05× | 4.64 req/s |
| B | 6.6 | 6.98 s | 11.31 s | 1.52× | 6.44 req/s |
| B | 8.0 | 8.52 s | 36.65 s | 3.73× | 7.02 req/s |
| B | 8.9 | 9.66 s | 157.19 s | 14.64× | 5.11 req/s |
| B | 10.4 | 11.60 s | 1,529.76 s | 129.94× | 0.92 req/s |

共享 EP 模式下，B/A TTFT p99 比值随负载变化：

| QPS | B/A p99 | B/A 吞吐 |
|---:|---:|---:|
| 2.8 | 3.33× | 1.00× |
| 4.7 | 3.74× | 0.99× |
| 6.6 | 3.45× | 0.98× |
| 8.0 | 2.36× | 0.89× |
| 8.9 | 1.72× | 0.79× |
| 10.4 | 1.04× | 0.96× |

## 观察

1. 低于约 50% EP 容量时，共享 EP 对结果影响很小，SSD-A/B 的 KV 路径差异
   仍是 TTFT p99 的主要差异来源。
2. 约 70% 容量开始，共享 EP 排队明显改变 TTFT。
3. 85% 以上时，上一版独立 DP 模型严重低估尾延迟。
4. 超过理论 EP 容量后，A/B 都由 EP 排队主导，B/A p99 比值趋近 1；此时
   继续用 SSD 指标解释系统尾延迟会产生错误归因。
5. 当前 native GC 假设相对 EP 排队仍是次要因素。该观察只对当前假设成立，
   不代表真实 SSD GC 不重要。

## 下一步方向

结果表明共享 EP 语义是正式高负载实验的前置条件，优先级高于扩大 SSD GC
矩阵。下一阶段应：

1. 在 Frontier 主 DES 中建立 Attention DP-local stage 与全局 EP64 stage
   的共享资源和同步事件；
2. 允许来自不同 DP group 的 token 在 EP stage batching，而不是采用本阶段
   的单 server 请求级 FCFS 上界；
3. 分离 EP compute queue、all-to-all fabric queue 和 SSD queue；
4. 用相同 workload 对主 DES、`independent` 下界和 `shared_fcfs` 上界做
   sandwich validation；
5. 在完整模型完成前，SSD 机制实验限制在约 30%–50% EP 容量；高负载结果
   仅作为敏感性包络，不作为设备结论。

## 结论边界

本阶段证明了上一版服务结论对共享 EP64 容量假设高度敏感，尤其在 70% 以上
负载。它没有证明 `shared_fcfs` 的绝对 TTFT 是真实值。当前最合理的决策是
暂停扩大正式 SSD-A/B 高负载矩阵，先补全主 DES 的跨 DP/EP 资源调度。
