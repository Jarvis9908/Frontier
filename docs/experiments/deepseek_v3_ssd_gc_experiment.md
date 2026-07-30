# DeepSeek-V3 多级 KV Cache / SSD GC 实验设计与能力审计

## 实验目标与待验证假设

本实验面向多用户、高并发的大模型在线推理服务。目标集群部署 DeepSeek-V3，
并配置 HBM、主机内存和 SSD 多级 KV Cache。发生 Prefix Cache below-hit 时，
系统从 SSD 按层预取 KV Cache；请求完成后，再将需要保留的 KV Cache
异步卸载到 SSD。

Layer-wise prefetch 的收益来自计算与 IO 的流水并行。对第 \(l\) 层，若该层
KV 读取及排队时间 \(T_{\mathrm{io},l}\) 不超过可用于重叠的计算窗口
\(T_{\mathrm{overlap},l}\)，IO 基本不会增加该层的关键路径；反之，未被掩盖的
时间近似为：

```text
T_exposed,l = max(0, T_io,l - T_overlap,l)
```

SSD 垃圾回收（GC）可能使读取出现低频长尾，并令
`T_io,l > T_overlap,l`。在高并发和持续异步写回条件下，GC 还可能通过共享
SSD 队列把单次长尾放大为多个请求的排队延迟。因此，本实验不只比较盘的峰值
带宽，而是验证以下可证伪假设：

1. **H1——Layer-wise 掩盖假设**：无 GC 或 GC 未与读取重叠时，layer-wise
   prefetch 能显著降低 SSD KV load 暴露到 TTFT 关键路径上的时延。
2. **H2——GC 破坏掩盖假设**：GC 导致的读取等待会提高
   `T_exposed,l > 0` 的层和请求比例，并使 TTFT 尾部劣化；其影响在高负载下
   因 IO 排队而放大。
3. **H3——服务劣化假设**：随着 GC 发生频率和并发负载上升，劣化不只体现为
   少数请求的 SSD read latency 尖峰，还会体现为 TTFT p99/p999 上升、完成
   吞吐下降或 SLO 达标率下降。
4. **H4——SSD-A 集群收益假设**：相对于普通 SSD-B，具备 GDS 和 GC 缓解能力
   的 SSD-A 能降低 layer-wise 掩盖失败率及 TTFT 尾延迟，并在相同 SLO 下
   支撑更高 offered QPS。

H4 的产品级比较同时包含媒体带宽、GDS 路径和 GC 行为差异，不能直接说明收益
来自哪一项。实验必须进一步交换或关闭 GDS、GC profile 和 layer-wise 因子，
分别报告端到端产品收益与各机制的独立贡献。只有当 SSD-A 的优势能够传导到
请求级或服务级指标，并具有统计置信区间时，才判定其对集群推理服务有实际
收益；仅有 SSD 峰值带宽或单次 IO latency 优势不足以支持该结论。

## 结论

本实验已经完成理论包络、正交机制矩阵和 GC 重叠微实验。由于没有实测
operator、fabric、CPU staging 和 SSD GC trace，最终结论是
**theory-only conditional**，不是目标硬件的实测性能预测。

在已给峰值带宽与显式效率区间内，SSD-A/GDS 的 KV load 下界始终优于
SSD-B/non-GDS。以 BF16 MLA KV、TP8、64K cached prefix、70% SSD /
50% host-link 效率为例，每 NPU 的纯 load 下界为：

- SSD-A/GDS：328.95 ms；
- SSD-B/non-GDS：1104.34 ms；
- B/A = 3.36×。

在 pessimistic/base/optimistic 三组效率假设下，B/A 分别为
3.45×/3.36×/3.32×，方向不反转。该比值只覆盖 KV load，不等于 TTFT
或系统吞吐比值。

修正异步写完成时机后，17-session trace 的原生 ms 级 GC 与 replay load
没有相交：常规矩阵 32 个单元和加速写阈值的 3-seed stress 矩阵 48 个单元
均为 `gc_blocked_p99=0`。这说明在“请求间隔 1 s、GC stall 为 ms 级”的
相位条件下，GC 不暴露到 TTFT；不能据此推出真实设备 GC 没有影响。

确定性微实验确认了条件机制：load 若在 full-block GC 窗口内到达，额外
排队近似为 `max(0, gc_end - load_arrival)`。Layer-wise 可以隐藏带宽传输，
但不能隐藏这段 GC queue wait。GC 的真实发生概率和尾部分布仍无法由峰值
带宽推出。

本分支已经补齐三个确定性入口问题：

1. `deepseek-v3` 能被识别为 61 层、256 routed experts、Top-8、58 个 MoE
   层、MLA、FP8 serialized checkpoint，而不是 Dense 模型。
2. 增加 `theoretical_288g` / `theoretical_8gpu` 实验硬件元数据。
3. KV dtype 可独立设置为 BF16/FP16（2 byte）或 FP8（1 byte）；GC 触发
   可用绝对写入量配置，不再被 64TB 物理容量绑死。

## 已确认硬件输入

```text
Accelerator codename: NPU
Nodes:                8
NPU per node:         8
CPU per node:         2
SSD per node:         4
SerDes per NPU:       60 lanes
Rate per lane:        112 Gbit/s = 14 GB/s
NPU peer link:        4 lanes = 56 GB/s one-way
Intra-node topology:  8-NPU full mesh
Inter-node injection: 56 GB/s one-way through Switch
```

每个 NPU 与另外 7 个 NPU 做四 lane full-mesh 时占用 28 lanes。60 lanes 的
总串行化上限为 840GB/s，但不能同时全部计给节点内通信、跨节点通信和
存储。第一版将 GPU-peer 和跨节点 injection 分别建模为 56GB/s；Switch
暂按 non-blocking，待得到 oversubscription/uplink 数据后替换。

节点内 NUMA 与 SSD 映射已经确定：

```text
NUMA0: CPU0 ─ NPU0, NPU1, NPU2, NPU3
              SSD0 -> NPU0, NPU1
              SSD1 -> NPU2, NPU3

NUMA1: CPU1 ─ NPU4, NPU5, NPU6, NPU7
              SSD2 -> NPU4, NPU5
              SSD3 -> NPU6, NPU7

CPU0 <-> CPU1
每个 NPU <-> L1 Switch
```

SSD-A 的每块盘分别建立两条独占 x4 GDS 链路，一条连接其服务的每块
NPU；链路不会在两块 NPU 之间争用，但两条链路仍共享该 SSD 的 40GB/s
读取和 20GB/s 写入媒体能力。SSD-B 没有 GDS，路径固定为
`SSD -> local CPU/DRAM -> NPU`，同 NUMA 域的两块 SSD 与四块 NPU 会
竞争 CPU staging、内存带宽和 CPU-NPU 链路。CPU0/CPU1 互联参数未知，
主实验保持 NUMA-local；跨 NUMA 访问作为单独敏感度组。

机器可读拓扑位于
`data/config/hardware/npu_8node_ssd_topology.json`。

原版 DeepSeek-V3 权重为 FP8，官方 demo 将默认 tensor dtype 设为 BF16，
因此主实验将 MLA KV cache 设为 BF16（2 byte）。FP8 KV cache 作为额外
敏感度组，而不是“原版精度”主组。

## 能力对照

| 目标 | 现状 | 判断 |
|---|---|---|
| 8 节点 × 8 GPU | 一个 64-GPU replica 可表示；物理节点大小为 8 | 可表达 |
| DeepSeek-V3 MLA/MoE | 模型入口已修复 | 可表达结构 |
| TP/DP/EP | `TP8 × DP8` attention，`TP1 × EP64` MoE，共享 64-GPU domain | 可行候选，不代表最优 |
| PP | 当前要求层数被 PP 整除；61 层只能 PP1 或 PP61 | 本实验采用 PP1 |
| HBM Prefix Cache | vLLM-v1 block hash cache | 已有 |
| SSD below-hit | DP-local striped SSD tier；load 后分配真实 HBM carry blocks | 已实现并回归 |
| GDS | load 为 SSD→GPU 单段；非 GDS 为 SSD→DRAM→GPU | 已有解析路径 |
| Layer-wise load | 解析流水公式 + overlap efficiency | 已有，但每层 compute 需标定 |
| 异步 store | GPU→DRAM 同步，DRAM→SSD 异步两阶段 | 已有 |
| SSD GC 长尾 | 写阈值 + lognormal stall + full-block/degraded policy | 已有机制；参数未标定 |
| 高并发 SSD 争用 | 每盘串行 media queue；相关 shard 取最慢盘 barrier | 已实现简化模型 |
| 32 块 SSD 独立 GC | 8 个 DP-local 组 × 每组 4 个独立 drive/GC 状态机 | 已实现 |
| 理论 GPU 峰值→推理时延 | 当前执行时延依赖 profiling 或 dummy | 不足 |
| CPU 2 路争用 | 仅有 host-link 带宽，没有 CPU 核/内存/线程池资源模型 | 不足 |

## 并行配置

首选可行配置：

```text
PP=1
Attention: TP=8, DP=8
MoE:       TP=1, EP=64
```

理由：

- Attention 与 MoE 的并行域都是 64 GPU，符合 Frontier 的 shared-domain
  约束。
- 256 个 routed experts / EP64 = 每 GPU 4 个 experts；每 token 激活 8 个
  experts。
- 61 层无法均匀切成 8 个 PP stage，当前实现也不支持 uneven PP。
- 参数计数器给出的近似值为每 GPU 12.56B 参数；FP8 权重大约 12.56GB，
  在 288GB HBM 上 PP1 具备容量可行性。该数字仍需用实际 serving runtime
  的 non-KV memory profile 校准。

需要补充目标机器的 GPU 间网络拓扑、节点内/节点间带宽与时延后，才能比较
`TP8/EP64`、`TP16/EP32` 等候选的效率。仅有 PCIe 112GB/s 不能决定 EP
all-to-all 成本。

## 当前逻辑 SSD 的参数映射

目标机器每节点 8 GPU、4 SSD，共 8 节点。当前 backend 是一个逻辑 tier，
因此使用“每 GPU 等价值”，避免错误地把 32 块盘的总容量/总带宽与单份 KV
block 相除：

```text
SSD-A capacity = 8*4*64TB / 64GPU = 32TB/GPU-equivalent
SSD-A read     = 4*40 / 8 = 20GB/s/GPU-equivalent
SSD-A write    = 4*20 / 8 = 10GB/s/GPU-equivalent

SSD-B (代表性 Gen5 企业盘) read  = 4*14 / 8 = 7GB/s/GPU-equivalent
SSD-B (代表性 Gen5 企业盘) write = 4*10 / 8 = 5GB/s/GPU-equivalent
```

SSD-B 数字只是代表性基线，不应替代最终选定型号的数据表。容量和顺序带宽
也不能推出 GC stall 的频率或尾部分布。

## 实验矩阵

必须做因子拆分，不能只比较“A=GDS+好 GC”和“B=无 GDS+差 GC”，否则无法
归因：

1. `A native` 与 `B native`：端到端产品组合差异。
2. `A GDS on/off`：固定 A 媒体与 GC，只看 GDS。
3. `B GDS on/off`：固定 B 媒体与 GC，只看 GDS。
4. `A with B-GC` 与 `B with A-GC`：交换 GC profile，分离 GC 缓解收益。
5. 每种情形做 `GC off/on × layerwise off/on`。
6. 每个情形至少 30 个随机种子；p999 建议累计至少 10 万个完成请求。
7. 负载用 offered QPS 从低到过载扫点，至少覆盖约 30%、50%、70%、85%、
   95% 稳态利用率。利用率需要先用无 GC 预跑测出，不能预设固定 QPS。

核心指标：

- TTFT/TPOT/E2E 的 p50、p95、p99、p999；
- 吞吐量、完成率、排队时间；
- Prefix HBM hit、SSD below-hit、recompute 比率；
- SSD load/store bytes、IO queue depth/等待时间；
- GC pass 次数、stall 分布、GC 与请求尾延迟的时间相关性；
- `raw IO > per-layer compute` 的层/请求比例，即 layer-wise 掩盖失败率。

统计分析采用 matched seeds，并报告 bootstrap 95% CI。主效应用四因子模型
分析：media bandwidth、GDS、GC profile、layerwise，另外加入 load level
的交互项。

## 数据准备

请求 trace 至少包含：

- `arrived_at`；
- `num_prefill_tokens`、`num_decode_tokens`；
- session ID；
- 完整且稳定的 `block_hash_ids`，使多轮会话确实复用 prefix。

使用 `scripts/generate_deepseek_v3_agent_trace.py` 生成机制测试 trace。正式
实验应从匿名化真实日志拟合到达间隔、上下文长度、输出长度、session turn
数和 prefix reuse 分布，并保留训练/验证两套 trace。

在无真实日志的当前阶段采用下列合成设计：

- 到达过程：Poisson；绝对 QPS 不预设，先找 no-GC 饱和点，再按
  30%/50%/70%/85%/95%/110% 饱和负载生成。
- 输入长度：分层点 1K、4K、16K、64K、256K、512K、1M；另加
  log-uniform 混合组，避免只看少数离散点。
- 输出长度：16、32、64、128 tokens，主组为 32/64。
- Prefix reuse：0%、25%、50%、75%、90%、99%、100%。
- 100% reuse 组同时保留至少一个新 block 的对照，防止“纯 cache hit”
  与正常 admission 路径的实现差异混入结论。

SSD-B 已知压力过程为 `bs=128K, iodepth=32`，顺序写满两遍后转随机写，
再持续随机写以诱发 GC。该信息用于定义稳态 GC stress protocol；因为没有
latency 输出，不能据此生成 GC stall 数值。

硬件数据按三层准备：

1. **最低可运行**：峰值算力/带宽，只做敏感度区间。
2. **推荐**：GPU operator profiling、NCCL collective profiling、
   GDS/non-GDS fio 或 cuFile benchmark。
3. **发表级**：稳态与预条件化 SSD 下的 read/write latency trace，包含
   GC、不同队列深度、读写混合、block size、温度/空间占用。

## 运行

默认只生成命令清单，不执行：

```bash
python scripts/deepseek_v3_ssd_gc_experiment.py
```

未标定机制运行必须显式确认：

```bash
python scripts/deepseek_v3_ssd_gc_experiment.py \
  --execute --allow-mechanism-only --seeds 1,2,3
```

清单位于 `outputs/deepseek_v3_ssd_gc/command_manifest.json`，并明确带有
`mechanism-only-uncalibrated` 状态，避免把 dummy 结果误写成硬件结论。

## 已完成实验与产物

1. 理论包络：
   `outputs/deepseek_v3_theoretical_envelope/transport_envelope.csv` 与
   `gc_assumption_envelope.csv`。BF16 KV 为 70,272 B/token/NPU，FP8 为
   35,136 B/token/NPU。
2. 完整八组合筛选矩阵：
   `outputs/deepseek_v3_ssd_gc_factorial_final/`，32/32 runs 完成，
   64 个 request/system artifacts 哈希全部通过。
3. 3-seed GC stress 矩阵：
   `outputs/deepseek_v3_ssd_gc_factorial_stress/`，48/48 runs 完成，
   96 个 request/system artifacts 哈希全部通过。
4. GC 条件微实验：
   `outputs/deepseek_v3_ssd_gc_final/micro_gc_envelope.csv`，覆盖
   low/base/high 假设的 p50/p99 stall。
5. 32-request、512-prefill、32-decode、50% reuse 的 no-GC 上界点：
   A/B 在 offered 0.4 QPS 时 achieved 均约 0.339 QPS，效率约 84.8%，
   表明该工作负载的饱和拐点低于 0.4 QPS；由于只有一个完整点，不声称
   已精确 bracket。

正交矩阵的带宽机制结果（496 cached tokens replay）：

| 条件 | raw load | layerwise 后 | 隐藏比例 |
|---|---:|---:|---:|
| A / GDS | 1.743 ms | 0.371 ms | 78.7% |
| A / no-GDS | 2.365 ms | 0.504 ms | 78.7% |
| B / GDS | 4.979 ms | 1.061 ms | 78.7% |
| B / no-GDS | 5.602 ms | 1.194 ms | 78.7% |

这里的 78.7% 来自预设 `overlap_efficiency=0.8` 和 dummy per-layer compute，
属于模型响应，不是硬件测量。

## 后续开发门

已完成的语义门：

1. 每盘串行 IO、独立 drive/stripe/GC 和 slowest-drive barrier；
2. GC write accounting 移到真实 stage-2 End；
3. below-hit 为每个加载 block 分配 HBM carry block；
4. `media × GDS × GC-profile` 八组合正交化；
5. matched-seed effect/Bootstrap 分析与理论包络产物。

在“只能使用理论值”的约束下，不再把下列项目列为本轮可完成门，而是结论
边界：

1. dummy compute/analytical fabric 不能给出真实 TTFT/TPOT/吞吐；
2. 非 GDS CPU 核、内存控制器与线程池争用未显式建模，只能用 host-link
   效率区间包络；
3. GC 频率、stall 分布、温度/写放大/预条件化效应无实测依据；
4. 无真实 workload trace，不能估计 GC 与 load 相位重叠概率；
5. 当前样本不支持 p999；若未来获得实测输入，应重新跑 30 seeds，并累计
   至少 10 万完成请求。
