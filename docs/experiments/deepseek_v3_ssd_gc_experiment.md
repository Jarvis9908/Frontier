# DeepSeek-V3 多级 KV Cache / SSD GC 实验设计与能力审计

## 结论

当前代码可以做“机制与敏感度实验”，但不能仅凭峰值 FLOPS、HBM/PCIe
带宽和 SSD 顺序带宽，给出两款真实 SSD 的可信定量收益。提交实验结论前还
需要计算/网络标定、SSD GC 尾延迟标定，以及多 SSD 并发队列模型。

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
| SSD below-hit | 已有单逻辑 SSD tier | 有，但缺多盘队列/节点局部性 |
| GDS | load 为 SSD→GPU 单段；非 GDS 为 SSD→DRAM→GPU | 已有解析路径 |
| Layer-wise load | 解析流水公式 + overlap efficiency | 已有，但每层 compute 需标定 |
| 异步 store | GPU→DRAM 同步，DRAM→SSD 异步两阶段 | 已有 |
| SSD GC 长尾 | 写阈值 + lognormal stall + full-block/degraded policy | 已有机制；参数未标定 |
| 高并发 SSD 争用 | 空闲时多个 IO 可各自获得完整带宽 | 不足 |
| 32 块 SSD 独立 GC | 每 replica 只有一个 SSD GC 状态机 | 不足 |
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

每个实际执行的 run 还必须生成并通过 `op_chrome_trace.json` 自动校验。
完整的机器验收、人工 Perfetto 复核和输出归档要求见
`docs/experiments/deepseek_v3_experiment_validation_standard.md`。

## 后续开发门

在开展最终实验前按顺序补齐：

1. SSD 全局带宽/队列资源：空闲时并发 IO 也必须共享带宽。
2. 8 节点 × 4 SSD 的独立 drive/stripe/GC 状态；请求完成时间取相关 shard
   的尾部，而不是单逻辑盘。
3. GC 在真实 SSD write completion 后触发；当前成员写入与 GC accounting
   仍早于异步 stage-2 完成。
4. below-hit 数据真实占用 HBM block，避免 token-skip 只减计算、不占容量。
5. 用 profiling predictor，或新增经过验证的 roofline predictor；dummy
   只能做事件链验证。
6. 用目标 fabric 标定 EP all-to-all、TP collective 和跨节点拓扑。
