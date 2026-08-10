# SSD GC 对 LLM 推理服务的影响：原理、真实机制与实验建议

> 状态：调研 + 理论论证（2026-08-06）；v2 实验设计已确认并写入 `docs/experiments/ssd_gc_longtail_online.md` §13。
> 用途：为 `docs/experiments/ssd_gc_longtail_online.md` 的 v2 实验重设计提供依据。
> 方法：一手来源调研（FAST/USENIX/arXiv/官方文档）+ Frontier 本地机制核查 + 上轮实验数据校准。

## 1. SSD GC 原理与真实影响（一手来源）

### 1.1 为什么存在 GC

- NAND 闪存有"写前擦除"（erase-before-write）约束：数据不能原地覆盖，FTL（闪存转换层）以日志式写入把新数据写到空闲页，被覆盖页变为"无效页"，需要 GC 回收：把 victim block 中的有效页迁移到空闲块，再擦除整个块 [FusionRAID (FAST'21)](https://www.usenix.org/system/files/fast21-jiang.pdf)。
- GC 的代价包括：有效页迁移（额外读写）、块擦除（耗时操作）、与用户 I/O 争用闪存通道带宽与控制器资源，造成路径冲突和长尾延迟 [GC Bypass (IEEE, 2026)](https://ieeexplore.ieee.org/document/11397511)。
- 写放大（WAF）：GC 迁移的额外写放大真实写入量；过度配置（over-provisioning）、TRIM、写入模式与利用率决定 GC 频率与强度。

### 1.2 GC 的量化影响

- **阻塞与超长暂停**：FusionRAID 对 6 款 SSD 的实测表明，GC 期间请求在 SSD 内部被阻塞，GC 结束后成批完成；在持续写入负载下，一旦触发 GC，I/O 延迟可**远超过 100 ms**，性能劣化持续约 **60 s**；同一组 SSD 阵列中，3 块经历 GC 的盘 P999 延迟比其他盘高 **23 倍以上**，且阵列会放大单盘抖动 [FusionRAID (FAST'21)](https://www.usenix.org/system/files/fast21-jiang.pdf)。
- **性能悬崖**：GC 会造成 90 到 99.99 百分位区间内的响应时间尖峰（"performance cliff"）；主动 GC（PreGC）可缓解尖峰，但会带来少量额外写放大 [Observation and Optimization on Garbage Collection of Flash Memories (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8307601/)。
- **长尾治理收益**：将 GC 与 FTL 解耦（GC bypass）可把 **p99.99 长尾延迟降低最多 25%** [GC Bypass (IEEE, 2026)](https://ieeexplore.ieee.org/document/11397511)；多租户 SSD 场景下，面向多租户的 GC 调度（iGC）把平均响应时间降低 37%/15%、**p99 尾延迟降低 46%/26%** [iGC (2025)](https://www.sciencedirect.com/science/article/abs/pii/S0950705125020519)。
- **宿主控制的 GC 可把最坏延迟压到亚毫秒**：把 GC 限制在物理盘子集、前台 I/O 分流到其他盘，可将延迟稳定性提升 40 倍，99.9999 百分位延迟降到亚毫秒级 [Providing QoS through host controlled flash SSD garbage collection and multiple SSDs](https://www.infona.pl/resource/bwmeta1.element.ieee-art-000007072819)。
- **ZNS 方向**：主机托管（host-managed）移除了盘内 GC，但 zone reset 本身也可能产生多次块擦除和尾延迟，需要固件/调度优化 [Preemptive Zone Reset Design within Zoned Namespace SSD Firmware (2023)](https://scholarworks.sogang.ac.kr/item/8d5aa52e-2292-49b8-8956-eb4533eedaa5)。

### 1.3 影响因素与池化存储

- 影响因素：写强度与写模式、SSD 利用率/寿命、OP 比例、TRIM、GC 调度策略、固件 QoS、多租户共享。
- 池化/远程存储：存储服务器由多块 SSD 组成、多租户共享时，单盘 GC 的尾部会污染共享池（iGC 正是针对该场景）；RAID/阵列会进一步放大单盘抖动（FusionRAID）。
- 对 LLM 推理的含义：**KV cache 落在 SSD/RPS 层后，GC 尖峰直接作用在 KV 读路径上**；存储池共享意味着其他租户的写流量也可能触发 GC 并影响本服务的读。

## 2. LLM 推理与 KV Cache 分层

### 2.1 前缀缓存语义（官方定义）

- vLLM Automatic Prefix Caching：新请求与已有请求共享前缀时直接复用 KV，**跳过共享部分的计算**；APC 只减少 prefill 阶段时间，不减少 decode 时间 [vLLM APC 文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html)。
- SGLang RadixAttention：块级/最长前缀匹配的 KV 复用，在 agent 控制类负载上吞吐最高提升 6.4× [SGLang (arXiv:2312.07104)](https://arxiv.org/abs/2312.07104)。

### 2.2 多级 KV 缓存的分层机制

- vLLM 多级 offload：CPU 是主层（primary tier，与 GPU 直连），SSD/网络等次级层通过 CPU 中转；**写路径级联写穿到所有次级层，读路径必须先提升到 CPU 主层再进 GPU（staged promotion）**；按请求批量提交传输；ref_cnt 防驱逐 [vLLM tiering manager 文档](https://docs.vllm.ai/en/v0.22.1/api/vllm/v1/kv_offload/tiering/manager/)。
- Dynamo FlexKV 集成：GPU → CPU → SSD/Cloud 三级块级缓存 [FlexKV 集成文档](https://raw.githubusercontent.com/ai-dynamo/dynamo/refs/heads/main/docs/integrations/flexkv-integration.md)。
- LMCache：KV 可存 CPU 内存、本地盘、远端盘、Redis；用大 chunk 而非小页提升带宽利用率（1–2 MB 才能达到 PCIe 5.0 带宽的 75–80%，16 MB 才能打满网络）；**支持"计算当前层的同时预取下一层 KV"的流水线**（与 Frontier layerwise 机制同构）[LMCache (arXiv:2510.09665)](https://arxiv.org/abs/2510.09665)。
- Mooncake：利用 GPU 集群中空闲 CPU/DRAM/SSD 做 KV 分布式缓存；面向 SLO 的 KV 调度 + 预测式早期拒绝；长上下文场景相对基线吞吐最高 +525%，线上多承接 75% 请求 [Mooncake (arXiv:2407.00079)](https://arxiv.org/abs/2407.00079)。
- InfiniGen：长文本生成中基于注意力分数动态管理 CPU 侧 KV 并预取，减少 HBM 容量压力 [InfiniGen (OSDI'24)](https://www.usenix.org/system/files/osdi24-lee.pdf)。

### 2.3 长上下文下 TTFT 的主导因素

- LMCache 的综述性结论：上下文超过 8–16K 后，**TTFT 主要由 prefill 主导**；交互应用的尾延迟（p95/p99）与中位数同等重要 [LMCache (arXiv:2510.09665)](https://arxiv.org/abs/2510.09665)。
- DistServe：LLM 服务按 TTFT（prefill）与 TPOT（decode）分别约束，以 goodput（满足双 SLO 的吞吐）为优化目标；SLO 是应用给定的，不存在普适绝对值 [DistServe (OSDI'24, arXiv:2401.09670)](https://arxiv.org/abs/2401.09670)。

## 3. Agent 长输入短输出工作负载特征

- TraceLab：约 4,300 个 coding-agent 会话、约 35 万 LLM 步骤、43 万次工具调用；特征是**长上下文 + 短输出、工具调用重尾、高但不完美的前缀命中率、人工节奏的空档**；实测中位数上下文约 86K（Codex）/123K（Claude Code），输出中位数约 252 token，token 加权全局前缀命中率 **95.7%**，用户发起步骤命中率 **84.4%** [TraceLab (arXiv:2606.30560)](https://arxiv.org/abs/2606.30560)。
- Dynamo agentic inference：Claude Code 连续调用命中 **85–97%**，agent swarm 聚合命中 **97.2%**；缓存读/写比 **11.7×**，系统提示词 + 会话前缀是"写一次、读很多次"（WORM）；工具调用间隙造成分钟级空档，需要 cache pinning/TTL [Dynamo agentic-inference digest](https://raw.githubusercontent.com/ai-dynamo/dynamo/ce0cb901bd0b75cca996d9541e981f47f490b77a/docs/digest/agentic-inference/agentic-inference.md)。
- vLLM DeepSeek-V4 前缀缓存 PR：14 个并发 1M 上下文请求在选择性 SWA 保留下命中率 >95% [vLLM PR #43447](https://github.com/vllm-project/vllm/pull/43447)。

## 4. 真实影响机制与成立区间：理论论证

### 4.1 变量定义（与 Frontier 仿真语义一一对应）

对单个 warm（前缀命中）请求：

- 输入长度 L，命中率 h（前缀中命中比例），输出短（≈256）。
- 每层加载字节：`B_i ≈ h·L·ρ`（ρ 为每 token 每层 KV 字节；V4 ≈ 584 B/token/layer，K3 MLA ≈ 1024 B/token/layer + KDA 状态）。
- 每层计算时间：`C_i ≈ (1−h)·L·c`（只算未缓存新 token；vLLM APC 官方语义如此，Frontier 执行批次亦如此，见 §5）。
- 每层加载时延：`L_i = B_i / BW_eff + fixed`（BW_eff 为池/链路有效带宽，含争用与效率）。
- GC 事件：单次 I/O 以概率 p 遭遇 stall 时长 S（mixture 模式）；或 GC pass 持续 T 秒阻塞其窗口内全部 I/O（pass 模式）。
- 流水线吸收余量：layerwise + 管道深度 d 下，某层 stall 能被前序/并行层计算吸收的头room 约为 `α·C̄`（α≈1～d）。

### 4.2 暴露公式

单次 stall 的暴露增量：

```
exposed ≈ max(0, S − (α·C̄ − L_i))
```

请求级 TTFT 增量（无排队时）≈ 各暴露事件之和；有排队时，一次 stall 还会通过"车队效应"（convoy）拖慢其后的所有请求，增量被放大。

### 4.3 四个成立区间

1. **掩蔽区间**：`S ≤ α·C̄`。每层计算足以吸收 stall，GC 完全不可见。上轮实验 V4 128K 冷请求（C/层≈677 ms，S=100 ms）即属此区间。
2. **尾延迟区间**：`S > α·C̄`，但 `p·I` 小（I 为每请求 I/O 次数）。GC 只抬高 p99/p99.9，中位数几乎不变；需要足够样本才能统计到。上轮 128K warm（C/层≈32 ms）即属此区间，但 p=5e-4 时事件太少（每 run 平均 <1 次），故聚合结果不可见。
3. **饱和/传播区间**：系统利用率高时，任何 stall 都会阻塞当前 batch 并延迟后续 batch，p50 也开始劣化，SLO 违规从"尾事件"变成"服务劣化"。这是"GC → 服务不可用"主张最有力的区间。
4. **存储带宽受限区间**：`L_i ≥ C_i`（带宽不足/争用严重时），加载本身成为关键路径，GC stall 1:1 进入 TTFT；同时写入量大时 GC 频率随 write volume 上升，形成"写多 → GC 多 → 读更慢"的正反馈。

### 4.4 用 V4 实测数字校准（上轮实验数据）

| 场景 | 每层计算 C̄ | 每层 load L_i | S=100ms 是否暴露 | 区间 |
| --- | ---: | ---: | --- | --- |
| 128K 冷（h≈0） | ≈677 ms | ≈0 | 否 | 掩蔽 |
| 128K warm（h≈95%） | ≈32 ms | ≈0.7 ms（实测总 load 43 ms/61 层） | **是** | 尾延迟 |
| 32K warm（h≈95%） | ≈8–10 ms | 更小 | **是** | 尾延迟/饱和 |
| 1M warm（h≈95%） | ≈265 ms | ≈几 ms | 部分 | 掩蔽边缘 |

（数据来源：`outputs/experiments/ssd_gc_longtail/deepseek_ai_deepseek_v4_pro/online_serving/p1_focus_v4_rps_gc_128k_h95_baseline_f100_1/request_metrics.csv`：冷请求 TTFT≈41.3 s、warm 请求 cached=124,416、TTFT≈2.06 s、layerwise load 43 ms。）

### 4.5 对 agent 高命中负载的推论

- **命中率同时从两个方向改变平衡**：`C_i` 缩到 `(1−h)` 比例，`L_i` 涨到 `h` 比例。所以"长上下文掩蔽 GC"只在冷请求/低命中下成立；**agent 高命中长输入恰恰把系统推进尾延迟/饱和区间**。
- WORM 模式（读:写≈11.7:1）降低自身写量 → **降低由 write volume 驱动的 GC 频率**，但无法消除后台 GC 和其他租户写流量产生的读路径尾尖峰；因此"高命中更容易触发 GC"不准确，准确说法是"高命中让每次 GC 尖峰更容易暴露在 TTFT 上"。
- 真实 GC 尖峰是**时间相关突发**（GC pass 阻塞一段窗口内的一批 I/O，FusionRAID 实测 >100 ms、持续约 60 s），不是逐 I/O 独立伯努利；i.i.d. mixture 会低估连续多个 I/O 被同一次 GC pass 命中的相关性。

## 5. Frontier 仿真与真实机制的对齐核查

已核查（代码 + 上轮输出）：

1. **命中省计算语义已对齐**：vLLM_v1 调度器对命中请求的 batch 使用 `num_new_tokens = num_prefill_tokens − cached_tokens`（`vllm_v1_engine_replica_scheduler.py` 中 `num_tokens_list.append(num_new_tokens)`）；实测 warm 128K h95 TTFT≈2.06 s（vs 冷 41.3 s）与"只算新 token"一致。`request_num_prefill_tokens` 列是全量用户视角字段，不反映执行量。
2. **加载路径**：layerwise 逐层加载 + 管道深度重叠（LMCache 同构）；RPS 级联/提升语义与 vLLM tiering（CPU 网关、staged promotion）一致。
3. **通信低估**：理论预测器只有 TP all-reduce + prefill DP all-reduce；co-location 路径的 EP all-to-all dispatch/combine 未建模（`expert_parallel_communication_time` 恒 0）；V4 的 SP 以 TP all-reduce 近似。量级：prefill 每层 +0.6%–3%，decode 每步 +0.5%–5%——绝对时长略低估，不改变掩蔽方向。
4. **带宽锚点（不可更改）**：SSD 理论峰值带宽固定为读 40 GB/s、写 20 GB/s（池读写 3840/1920 GB/s）——这是实验要验证的锚点，不做"降档到真实 NVMe 带宽"的敏感性。可做的敏感性是**峰值不变**下的 `bandwidth_efficiency`、争用/并发与 cache domain 划分参数。
5. **GC 模型**：mixture（逐 I/O 独立）低估真实 GC pass 的相关突发；`lognormal_ref`/pass 模式可作对照。
6. 遗留：K3 9 个死锁 cell（MoE decode AF 管线），覆盖率 97.7%。

## 6. 实验建议

### 6.1 主矩阵（agent 区间，缩减后的测试空间）

- 模型：V4（64 NPU）、K3（128 NPU），理论 roofline，RPS-only + layerwise + async。
- 输入长度：32K / 64K / 128K / 256K / 512K / 1M（六档；32K→128K 之间补 64K 覆盖 GC 暴露过渡区，128K→512K 之间补 256K 覆盖 100 ms stall 的掩蔽边界附近；TraceLab 中位 86–123K 落在 128K 档附近）。
- 命中率：**85% / 95%** 两档（84.4% 用户发起命中、95.7% token 加权全局命中），可加 70% 作下界。
- 输出长度：**256**（TraceLab 中位数 252）。
- QPS：Poisson；以"无 GC 基线利用率"标定 {50%, 75%, 90%}；另加一个突发到达（Gamma/工具间隙相位）敏感性 run。
- trace 冷热结构：每个 doc 组先冷后热，冷请求负责写缓存（占 ~15%），warm 请求占 ~85%，使每 run 的 warm 样本量 ≥500（1M 档可减到 50–100 并说明功效）。

### 6.2 GC 参数策略

- realistic 基准：`p=5e-4`、`M=100 ms`（mixture）+ `lognormal_ref`/pass 模式对照（相关突发）。
- 强度扫描找临界点：`p ∈ {5e-4, 1e-3, 1e-2, 1e-1}` × `M ∈ {100, 500, 1000} ms`；报告"从哪个 (p, M) 开始出现可观察劣化"。
- 频率：periodic {10, 30, 100} 解耦 + `write_volume` 阈值 {1, 5, 20, 100 GB} 显式呈现"命中率高 → store 少 → GC 频率低"的耦合。
- 多租户：RPS 服务器 1 台 vs 4 台（共享池尾延迟）。

### 6.3 指标（替代任意绝对 TTFT SLO）

- **相对退化**：`ΔTTFT = TTFT(GC) − TTFT(no-GC)`（同 trace/seed 配对），报告 p50/p90/p99 与条件于"实际遇到 stall"的增量。
- **暴露率**：遭遇 ≥1 次未掩蔽 stall 的 warm 请求占比；`exposed_load_ms`/bubble rate。
- **尾比率**：`p99(GC)/p99(no-GC)`，1.5×/2× 作为敏感性判定线而非绝对 SLO。
- **goodput**：在"相对阈值"内完成的请求占比（阈值取 no-GC 分布的分位，如 p99×1.5），对齐 DistServe 的 goodput 思路。
- **传播效应**：高利用率下 p50 是否开始劣化（车队效应）。

### 6.4 Phase 0 机制验证（推导先行）

1. 单请求确定性注入：验证 `exposed ≈ max(0, S − (α·C̄ − L_i))` 与 trace 一致。
2. 冷/热分层：warm TTFT ≈ `(1−h)·L` 计算 + `h·L` 加载；cold ≈ `L` 计算。
3. mixture 统计：实测极端事件数 ≈ `p × I/O 次数`。
4. pass 对照：同参数下 pass 模式（相关突发）应比 i.i.d. mixture 产生更强的连续 I/O 阻塞。
5. 带宽锚点数值验收（固定读 40/写 20 GB/s）：实测 load 时延应 ≈ `bytes / (40 GB/s × bandwidth_efficiency × 争用衰减)`，池级总量 = `num_servers × 96 × 40 GB/s`；在峰值不变的前提下扫描 `bandwidth_efficiency`（如 0.5/0.7/0.9）与并发争用档，验证存储带宽受限区间（区间 4）的出现条件。

## 7. 结论

GC 对 LLM 推理的影响不是"有/无"问题，而是**区间问题**：冷长上下文完全掩蔽，agent 高命中长输入进入尾延迟区间，高利用率/带宽受限时进入服务劣化区间。优化 GC（缓解尾部尖峰）的收益应限定在可观察区间内论证，并用"相对退化 + 暴露率 + goodput"替代任意绝对 SLO。Frontier 当前实现已具备论证所需的机制（命中省计算、layerwise 重叠、GC mixture/pass、RPS 共享池），主要局限是 I/O 带宽偏乐观与 i.i.d. GC 假设。
