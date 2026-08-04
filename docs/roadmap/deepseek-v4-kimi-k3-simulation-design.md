# DeepSeek-V4-Pro / Kimi-K3 昇腾 950PR 数值仿真设计

> 状态：**P8–P11 已实现并完成数值验收**（官方 `config.json` 已本地化于
> `data/models/` 与 `data/config/models/`；端到端结果见
> `docs/roadmap/deepseek-v4-kimi-k3-numerical-acceptance.md`）
> 范围：文本 backbone 数值仿真；不含多模态、不含 MTP/DSpark 推测解码。

## 1. 背景与目标

在 Frontier 现有 DeepSeek-V3 + 昇腾 950PR 数值仿真能力之上，新增两个模型：

- **DeepSeek-V4-Pro**：CSA/HCA 混合稀疏注意力 + Hyper-Connections + Mega-MoE + MXFP4 专家权重的 MoE 模型。
- **Kimi-K3**：69 层 KDA（gated delta-rule 线性注意力）+ 24 层 Gated MLA + Attention Residuals + Latent MoE 的 MoE 模型。

两个模型均采用**理论数值建模**（无真实昇腾集群），在 950PR 上仿真，
复用并扩展 Frontier 已有的 roofline 预测器、多级 KV cache（CPU/SSD）、
layerwise 异步 load、GDS 传输与 `astra_sim_analytical` 通信后端。

## 2. 已确认口径（决策记录）

| 项 | 决策 | 备注 |
| --- | --- | --- |
| FP4 算力 | 950PR FP4 = **2 PFLOPS** | 用户确认；FP8=1P、BF16/FP16=500T 沿用 |
| 计算效率 | 35%（既有口径） | 仅作用于算力侧 |
| 带宽效率 | 独立系数（默认 0.7，可标定） | 用户确认带宽侧需单独系数 |
| V4 KV 字节 | 按 vLLM `fp8_ds_mla` 实际布局 **584 B/token**（448 FP8 + 128 BF16 + 8 scale） | 用户确认 |
| V4 压缩写节奏 | 按 vLLM 语义建模（每 token 写 SWA；`(pos+1)%ratio==0` 时写压缩 entry） | 用户确认按实际节奏 |
| K3 KDA | **精确 recurrent state 数值模型** | 用户确认，不做线性近似 |
| K3 范围 | 仅文本 backbone（93 层语言模型） | 用户确认；vision tower 后续单独评估 |
| 目标集群 V4 | **64 卡（8 机 × 8 卡）**，单引擎跨机 | 用户确认 |
| 目标集群 K3 | **128 卡（16 机 × 8 卡）**，单引擎跨机 | 用户确认 |
| 端到端验证 | 8 机 8 卡（64 卡）数值仿真跑通；K3 按 128 卡配置跑通 | 承接既有验收要求 |
| KV 精度 | 默认 BF16；V4 压缩 KV 按 584B 混合布局 | 与既有 DSV3 口径一致 |
| 通信后端 | `astra_sim_analytical` | 沿用 |
| MTP / DSpark | 不做 | 沿用用户此前排除项 |

## 3. 目标集群与并行拓扑

### 3.1 设备 SKU：昇腾 950PR（扩展后）

| 指标 | 值 | 来源/说明 |
| --- | --- | --- |
| HBM 容量 | 128 GB/NPU | 用户确认公开口径 |
| HBM 带宽 | 1.6 TB/s/NPU | 用户确认公开口径 |
| 灵衢互联 | 2 TB/s | 用户确认（按方向/拓扑以 CC 后端参数为准） |
| BF16/FP16 算力 | 500 TFLOPS | 既有 |
| FP8 算力 | 1 PFLOPS | 既有 |
| **FP4 算力** | **2 PFLOPS** | **本次新增** |
| 计算效率 | 35% | 既有（作用于算力） |
| 带宽效率 | 0.7（默认，可标定） | 本次新增独立系数 |

`DeviceSkuConfig` 新增 `tflops_fp4=2000.0`（TFLOPS），
`PrecisionType.FP4` 已有 0.5 bytes/元素，继续复用；
MXFP4 的 UE8M0 scale 按“每 block 1 byte”额外计入权重与激活字节，
block 大小默认 32 元素（按量化配置可调）。

### 3.2 部署拓扑

两模型均采用**单引擎跨机**（一个 replica 横跨全部机器），PP=1。

| 模型 | 集群 | 基线并行 | 说明 |
| --- | --- | --- | --- |
| DeepSeek-V4-Pro | 8 机 × 8 卡 = 64 卡 | TP=8、EP=64、DP=8 | Frontier 共享域不变式 `attn_tp×attn_dp == moe_ep`（8×8=64）；每 rank 6 个路由专家（384/64）；注意力 16 个本地 head |
| Kimi-K3 | 16 机 × 8 卡 = 128 卡 | TP=8、EP=128、DP=16 | 同上不变式（8×16=128）；每 rank 7 个路由专家（896/128）；KDA 本地 12 head |

可配置替代方案（供敏感性分析）：

- V4：TP=8、EP=8（每 rank 48 专家，alltoall 载荷更小）、DP=8。
- K3：TP=16（2 机一组）、EP=64（每 rank 14 专家）、DP=1。

并行关系继续由既有并行配置模型校验（`TP × EP × DP = 总卡数`、`num_heads % TP == 0`、
`n_routed_experts % EP == 0` 等）。

## 4. DeepSeek-V4-Pro 建模

### 4.1 架构参数（依据本地 vLLM `vllm/models/deepseek_v4/` 与公开 config）

| 参数 | 值 | 备注 |
| --- | --- | --- |
| model_type | `deepseek_v4` | |
| 层数 | 61 | |
| hidden_size | 7168 | |
| attention heads | 128 | `num_key_value_heads=1`（MQA 风格） |
| head_dim | 512 | 统一 KV 维度（V3 为 kv_lora+nope+v 分离） |
| qk_rope_head_dim | 64 | 其余 448 为 NoPE |
| q_lora_rank | 1536 | |
| o_lora_rank | 1024、o_groups=16 | 分组输出投影 |
| sliding_window | 128 | |
| compress_ratios | 官方 62 项：前 61 项 `[128,128,4,128,4,...]`（31×C128 + 30×C4），第 62 项 0 为 MTP 尾项，vLLM 仅用前 61 项 | 已从官方 `config.json` 核对 |
| index_topk | 512 或 1024（官方两个 config 版本不一） | 待核对，按 config 驱动 |
| hc_mult | 4 | Hyper-Connections |
| 路由专家 | 384（top-6）+ 1 shared | `moe_intermediate_size=3072` |
| 量化 | 专家权重 MXFP4；其余 FP8；KV 用 `fp8_ds_mla` | |
| 上下文 | 1,048,576 | |
| 总参/激活 | 1.6T / 49B | 公开口径 |

### 4.2 算子清单与 roofline 公式

记 `T` 为 prefill token 数（decode 时 `T=1`、多请求时为 `B`），
`TP` 为张量并行度。公式为每层每 token 的 FLOPs/bytes 主项。

| 算子 | 适用层 | FLOPs / bytes 主项 | 精度 | 复用状态 |
| --- | --- | --- | --- | --- |
| mHC pre / post mix | 全部 | `2·T·(hc_mult·H)·(hc_mult²+2·hc_mult)` ≈ `192·T·H` | FP8 | 新增 |
| fused wqa/wkv | 全部 | `2·T·H·(q_lora_rank + head_dim)`（replicated） | FP8 | 新增（V3 无此融合） |
| q_norm / kv_norm | 全部 | `T·(q_lora_rank + head_dim)·2` bytes | BF16 | 新增 |
| wq_b | 全部 | `2·T·q_lora_rank·(heads·head_dim/TP)` | FP8 | 新增 |
| indexer weights_proj + topk | 仅 C4 | `2·T·H·index_width` + topk 选择（memory-bound） | FP4(QK) | 新增 |
| compressor fused_wkv_wgate | ratio>1 | `2·T·H·(2·coff·head_dim)`，`coff=1+(ratio==4)` | FP8 | 新增 |
| compress→norm→RoPE→FP8→store | ratio>1 | 每 `ratio` token 写 1 个 584B entry | 混合 | 新增 |
| SWA cache 写入 | 全部 | 每 token 584B（window 8/128/128） | 混合 | 新增 |
| 稀疏注意力 prefill | 全部 | `2·T·heads·head_dim·(window + topk)/TP` | BF16/FP8 | 新增（含 sink 合并） |
| 稀疏注意力 decode | 全部 | `2·B·heads·head_dim·(window + topk)/TP` | BF16/FP8 | 新增 |
| wo_a / wo_b | 全部 | `2·T·heads·head_dim·o_lora_rank/TP` + `2·T·(o_groups·o_lora_rank/TP)·H` | FP8 | 新增（分组） |
| router gate | MoE 层 | `2·T·H·n_routed_experts` | FP8 | 复用 |
| Mega-MoE 专家 GEMM | MoE 层 | `2·T·k·moe_intermediate_size·(H + H)` | **MXFP4** | 复用框架 + FP4 精度扩展 |
| shared expert | MoE 层 | `2·T·H·2·moe_intermediate_size` | FP8 | 复用 |
| expert alltoall | MoE 层 | 按 EP 组传输 `T·latent/token` 字节 | — | 复用 CC 后端 |
| Mega-MoE wave 重叠 | MoE 层 | 专家分 wave，wave 间计算/通信重叠系数 | — | 新增系数项 |

要点：

- `fused_wqa_wkv` 在 vLLM 中是 replicated（`disable_tp=True`），建模时按
  “每个 TP rank 重复计算”计入。
- C4 层才有 indexer；C128 层只有 compressor；SWA-only 层两者都没有。
- 注意力 kernel 读取范围 = SWA 窗口 + topk 个压缩 entry；
  `topk` 按层类型取 `index_topk`（C4）与 `c128_topk`（C128，待 config 核对）。

### 4.3 KV cache 布局与写入节奏（vLLM 实现结论）

这是第 4 个开放项的答案，vLLM 的做法如下（依据
`vllm/v1/attention/backends/mla/compressor_utils.py`、
`vllm/models/deepseek_v4/compressor.py`、
`vllm/v1/attention/backends/mla/sparse_swa.py`）：

1. **每 token 都写 SWA cache**：原始 KV（head_dim=512）经
   `fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert` 写入 SWA 页式缓存，
   每 token 584B（448B FP8 + 128B BF16 + 8B scale），页大小 64 token。
   SWA-only 层窗口 128；C4 层窗口 8；C128 层窗口 128。
2. **压缩 entry 只在分组末尾写**：compressor 先把每个 token 的
   `kv/score` 部分状态写入自己的 state cache（C4 页大小 4、C128 页大小 8），
   仅当 `(pos + 1) % compress_ratio == 0` 时才执行
   “compress → RMSNorm → RoPE → FP8 quant → 主 KV cache 写入”，
   每个压缩 entry 同样 584B。
3. **主 KV cache 页**：C4 层每个物理页存 64 个压缩 entry（覆盖 256 个原始 token），
   C128 层每个物理页存 2 个压缩 entry。decode 单 token 步骤中，
   C128 层非边界位置直接跳过压缩写（`c128_boundary` 早退）。

因此仿真模型中的写事件为：

- 每 token：SWA 写 584B（事件粒度 = token）；
- 每 `ratio` 个 token：压缩写 584B（事件粒度 = 分组末尾）；
- 落 CPU/SSD 时仍按 128-token 前缀块聚合。

#### 每层每 128-token 前缀块的持久化字节

| 层类型 | 层数（示例） | 每块字节 = SWA 原始 KV + 压缩 entry |
| --- | --- | --- |
| SWA-only（ratio=0/1） | 0（transformer 层） | `128×584 = 74,752 B`（保留公式） |
| C4（ratio=4） | 30 | `128×584 + 32×584 = 93,440 B` |
| C128（ratio=128） | 31 | `128×584 + 1×584 = 75,336 B` |

全模型每 128-token 块约 **5.14 MB/请求**（30×C4 + 31×C128）。
多级缓存只需把“单层单块字节”从均匀改为**按层类型返回字节权重**，
传输管线（SSD→CPU→GPU、GDS、layerwise 流水）原样复用。

> P9 实现口径：CPU/SSD 容量与块计数按精确分层字节（
> `get_kv_cache_bytes_per_block` 逐层求和）；layerwise 单层传输时延沿用
> `total/num_layers` 均匀近似（C4 与 C128 层字节差约 ±11%），精确逐层
> 传输时延留作后续细化。

### 4.4 复用 vs 新增小结

**复用**：模型解析框架、roofline 预测器骨架、EP alltoall、共享缓存域、
layerwise load、GDS 传输、示例与验收框架。

**新增**：

- `sparse_mla_v4` 注意力族（~10 个算子：indexer、compressor、SWA 读写、
  C4/C128 kernel、sink、分组 o_proj）；
- `mhc` 算子与逐层序列；
- `PrecisionType.FP4` 的算力映射与 MXFP4 scale 字节；
- 异构 per-layer KV 字节权重 + 压缩写事件；
- `deepseek_v4` 架构 profile、模型 JSON、示例与验收。

## 5. Kimi-K3 建模

### 5.1 架构参数（官方 README + 本地 vLLM `vllm/models/kimi_k3/`）

| 参数 | 值 | 备注 |
| --- | --- | --- |
| model_type | `kimi_k3` | 文本 backbone（`text_config`） |
| 层数 | 93 | 1 层 leading dense + 92 MoE 层 |
| 注意力组成 | **69 KDA + 24 Gated MLA** | `23×[KDA,KDA,KDA,MLA] + MLA`（1-indexed 层表） |
| hidden_size | 7168 | |
| 注意力头数 | 96 | 官方 README |
| KDA head_dim | 128、conv_width=4 | 本地 vLLM kernel 约束确认 |
| Gated MLA | NoPE；`kv_lora_rank=512`（待官方 config 核对）、v_head_dim=128 | `qk_rope_head_dim=0` |
| Latent MoE | latent=3584、专家隐藏=3072 | `routed_expert_hidden_size=3584` |
| 路由专家 | 896（top-16）+ 2 shared | |
| AttnRes | 8 blocks × 12 层 | `attn_res_block_size=12` |
| 量化 | 专家 MXFP4；激活 MXFP8 | |
| 上下文 | 1,048,576 | |
| 总参/激活 | 2.8T / 104B | 公开口径 |

### 5.2 KDA 精确 recurrent state 模型

本地 vLLM（`vllm/models/kimi_k3/nvidia/kda.py` +
`vllm/model_executor/layers/mamba/mamba_utils.py`）给出状态形状：

```
recurrent_state: (num_heads / TP, head_dim, head_dim)
conv_state:      (conv_dim / TP, conv_kernel - 1)
conv_dim = num_heads * head_dim + 2 * num_k_heads * head_k_dim
         = 3 * num_heads * head_dim            # K3: num_k_heads == num_heads
```

K3 单请求单层状态字节（BF16，未 TP）：

- recurrent：`96 × 128 × 128 × 2 = 3,145,728 B ≈ 3.0 MiB`
- conv：`36,864 × 3 × 2 = 221,184 B ≈ 0.21 MiB`
- 合计：`3,366,912 B ≈ 3.21 MiB`；×69 层 ≈ **222 MiB/请求**（全 replica，约 232 MB）。

TP=8 时每 rank：`(12×128×128 + 4608×3)×2 = 420,864 B ≈ 0.40 MiB/请求/层`，
×69 ≈ 27.7 MiB/请求/rank。

#### 计算模型（每层每 token）

记 `heads=96, hd=128, C=chunk_size`（默认 128）：

| 算子 | FLOPs 主项 | 说明 |
| --- | --- | --- |
| q/k/v proj | `2·T·H·(3·heads·hd/TP)` | TP 分片 |
| 短卷积 | `2·T·conv_width·(3·heads·hd/TP)` | 近似 |
| forget gate（f_a/f_b） | `2·T·(H·hd + hd·heads·hd/TP)` | 低秩 |
| beta（b_proj） | `2·T·H·heads` | |
| 输出 gate（g_a/g_b） | 同 forget gate | |
| KDA prefill（chunk 化） | `2·T·heads·hd·(C + hd)/TP` | chunk 内二次 + 跨 chunk 线性状态 |
| KDA decode（recurrent） | `2·B·heads·hd·hd/TP × 2` | 读状态出结果 + delta 更新 |
| o_norm / o_proj | `2·T·heads·hd·H/TP` + 激活 | |

“精确 recurrent state 模型”的落地方式：状态大小与序列长度无关，
decode 时延 = 固定状态读写 + delta 更新 FLOPs；
prefill 按 chunk 边界切分，chunk 间状态串行传递，chunk 内可并行。
这不需要模拟真正的数值矩阵，只需在 DES 时间线上把
“chunk 边界状态依赖”作为事件依赖建模。

### 5.3 Gated MLA（24 层）

直接复用 DSV3 latent MLA 链路，差异：

- NoPE：`qk_rope_head_dim=0`，KV 缓存每 token `kv_lora_rank × 2B`（默认 512×2=1024B）；
- 输出侧 gated（`mla_use_output_gate`）：新增 `o_gate` 投影 `2·T·H·(heads·v_head_dim/TP)`；
- 其余 q_lora/kv_a/kv_b/v_up/o_proj 公式沿用。

### 5.4 Latent MoE

| 算子 | FLOPs 主项 |
| --- | --- |
| router | `2·T·H·896` |
| latent down | `2·T·H·3584` |
| 16 专家 w1/w3 | `2·T·16·3072·3584`（MXFP4） |
| 16 专家 w2 | `2·T·16·3584·3072`（MXFP4） |
| latent up | `2·T·3584·H` |
| 2 shared experts | `2·T·2·3072·H` |
| alltoall | dispatch/combine 载荷 `T·3584·2B`，EP=128 |

`moe_latent_size / routed_expert_hidden_size` 需作为新模型字段加入
`MoEModelConfig`，专家 GEMM 的输入/输出维度从 `H` 改为 latent。

### 5.5 状态缓存与多级缓存布局

两类缓存并存：

| 缓存 | 归属层 | 粒度 | 单请求字节 |
| --- | --- | --- | --- |
| MLA block KV | 24 层 | 每 token 1024B（默认） | 1M token ≈ 24 GiB |
| KDA recurrent+conv state | 69 层 | **每请求每层一份**（与序列长度无关） | ≈ 222 MiB |
| KDA 前缀边界状态 | 69 层 | 每 128-token 前缀块一份 | 可选；用于跨请求 prefix 复用 |

多级缓存扩展：

- MLA 层沿用现有 block 字节 × 层模型；
- KDA 层新增 `state cache` 语义：整体状态按“请求”粒度读写 CPU/SSD，
  load/store 是一次性状态传输（可 GDS），不参与逐 token 分块；
- 前缀复用时按 128-token 边界缓存 KDA 状态，命中后从边界状态继续 forward，
  这部分先实现“边界状态字节 + 命中判定”，不展开内部数值。

### 5.6 复用 vs 新增小结

**复用**：Gated MLA 24 层、MoE/EP 框架、CC 后端、多级缓存传输管线、验收框架。

**新增**：

- `kda_attention` 算子族（q/k/v、conv、forget/beta/gate、chunk prefill、
  recurrent decode、o_norm/o_proj），约 8–10 个算子；
- `state_cache` 层与 DES 事件（状态 load/store、chunk 边界依赖）；
- `kimi_k3` 架构 profile（69/24 层表、AttnRes、Latent MoE 字段）；
- AttnRes 残差银行事件（每 12 层一次残差读写，仅字节记账）。

## 6. Frontier 改造点与实施阶段（P8–P11）

| 阶段 | 内容 | 关键交付 | 验证 | 状态 |
| --- | --- | --- | --- | --- |
| P8 | V4-Pro 数值模型：`sparse_mla_v4` 注意力族、mHC、FP4=2P、MXFP4 scale、模型 JSON | roofline 公式 + 单测 | 算子级 FLOPs/bytes 单测；公开 950 超节点 TPOT ~20ms / 单卡 decode ~4700 TPS 标定 | 已完成（`13b9fdf`） |
| P9 | V4-Pro 多级缓存：异构 per-layer 字节、压缩写事件、layerwise/GDS 复用 | 缓存扩展 + 示例 | CPU/SSD 命中、GDS fallback、trace check | 已完成（`4fe9176`） |
| P10 | K3 数值模型：KDA 算子族 + 精确状态模型、Gated MLA、Latent MoE、AttnRes | roofline + 状态缓存事件 + 单测 | 状态尺寸公式单测；chunk/decode 时延交叉验证 | 已完成（`4a4fe85`） |
| P11 | K3 状态缓存与多级缓存：state cache 分层、前缀边界状态 | 缓存扩展 + 示例 | 128 卡端到端数值验收；GDS/SSD 状态传输端到端 | 已完成（`0a31ee5`） |

每阶段都包含：

- 示例脚本（`examples/architecture/co-location/offline/` 下新增
  `deepseek_v4_pro_basic.sh`、`kimi_k3_basic.sh` 及 online 变体）；
- 模型 JSON（`data/` 或 `examples/fixtures/` 随示例携带）；
- 数值验收报告（`outputs/acceptance/`，格式沿用 DSV3 报告）；
- 单测（架构 profile、算子公式、层表、缓存字节、GDS fallback）。

## 7. 验证设计

### 7.1 单元/集成验证

- V4：`compress_ratios` 层表驱动校验（C4/C128/SWA-only 计数）；
  584B/token 布局；压缩写事件计数 = `T/ratio`；mHC/分组 o_proj FLOPs 对照手算。
- K3：69/24 层表分区校验；KDA 状态字节公式（TP=1/8/16）；
  chunk prefill 与 recurrent decode 时延随序列长度 O(1)（decode）与
  O(C+hd)（prefill）标度检查；Latent MoE 维度一致性。

### 7.2 数值验收

- **设备口径**：BF16 500T / FP8 1P / FP4 2P、HBM 1.6TB/s、灵衢 2TB/s、
  计算效率 35%、带宽效率 0.7。
- **V4**：与公开的 950 超节点部署数值（TPOT ~20ms、单卡 decode 4700 TPS）
  做效率系数标定；目标相对误差在已公开口径的 ±20% 内。
- **K3**：无公开 950PR 实测，采用双通道交叉验证：
  (a) 独立实现的参数审计（2.8T/104B、状态字节、每层 FLOPs）；
  (b) 与官方 Serving 指南（MXFP4 约 1.56TB 权重、16 卡低延迟部署）做
  单请求 TTFT/TPOT 量级对照。
- **端到端**：V4 在 8 机 8 卡（64 卡）配置、K3 在 128 卡配置跑通
  online 仿真；CSV/JSON 指标、trace `check` 全绿。
- **GDS/SSD**：两个模型各跑一次 GDS 可用与降级（`gds_fallback_count > 0`）
  端到端用例，确认 state/压缩 KV 的多级 load/store 时序正确。

## 8. 开放项与风险

1. **V4 `compress_ratios` 与 `index_topk`**：已从官方 `config.json` 核对
   （`index_topk=1024`；`compress_ratios` 共 62 项，vLLM 仅使用前 61 项，
   第 62 项 0 对应 MTP 层）。实现按数组驱动。
2. **K3 MLA 超参**：`kv_lora_rank`（默认 512）、`qk_nope_head_dim`（默认 128）、
   `v_head_dim`（默认 128）、`q_lora_rank`（默认 1536）需官方 config 最终确认；
   官方 README 的 96 heads 与 NeMo automodel 默认 56 heads 存在出入，
   以官方 `config.json` 为准（本地 vLLM kernel 要求 KDA head_dim=128）。
3. **带宽效率系数 0.7** 为默认假设，P8/P10 用公开数值反标定。
4. **MXFP4 scale 开销**：默认按 32 元素/scale，若官方量化配置不同需调整。
5. **KDA 前缀边界状态缓存粒度**（128 token vs 更大 chunk）：影响 CPU/SSD
   容量与命中率。P11 实现为“每个前缀块边界一份状态”（
   `MemoryPlanner` 按 KDA 层状态字节 + MLA block 字节求和），示例默认
   block=16 便于小 trace 验证；长上下文建议 128。
6. **Mega-MoE wave 重叠系数**：无公开公式，先用保守默认（0.8 重叠）并做敏感性。
7. **V4 注意力 kernel 是否 memory-bound**：长上下文下 C128 topk 较大，
   P8 需要同时给出 compute 与 bandwidth 两个时延并取 max（沿用 roofline 惯例）。

## 9. RPS 接入与验收（远端池化存储）

RPS 是跨域共享的最低层缓存（设计见 `rps-multi-level-cache-design.md`）。
两个目标场景均为 **TP8 机内、DP 跨机**（每 domain 8 rank），
`ranks_per_node = world_size // (num_replicas × cache_domains_per_replica)`
自动推导为 8。

### 9.1 推荐配置

| 场景 | 域 | RPS 配置要点 |
| --- | --- | --- |
| V4-Pro（64 NPU = 8 机 x 8 卡，TP8 x DP8，EP64） | 8（session_hash） | `rps_ssds_per_server=96`、`rps_io_mode=staged\|rdma`、`l1_switch_bandwidth_gbps=32768`、`l1_switch_efficiency=1.0`、`gpu_to_cpu_bandwidth_gbps=256`（staged）、layerwise |
| Kimi-K3（128 NPU = 16 机 x 8 卡，TP8 x DP16，EP128） | 16（session_hash） | `rps_ssds_per_server=192`、`rps_io_mode=staged\|rdma`、`l1_switch_bandwidth_gbps=65536`、`l1_switch_efficiency=1.0`、`gpu_to_cpu_bandwidth_gbps=256`（staged）；KDA/MLA 状态与块 KV 同池 |

默认单盘锚点（来源 `docs/deepseek-kimi建模信息.xlsx`）：读 40 GB/s、
写 20 GB/s、容量 64 TB（GiB 折算 65,536），`rps_pooling_efficiency=1.0`
（线性池化）；V4 池读 = 96 × 40 = 3840 GB/s，K3 = 192 × 40 = 7680 GB/s；
switch 有效带宽 = NPU 上行 × 0.7 = 2867.2 / 5734.4 GB/s（对应
`l1_switch_bandwidth_gbps = 32768 / 65536`、`l1_switch_efficiency=1.0`，
0.7 由全局 `bandwidth_efficiency` 施加）；staged 节点侧 DDR 每节点 32 GB/s
（`gpu_to_cpu_bandwidth_gbps=256`）。

### 9.2 验收

- V4：`deepseek_v4_pro_ascend_rps.sh`（`RPS_IO_MODE=staged` / `rdma` 各一组）：
  RPS-only（`cpu=0, ssd=0`）、layerwise 488 层（8 x 61）、store 16 块、
  trace check 全绿；
- K3：`kimi_k3_ascend_rps.sh`（`RPS_IO_MODE=staged` / `rdma` 各一组）：
  layerwise 744 层（8 x 93）、
  含 KDA/MLA 状态字节；
- 字节口径审计：共享账本 = `TP x per-rank x blocks`，节点链路 =
  `ranks_per_node x per-rank x blocks`；
- 配平带宽 A/B：rdma TTFT <= staged，差值落在「单段 vs 两段」解析界内；
- 与 P8–P11 基线同 fixture、同拓扑，仅低层替换，验收数字可比。

## 10. 参考来源

- 本地 vLLM：`E:\code\llm_simulator\vllm\vllm\models\deepseek_v4\`
  （attention/compressor/sparse_mla/cache_utils）与
  `E:\code\llm_simulator\vllm\vllm\models\kimi_k3\`（kda/mla/model）；
- 本地 vLLM：`vllm/model_executor/layers/mamba/mamba_utils.py`
  （KDA 状态形状）、`vllm/transformers_utils/configs/kimi_linear.py`；
- Moonshot AI Kimi-K3 官方 README（GitHub）；
- NVIDIA NeMo Megatron-Bridge Kimi-K3 架构说明；
- Hugging Face `deepseek-ai/DeepSeek-V4-Pro(-Base)` config 提交记录。
