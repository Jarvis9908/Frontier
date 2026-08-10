# Frontier（DeepSeek-V4-Pro / Kimi-K3）推理建模 vs vLLM 保真度审计（复核版）

日期：2026-08-06（复核完成；替换此前未经复核的初版）
方法：逐行对照 Frontier 预测器/调度/事件代码与本地 vLLM 实现
（`E:\code\llm_simulator\vllm\vllm\models\deepseek_v4\`、`vllm\models\kimi_k3\`、
`docs\serving\data_parallel_deployment.md`、`expert_parallel_deployment.md`），
并用当前预测器（HBM 单位已修复：1600 GB/s × 0.7）直接量化；校准锚点取自
`outputs/experiments/ssd_gc_longtail/service_calibration.json` 与
`metrics_table.json`。

## 0. 结论摘要（按严重度）

| # | 差异 | 严重度 | 量化（16K chunk、Ascend 950PR roofline） | 对实验影响 |
|---|---|---|---|---|
| D1 | K3 Gated-MLA 24 层按 `chunk×chunk` 而非 vLLM 的 `chunk×累积 prefix` 建模 | **高** | 128K：MLA 注意力 47 s vs 真实约 238 s（低估 5×）；1M：377 s vs 约 13.8k s（低估约 36×）；32K 末 chunk 低估 2× | K3 长上下文 TTFT 严重低估，长度缩放完全错误 |
| D2 | V4 indexer（C4 层）只按一个 GEMM 建模；vLLM 实际对全部压缩条目做 MQA logits + topk（`fp8_fp4_mqa_logits`，logits fp32 `T×64×N`） | **高** | 128K 缺约 9 s；1M 缺约 500 s（与当前整模型 330 s 同量级） | V4 512K/1M TTFT 可能低估 1.5–2× 以上，方向待实测确认 |
| D3 | 共享专家 / gating / mHC 用整 chunk token（每 lane 16K）计算；vLLM 在 SP 分片（每 rank `T/(DP×TP)`=128/2K token）上计算 | **高** | V4 每 chunk 高估约 12.4 ms/层（共享 754 ms/chunk 中 7/8 是多余）；K3 约 2.0 s/chunk；单请求时因子 = TP=8，多请求均衡时 = DP×TP | TTFT 系统性高估（V4 尤其），QPS 校准失真 |
| D4 | 每层虚构 DP input/output allreduce（vLLM DP+EP 无此通信） | 中高 | V4 118 ms/chunk、K3 367 ms/chunk（K3 128K 合计约 2.9 s） | 纯虚构时间，计入 TTFT 与逐层门控 |
| D5 | K3 expert 精度按 FP8；官方 config 为 MXFP4（vLLM `fp8_fp4_mega_moe`） | 中 | K3 grouped GEMM 时间/权重字节约 2× 高估（chunk 层面约 0.2 s/chunk，占比小） | 中等 |
| D6 | K3 latent down/up 投影在 `predict_moe_layer_time` 中被双重计费（FLOPs 并入 grouped 又单独加时延） | 中 | K3 每 chunk 多算约 0.44 s（92 层 × 4.81 ms） | 中等；属于明确 bug |
| D7 | EP alltoall 在 DES 链中为 0（theoretical 预测器从不填充 `expert_parallel_communication_time`） | 中低 | vLLM 每层约 0.05–0.1 ms（2048×3584×2B）；相对 MoE 计算可忽略 | 低；但"通信=0"在报告里失真 |
| D8 | K3 MLA KV 按 512 latent × 2B=1024 B/token；vLLM 实际缓存 576 元素（512+64 NoPE 槽）×2B=1152 B/token | 低中 | 容量/传输/注意力读取低估 12.5% | 低 |
| D9 | V4 C128 层 topk 固定 1024+128；vLLM 为 `min(prefix/128, max_model_len/128)`+128（长上下文可达 8192+128） | 中 | 32K 高估 3×；128K 基本相等；1M 低估 7.2×（仅 31 个 C128 层） | 与 D1 叠加影响长上下文 |
| D10 | V4 C4 层 SWA 窗口用 8；vLLM 全层 `sliding_window=128` | 低 | C4 注意力读取低估约 10%（1032 vs 1152 keys） | 低 |
| D11 | K3 decode 步长观测 ≈1.0 s（`tpot_sys_p50=1010 ms`），而单步 roofline 仅 0.71 ms | 高（待查） | K3 128K 请求 128 个 decode token 若按 1 s/步则贡献约 128 s | K3 TTFT/TPOT 被 decode 链异常放大，机制未定位（疑似 decode sync 链/lane 批次口径） |
| D12 | 指标层与 DES 层时间不一致（ledger `model_time` 用整段预测，stage span 用逐层链） | 中 | 早期 stage span 11.6 s vs ledger 4.2 s 的差即来自此 | 分析脚本归因失真 |

**结论**：两个模型的"计算主项"（V4 sparse-MLA 的投影/压缩/KV 584B、K3 KDA 状态形状与 chunk 核、MoE grouped GEMM 的 per-rank 路由量）方向正确，但**并行/批次语义、长上下文 attention 读取集、K3 精度与 latent 计费**存在系统性偏差，且偏差随长度/并发变化，不能当作常数标定吸收。

## 1. 并行与批次语义（最重要的根因，D3/D4/D7）

### vLLM 实际做法
`data_parallel_deployment.md`：DP rank 处理**独立请求批次**（单条长请求只落在 1 个 DP rank 上，其余 rank 跑 dummy forward 只为 MoE 对齐）；EP 组 = DP×TP，每层前向对齐同步。`_use_sequence_parallel`（DeepSeek-V4/K3 在 EP+TP+DP 下均为 True）：隐藏状态在 TP 组内按 token 分片，attention 前 all-gather、attention 后 reduce-scatter，MoE/共享专家/router 都在 SP 分片上计算。

### Frontier 实际做法
每个 DP lane 的 batch 携带**完整全局 chunk**（事件日志与校准一致：32K 请求、DP16、每 lane `num_tokens=16384`），所有 lane 逐层同步；attention/MoE 用 lane 内整 chunk 计算，再额外加"DP 汇聚 allreduce"。

### 逐分量修正因子（lane=DP rank=EP rank，SP 分片 = chunk/(DP×TP)）
| 分量 | Frontier | vLLM 单请求（1 个 active lane） | 偏差 |
|---|---|---|---|
| attention 计算 | lane 整 chunk × local heads | active lane 整 chunk × local heads（SP all-gather 后） | 单请求一致；多请求均衡时 Frontier 高估 DP× |
| MoE grouped GEMM | lane token×topk/EP | 全局 token×topk/EP | 一致（公式恰好正确） |
| 共享专家/gating/mHC | lane 整 chunk | SP 分片 chunk/(DP×TP) | 高估 TP=8（单请求）；DP×TP=128（多请求） |
| DP allreduce | 每层 2 次（虚构） | 无 | 纯虚构 |
| EP alltoall | DES 链为 0 | 每层 dispatch+combine | 缺失（量级小） |
| SP allgather/RS | 用 allreduce 近似，数据量按整 chunk | 按 lane token | 数值小（0.01–0.06 ms/层） |

## 2. V4 注意力（sparse MLA）

### 已确认正确
- `fused_wqa_wkv`（H→q_lora+head_dim，replicated）✓；`wq_b`（TP 分片）✓；`wo_a/wo_b` 分组输出（o_groups=16、o_lora=1024）✓；
- KV 布局 584 B/token（448 FP8 + 128 BF16 + 8 scale；vLLM fp8_ds_mla 页 576B 对齐 + 8B scale）✓；压缩写节奏 `(pos+1)%ratio==0` ✓；C4 页 64 entry / C128 页 2 entry ✓；
- 61 层 = 30×C4 + 31×C128（第 62 项 0 为 MTP）✓；`index_topk=1024` ✓；
- 注意力 kernel 读取 = SWA + topk 压缩 entry，线性于 T（O(n²) bug 已修复）✓。

### 差异
1. **C128 topk（D9）**：vLLM `c128a` 元数据把"全部压缩条目"（`prefix/128`，上限 `ceil(max_model_len/128)` 对齐 128）作为 topk；Frontier 固定用 `index_topk=1024`。量化：32K 时 vLLM 读 384 keys/query，Frontier 1152（高估 3×）；128K 相等；1M 时 vLLM 8320，Frontier 1152（低估 7.2×）。
2. **C4 窗口（D10）**：vLLM 所有层 `window_size=128`；Frontier C4 用 8。C4 实际 1152 keys vs Frontier 1032（低估 10%）。
3. **indexer（D2）**：vLLM = `wq_b(1536→64×128 replicated)` + `weights_proj(H→64)` + 对全部压缩条目做 `fp8_fp4_mqa_logits`（fp32 logits `T×64×(prefix/4)`）再 top-1024。Frontier 只建模 `2·T·H·(64·128)`（用 H 而非 q_lora，GEMM 高估 4.7×），完全未建模 logits 扫描。roofline 下界：logits 读写 ≈ `T×64×(prefix/4)×4B`。量化：128K ≈ +9 s；1M ≈ +500 s（与整模型 330 s 同量级）——**V4 长上下文最需要实测确认的点**。
4. mHC：代码 `2·T·H·(hc_mult²+2·hc_mult)`（= 24·2·T·H）与设计文档 `2·T·hc_mult·H·(hc_mult²+2·hc_mult)`（8× 大）不一致；vLLM kernel 为 stream 间 softmax-mix，量级接近代码口径，设计文档偏大。低。

## 3. K3 注意力

### KDA（69 层）——基本正确
- 状态形状与 `MambaStateShapeCalculator.kda_state_shape` 一致（recurrent `(heads/TP, hd, hd)` + conv `(3·heads·hd/TP, kernel-1)`）；MemoryPlanner 用 per-rank 字节（420,864 B/层/rank）✓；
- chunked prefill `2·T·heads·hd·(C+hd)/TP`（C=128）与 vLLM chunk 核同量级 ✓；
- 小差异：in-proj 少算了 g2（H→proj 的第四路，约 21% of in-proj）、`_predict_kda_attention_time` 的 `state_save` 用全 replica 头数（96 而非 12，8×，但绝对值 0.003 ms/层可忽略）、状态保存按 chunk 重复计费（每请求只应一次）。

### Gated MLA（24 层）——D1，长上下文最严重错误
- vLLM：query chunk 对**全部已缓存 prefix** 做 attention（KV 读取 ≈ chunk×prefix×576×2B），chunked prefill 下总读取 ≈ `L²/2×1152B/层`；
- Frontier：`attn_prefill` 用 `prefill_seq=prefill`（当前 chunk），总读取 ≈ `Σchunk²×1024B` = 线性于 L；
- 量化（16K chunk、active-lane 口径、1.12 TB/s）：

| 长度 | Frontier MLA | vLLM MLA（KV 读） | 偏差 |
|---|---:|---:|---:|
| 32K | 11.8 s | 14.9 s | −21% |
| 128K | 47.1 s | 238 s | −80% |
| 1M | 377 s | 13,786 s | −97%（36×） |

（上表为纯 MLA 24 层 KV 读取；K3 总体 TTFT 见表 6。）
- NoPE 处理：vLLM 保留 64 维 `k_pe` 槽（head_size=576）即使无 RoPE；Frontier 设 rope=0（512）。D8。
- decode 注意力：Frontier `B×B×latent`；vLLM `B×prefix×576×2B`。K3 1M 单 decode 步真实约 1.2 s/层（MLA）≈ 29 s/步，Frontier 0.0002 ms——TPOT 严重低估（当前观测 1.01 s 是另一方向的反常，见 D11）。

## 4. MoE

### grouped GEMM（权重复用修复后）——一致
per-rank 路由量 = 全局 token×topk/EP；`local_experts×(tokens×topk/num_experts)×3×2×inter×input_dim` 在数值上等于 per-rank 路由量。vLLM MegaMoE w13/w2 三 GEMM 同型。✓

### 差异
1. **K3 精度（D5）**：config `quantization_config.format=mxfp4-pack-quantized`，vLLM `fp8_fp4_mega_moe`；Frontier `expert_dtype=None → FP8`（1 B/元素、1P）。应 MXFP4（0.53125 B/元素、2P）。影响约 2×（grouped GEMM 时间 + 权重内存）。
2. **latent down/up 双重计费（D6）**：`predict_moe_layer_time` 把 `2·T·H·latent + 2·T·latent·H` 的 FLOPs/bytes 并入 grouped 后，又把 `latent_down + latent_up` 作为独立时间再加一次。K3 每层多算 4.81 ms（16K chunk）→ 每 chunk 0.44 s。
3. 共享专家（D3）：见 §1；另外 Frontier 用 FP16 全复制（vLLM SP 下也是复制权重、SP 分片输入，但 token 量差 TP/DP×TP 倍）。
4. gating：router FLOPs 同型，但 token 口径同上（SP 分片）。
5. V4 EPLB：vLLM MegaMoE 默认 `num_redundant_experts=0` 时与 Frontier 384/64=6 一致；启用 EPLB 冗余后 per-rank 专家数会变，Frontier 未建模。

## 5. 通信

| 通信 | Frontier | vLLM | 量化 |
|---|---|---|---|
| attn TP allreduce | 每层 `T×H×2B` allreduce（8 devices） | SP all-gather/reduce-scatter（lane token 量） | 0.06 ms/层（量级可接受，payload 口径偏大但绝对值小） |
| DP input/output allreduce | 每层 2 次，`T·DP×(H+E)×2B`、`T·DP×H×2B` | **无** | V4 118 ms/chunk；K3 367 ms/chunk（虚构） |
| EP alltoall | DES 链 0（理论预测器从不填充） | 每层 dispatch+combine（K3 载荷 latent 3584×2B；V4 hidden 7168×2B） | 缺失约 0.05–0.1 ms/层（小） |
| DECODE_FFN alltoall | 用 `T×H×2B`（K3 应为 `T×3584×2B`） | latent 维度 | 高估 2×（仅 DECODE_FFN 路径，本实验不触发） |

## 6. 量化汇总（当前代码 vs 修正后 roofline，16K chunk、单请求 regime）

当前预测器锚点：V4 16K chunk 整模型 2.16 s（attention 1.18 s、共享 0.75 s、DP 0.12 s）；K3 16K chunk 11.25 s（MLA 5.89 s、KDA 0.79 s、MoE 3.24 s、DP 0.37 s）。校准观测（service_calibration.json）与长度线性关系一致。

| 场景 | 当前校准（DES 观测） | 修正后量级（roofline） | 方向 |
|---|---:|---:|---|
| V4 32K | 9.66 s | 3–5 s（共享/gating/DP 高估被 C128 read_keys 高估部分抵消） | 高估 2–3× |
| V4 128K | 40.7 s | 20–30 s（含 indexer 扫描约 +9 s） | 高估 1.3–2× |
| V4 1M | 330 s | 400–700 s（indexer 约 +500 s、C128 topk +，共享/gating 修正 −） | 低估（若 indexer 全扫描成立） |
| K3 32K | 30.6 s | 20–25 s（MLA 末 chunk +，共享/gating/DP −，decode 异常另计） | 高估 |
| K3 128K | 130.8 s | 240–280 s（MLA prefix 主导） | 低估约 2× |
| K3 1M | 1,066 s | 13–14k s（MLA 主导） | 低估约 13× |

修正值含 35%/70% 效率系数与 DES 链约 2× 开销，不含 indexer/解码链未定位项；K3 1M 的 3.9 小时量级说明 vLLM 实际 1M 全注意力 MLA 本身就是极重负载（这正是 KDA 稀疏化的动机）。

## 7. 对 SSD GC 长尾实验的影响

### 7.1 不会改变的方向（机制级结论仍然成立）
- **compute 掩盖 load**：RPS 池有效带宽 2.9–5.7 TB/s，V4 1M KV≈40 GB、K3 1M 含 KDA 边界状态≈250 GB，rdma load 全程毫秒–百毫秒级；无论模型保真度如何修正，compute（秒–千秒级）仍远大于 load。GC 100 ms 级 stall 在 32K/128K 被掩盖、1M 更被掩盖的结论**方向不变**。
- 四档优化（10/100 ms × 1e-4/5e-4）在 128K/1M 无可观测差异、重算策略从不触发——这些结论在修正后依旧成立（load 仍 ≪ compute）。

### 7.2 会改变的部分
1. **QPS 校准**：当前 V4 32K 服务时间 9.66 s、K3 128K 130.8 s 均与 vLLM 语义不符（V4 偏高、K3 偏低且随长度非线性）。修正后到达间隔、队列深度、利用率标定全部重算。
2. **相对 SLO 基线**：判据是"同配置无 GC p99 的 2×"。模型误差不是常数倍（V4 随长度从高估转低估、K3 单调低估加深），各长度格的相对违规率不可跨格比较；K3 32K 唯一出现 11% 违规的格子（样本 20 中 2 个请求）在修正后 TTFT 构成变化（MLA 末 chunk +、共享/gating/DP −），结论不可信。
3. **暴露边界（32K 敏感区）**：V4 32K 修正后 compute 更小（约 3–5 s），但 load 仍为毫秒级，`max(load, compute)` 掩盖模型下 GC 暴露仍要求 load 接近 compute 量级——当前参数（pool 带宽/每 token KV 字节）下不会发生；**"研究前提"结论（G）不因模型修正而改变，只随存储参数改变**。
4. **K3 decode 异常（D11）**：观测 `tpot_sys_p50≈1.0 s` 而 roofline 0.71 ms，说明 K3 decode DES 链存在未定位放大（约 1400×）。若该放大进入 TTFT（128 decode token），K3 全部 TTFT/TPOT 结果（含 GC 归因）都受污染；这是 K3 结论**最优先**要排查的项。
5. **store/GC 频率**：write_volume 触发的 GC 次数由 SSD/RPS store 字节决定；V4 584 B/token 布局正确，K3 MLA 每 token 应为 1152 B（当前 1024 B），KDA 边界状态按 per-rank 正确——GC 频率本身受影响很小（≤12.5%），但 K3 层粒度（MLA/KDA 状态字节差异大而 layerwise 用均匀 `total/layers` 近似）导致逐层 load 时延与 GC 暴露逐层分布不准确。

## 8. 修复优先级

1. **P0（K3 正确性）**：MLA attention 改 `chunk×prefix`（`_predict_mla_attention_time` 增加累积 prefix 参数）；K3 KV 改 1152 B/token；定位 decode 链 1 s/步放大（D11）。
2. **P0（V4 正确性）**：indexer 全扫描成本建模（先确认 vLLM 核在 Ascend 类实现中是否同样全扫描）；C128 topk 改 `prefix/128`；C4 窗口改 128。
3. **P1（并行语义）**：per-lane 批次与 SP 分片口径——attention 用 lane 实际 token、共享专家/gating/mHC 用 `chunk/(DP×TP)`；删除逐层 DP allreduce；在 DES 链补 EP alltoall。
4. **P1**：K3 expert FP4；修复 latent down/up 双重计费；修复指标层 ledger 与 DES span 一致性。
5. **P2**：V4 mHC 公式与设计文档对齐；decode attention 读 prefix（TPOT 指标）；KDA in-proj 补 g2；KDA state_save 改 per-request 且 per-rank。

## 9. 待确认项
- V4 indexer 在非 NVIDIA 实现中的扫描范围（决定 V4 512K/1M 是否低估 2×）；
- K3 decode 链 1 s/步的根因（decode sync lane 批次或等待室逻辑）；
- K3 MLA KV 是否可配置 fp8（当前 BF16 1152 B/token）；
- Ascend 950PR 互联带宽 16 Tbps/节点是否偏乐观（当前 2 TB/s 假设）。

## 10. 主代理复核修正（2026-08-06）

以下修正由主代理对本地源码逐行复核后追加，修正项以本节约定为准：

1. **D7 修正：EP alltoall 并非恒为 0。** Frontier 的 DES 在 MoE 层 `moe_ep_size > 1` 时确实调度一次 EP combine alltoall（`frontier/events/replica_stage_schedule_event.py:443-452` 创建 `EPAllToAllCombineReadyEvent`；`frontier/scheduler/cluster_scheduler/base_cluster_scheduler.py:1277-1288` 以 `routed_tokens × hidden × 2B` 调用 `predict_alltoall_time`）。准确差异是：**dispatch alltoall 没有网络建模**（`moe_shuffling_time` 只是内存搬运），combine 只有一次且 K3 应按 latent(3584) 而非 hidden(7168) 计费。V4 少计一次 dispatch 网络量；K3 总字节相近（2×latent = hidden）但延迟/结构不同。
2. **D3 补充：vLLM 的 DP 是请求级独立引擎**（`vllm/docs/serving/data_parallel_deployment.md`：每个 DP rank 是独立 core engine，同一请求只落在 1 个 DP rank），SP 分片因子是 TP=8，不是 DP×TP。只有在 Frontier“每个 lane 携带完整全局 chunk”的 DES 语义下，多请求均衡时共享专家/gating/mHC 的累计偏差才达到 DP×TP（V4≈64 或 128，K3≈128）；单请求场景偏差为 TP=8。
3. **D8 数值**：K3 MLA KV 1152 vs 1024 B/token 偏差为 −12.5%；`write_volume` 触发模式下 K3 GC 频率约低 12.5%，主矩阵用 `periodic` 模式则基本不受影响。
4. **D9 提示**：vLLM C128 层读取集随上下文变化（32K≈384、64K≈640、128K≈1152、256K≈2176、512K≈4224、1M≈8320 keys），Frontier 固定 1152。因此“32K 是暴露边界”的结论对 V4 C128 计算误差敏感（32K 被高估约 3×，真实 32K 暴露可能更强、边界可能上移）；而“128K+ 被 compute 掩盖”的方向稳健。
5. **D1 对 GC 实验的补充**：K3 MLA 若按 vLLM 的 `chunk × prefix` 语义，128K/1M TTFT 将远大于当前观测（约 2×/13×），因此长上下文被 compute 完全掩盖的结论只会更强；但 K3 32K 唯一出现违规格的格子和全部 K3 绝对 TTFT/TPOT/QPS 标定不可信，须先修 MLA 语义与 K3 decode 放大（D11）。
6. **总体影响**：机制方向（compute 掩盖 load、四档优化无差异、重算策略不触发）不随模型修正改变；定量标定（QPS、相对 SLO 基线、32K 边界、K3 全部结果）不可靠，需按 P0/P1 修复后重跑关键格子。
