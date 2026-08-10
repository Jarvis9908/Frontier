# 全面核查 Frontier 对 DeepSeek-V4-Pro / Kimi-K3 推理建模与 vLLM 的差异

你的任务：全面核查 Frontier 仿真器（仓库根：`E:\code\llm_simulator\Frontier`）对 DeepSeek-V4-Pro 和 Kimi-K3 推理建模（每个阶段的计算与通信）是否准确，与 vLLM 实际计算方式逐项对比，列出差异、量化影响，并评估对"SSD GC 长尾时延对在线推理服务影响"实验的影响。**只读审计**：不要修改任何代码/配置；唯一允许的写入是本任务要求你产出的报告文件。

## 仿真对象背景

- DeepSeek-V4-Pro：8 机×8 卡 = 64 Ascend 950PR（FP8 1P/卡、FP4 2P/卡、BF16 500T、HBM 1.6TB/s、128GB），TP8×DP8、MoE EP64、384 routed experts、top6、61 层、sparse-MLA（CSA/HCA/SWA）。
- Kimi-K3：16 机×8 卡 = 128 NPU，TP8×DP16、EP128、896 experts、top16、93 层（24 Gated-MLA + 69 KDA recurrent/conv 层）、Latent MoE。
- 两者均为 co-location monolithic、vllm_v1 调度器、theoretical roofline predictor、prefix caching、chunked prefill、layerwise KV load、RPS 远端存储。
- 实验设计见：`docs/experiments/ssd_gc_longtail_online.md`、`docs/roadmap/deepseek-v4-kimi-k3-simulation-design.md`、`scripts/experiment_ssd_gc_longtail.py`、`scripts/phase0_scale_smoke.py`。

## 关键文件

- 模型配置：`data/models/deepseek-v4-pro-config.json`、`data/models/kimi-k3-config.json`
- 预测器：`frontier/execution_time_predictor/theoretical_execution_time_predictor.py`（重点方法：`_predict_v4_attention_time`、`_predict_mla_attention_time`、`_predict_kda_attention_time`、`predict_moe_layer_time`、`predict_stage_execution_time`）
- 并行语义：`frontier/config/parallel_semantics.py`
- 调度/事件：`frontier/events/replica_stage_schedule_event.py`（prefill sync path）、`frontier/scheduler/cluster_scheduler/base_cluster_scheduler.py`（`on_prefill_sync` / `on_prefill_sync_collective` / EP alltoall）、`frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py`（layerwise load、wait-vs-recompute）
- 通信后端：`frontier/cc_backend/backends/astra_sim_analytical_cc_backend.py`（ring 模型）
- 实验产物：`outputs/experiments/ssd_gc_longtail/service_calibration.json`、`outputs/experiments/ssd_gc_longtail/moonshotai_kimi_k3/online_serving/calib_k3_32k/frontier_stage_batch_ledger.jsonl`、`outputs/experiments/ssd_gc_longtail/deepseek_ai_deepseek_v4_pro/online_serving/calib_v4_32k/frontier_stage_batch_ledger.jsonl`、`outputs/experiments/ssd_gc_longtail/moonshotai_kimi_k3/online_serving/calib_k3_32k/config.json`（运行配置）

## 已确认/已修复的问题（验证其影响即可，不要重新挖坑）

1. **MoE grouped GEMM 内存计费**：原先按"每个 token 重读完整专家权重"计费（prefill 被放大 1-2 个数量级），已在 `theoretical_execution_time_predictor.py::predict_moe_layer_time` 改为批内权重复用（权重读一次 + 每 token 激活流量；小 decode batch 用期望命中 `min(1, tokens_per_expert)`）。请验证新公式是否仍与 vLLM FusedMoE / grouped GEMM 语义一致，并核对 decode 路径 `predict_monolithic_decode_shared_domain_lane_moe_times_ms` 是否受此改动影响。
2. **monolithic prefill sync 链的 attention 重复 16×**：`PrefillSyncEvent` + `on_prefill_sync_collective` 用整个 chunk（事件日志显示 batch `num_tokens=16384`）作为每个 DP lane 的 batch 预测 attention（K3 32K 中 23 个 MLA 层每层 248.7ms、约 275GB HBM 读就是这么来的）；而指标/聚合路径用 per-lane token（1024）。请核查 vLLM 实际语义：attention DP 下每个 rank 处理 `chunk/DP` 个 token，MoE EP 下每个 rank 处理 `chunk*topk/EP` 个 routed token。判断哪条路径正确、影响多大。
3. **MLA/KDA attention 的序列长度口径**：公式用 `prefill_seq = 当前 chunk`（不是累积 prefix），与 vLLM chunked prefill 实际语义（query chunk 对全部已缓存 prefix 做 attention；KV 读取量 ≈ `chunk × prefix_len`，而非 `chunk × chunk`）不一致。评估长上下文（128K-1M）下是高估还是低估。

## 核查范围

每项给出：vLLM 实际做法 vs Frontier 公式；量化数值；差异严重度（高/中/低）；对实验影响。

### A. Attention
- V4 sparse MLA：q/k/v 投影（q_lora_rank=1536、kv_lora_rank、head_dim=512、qk_nope/rope）、压缩（compress_ratios 31×C128+30×C4）、indexer（index_topk 1024/512）、SWA sliding_window=128、mHC（hc_mult=4）、o_proj 分组（o_groups=16、o_lora_rank=1024）；与 vLLM DeepseekV3Attention / MLA 的 FLOPs / bytes / TP 分片对比。
- K3：`is_kda_layer` / `full_attn_layers` / `kda_layers` 的解析（1-based vs 0-based，是否把 24 个 MLA 层正确识别）；Gated MLA（`mla_use_output_gate`、`use_full_rank_gate`、kv_lora_rank=512、q_lora_rank=1536、96 heads、head_dim=128、qk_nope=128/rope=64）；KDA recurrent/conv state 大小与 vLLM `MambaStateShapeCalculator.kda_state_shape` 对比（设计文档第 218-224 行：TP8 时每 rank 420,864 B/请求/层）。
- KV cache 每 token / 每 block 字节（AGENTS.md 说 V4 584 B/token、K3 混合 MLA latent + KDA state）：与实际 config/公式核对。

### B. MoE
- gating（noaux_tc、topk、grouped topk、norm_topk_prob）、routed expert GEMM（moe_intermediate_size=3072、routed_expert_hidden_size=3584）、shared experts（`share_expert_dim` 推断：V4 `n_shared=1` × moe_intermediate？K3 `num_shared=2` × 3072 = 6144？）与 vLLM 对比。
- expert 精度：V4 config 有 `expert_dtype=fp4`；K3 quantization_config 是 mxfp4-pack，但 simulator 读取 `expert_dtype=None` → 用 FP8。核查 K3 是否应该用 FP4（影响计算/内存约 2×）。
- EP alltoall dispatch/combine 数据量（vLLM/DeepEP 实际是 latent 维度 3584 的 token 传输）与 Frontier 当前建模对比。

### C. 通信
- TP allreduce、DP input/output allreduce、EP alltoall 在 `astra_sim_analytical` ring 模型中的 data_size、参与设备、带宽/延迟假设（intra/inter 16000 Gbps、L1 switch 32768/65536 Gbps）；与 vLLM 实际 collective 模式（DeepSeek V3 生产：attention DP 组间不通信？每层 EP dispatch+combine 一次；TP 组内 allreduce）对比。
- 特别核查 prefill sync 链每层实际加了哪些通信时间，以及 **stage span（11.585s）与 component ledger model_time（4.224s）差 7.36s** 的机制（metrics 重建 vs DES 实际链，参考 `_create_prefill_corrected_execution_time_for_metrics`）。

### D. 并行/副本语义
- `parallel_semantics.py::resolve_frontier_parallelism_mapping` vs vLLM `data_parallel_deployment.md` / `expert_parallel_deployment.md`（ep = tp*dp；DP ranks 非独立、每层对齐同步）。

### E. 调度 / prefill chunk
- `prediction_max_prefill_chunk_size=4096` 与 vLLM chunked prefill（max_num_batched_tokens）语义；16K chunk 为何被拆 4 个子预测；chunk 间 pipeline/顺序是否与 vLLM 一致。

### F. Decode
- TPOT 公式（decode batch、CUDA graph none）、monolithic decode shared-domain sync 路径。

### G. 多级缓存 / layerwise load
- KV 块字节、RPS load 时间（rdma/staged）与 compute 时间量级对比。目前观察到 `ttft_kv_transfer=0`、`ttft_multi_level_load=0`（load 完全被 compute 掩盖），核查这是否因为 KV 字节/带宽设定导致，GC 长尾在什么参数下才能暴露。

## 输出

1. 写一份详细中文报告到 `.scratch/ssd-gc-longtail-online/audit/vllm_fidelity_audit.md`（目录已存在），包含：逐项对比表（vLLM 做法 / Frontier 公式 / 量化数值 / 差异 / 严重度 / 对实验影响）、TTFT/TPOT 分量层面的定量对比（用校准 ledger 数据）、差异汇总清单、修复优先级建议。
2. 最终回复给主代理一个结构化摘要：差异清单（按严重度排序）、每个差异对实验结论的影响（TTFT 高估/低估、I/O 掩盖、GC 效应、QPS 校准）、以及"下一步建议"（哪些该修、哪些可以接受）。
3. 可用网络（vLLM 官方 docs / GitHub raw）查证；引用链接。不要修改仓库代码。
