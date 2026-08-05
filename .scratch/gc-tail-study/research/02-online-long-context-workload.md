# 在线长上下文工作负载调研（票 02）

> 状态：resolved（2026-08-05，由主代理直接调研；子代理槽位被票 01 占用）
> 目的：为 32K–1M prompt 的在线推理 GC 长尾实验提供可复现、有公开资料支撑的负载规格。
> 结论边界：凡标 `[ASSUMPTION]` 的数值均为合理假设（theory-only），标 `[SRC]` 的来自下列公开来源。

## 1. 输入长度分布（六档）

### 1.1 公开资料要点

- ShareGPT 等通用对话负载以短输入为主（tokenize 后中位数约 154 token，范围 88–2,265），
  与长上下文负载形态不同 `[SRC: CASTILLO, arXiv 2505.16881]`；
- 生产长上下文系统（Mooncake FAST'25 conversation trace：12,031 请求 / 约 59 分钟）的
  输入明显偏长，prefill GPU 时间主导 `[SRC: NVIDIA Dynamo docs / Mooncake FAST25]`；
- LMSYS-Chat-1M 包含真实世界超长对话（上限 1M context）`[SRC: arXiv 2411.17651]`；
- TTFT 随 context 长度**超线性**增长，长上下文下 TTFT SLO 最难满足 `[SRC: LayerKV, arXiv 2410.00428]`。

### 1.2 建议长度分布（六档，重尾）

| 档位 | prompt tokens | 占比 `[ASSUMPTION]` | 说明 |
| --- | --- | ---: | --- |
| L1 | 32K | 30% | 系统提示 + 中型文档 |
| L2 | 64K | 25% | 常规长文档 |
| L3 | 128K | 20% | 长文档 + 多轮 |
| L4 | 256K | 12% | 长会话/代码库 |
| L5 | 512K | 8% | 超大文档/审计 |
| L6 | 1M | 5% | 上限档（压力/验证用） |

每档内抖动：`len = bucket × lognormal(0, 0.15)`，四舍五入到 block_size 整数倍；
跨档混合后 p50≈64K、p90≈256K、p99≈512K–1M（重尾形态，供报告描述）。

## 2. 到达过程与负载档

- 到达模型：**Poisson**（`arrived_at` 间隔 i.i.d. Exp(λ)）为主；过载档可选 **bursty
  gamma(shape=2, scale=1/(2λ))** 作敏感性 `[SRC: 通用排队/负载建模惯例]`。
- 负载档按 **GC-off 基线利用率**标定（不是直接给 QPS）：低 40%、中 70%、高 90%、
  过载 110% 名义利用率 `[ASSUMPTION]`。具体 λ 由 P1 标定跑确定（V4/K3 计算量大，
  32K–1M 长提示下每引擎 QPS 通常为亚 1–几十 req/s 量级，按长度混合折算）。
- 解码长度：`num_decode_tokens ~ lognormal(median=128, sigma=0.5)`，截断 [16, 2048]。

## 3. Prefix locality 与分层命中率

### 3.1 公开参考

- 固定系统提示 + 多轮对话下 vLLM prefix cache 命中率约 60–80%；FAQ 型 40–60%；
  通用 chatbot 20–30% `[SRC: gigagpu vLLM prefix caching posts]`；
- LMCache 多轮 agent 负载实测复用 token：1024/1792/3840（逐轮增长）`[SRC: LMCache blog 2026-05]`；
- Mooncake vLLM-v1 + distributed pool 命中率可 >95% `[SRC: Mooncake docs]`；
- CacheBlend（EuroSys'25）表明 RAG 下非前缀复用可逼近 100% `[SRC: LMCache blog 2025-03]`。

### 3.2 三档 locality 场景（trace 构造）

| 场景 | 构成 | 命中率目标 `[ASSUMPTION]` |
| --- | --- | --- |
| SHARED | 50% 请求共享 8K–16K 系统提示（稳定 block ID），其余为私有文档前缀 | RPS 命中 0.6–0.9 |
| SESSION | 同一 session 多轮复用（前轮输出作为下轮输入前缀） | RPS 命中 0.4–0.7 |
| INDEP | 请求间无共享前缀（冷启动/独立前缀） | 命中≈0（对照） |

分层命中（GPU/CPU/RPS）由容量与驱逐自然涌现；为“固定分层命中率”的单因素实验，
用容量/逐出参数 + 确定性 block ID 模板锁定目标命中率档（0.4 / 0.7 / 0.9）。

## 4. SLO 参考

- DistServe（OSDI'24）：OPT-13B 交互 TTFT SLO = 0.25s、TPOT = 0.1s `[SRC: USENIX OSDI'24]`；
- 业界实践：交互 TTFT p95 < 2s `[SRC: ofox 2026 可观测性文章，权威性中]`。
- 本研究建议（按 prompt 长度缩放，`[ASSUMPTION]`）：

| 长度档 | TTFT p95 SLO | 长度档 | TTFT p95 SLO |
| --- | --- | --- | --- |
| 32K | 2.0s | 256K | 8.0s |
| 64K | 3.0s | 512K | 15.0s |
| 128K | 5.0s | 1M | 30.0s |

TPOT 目标：p95 < 150ms（V4/K3 decode 步长在 roofline 下约为几十 ms，`[ASSUMPTION]`）。

## 5. Frontier trace 生成配方

CSV 列（与现有 fixture 一致）：

```text
arrived_at,num_prefill_tokens,num_decode_tokens,session_id,block_hash_ids
```

- `block_size` 建议 **128**（V4/K3 长上下文；1M token → 7,812 块，trace 与 GPU block pool
  量级可控；KDA 边界状态容量随粒度线性下降，数值验收文档已建议长上下文用 128）；
- `block_hash_ids` 构造：
  - 共享系统提示：固定 ID 段（如 `100000|100001|...`），所有 SHARED 请求前 k 块相同；
  - 私有文档：每个 (session, 轮次) 唯一 ID 段，但跨轮保留已出现过的前缀 ID 以模拟 SESSION 复用；
  - 冷启动 INDEP：全部唯一；
  - 每个请求块数 = ceil(prefill/block_size)，ID 总数 = 块数（保持严格前缀语义）；
- 到达时间：按 λ 生成指数间隔（`arrived_at` 累加）；
- 预热：正式测量前插入若干 SHARED/SESSION 请求填满低层缓存（或直接从命中场景开始）；
- 每 trace 固定 seed，写生成脚本 `scripts/gen_gc_tail_trace.py`（票 07 交付）。

## 6. 来源清单

| # | 来源 | URL | 用途 | 置信度 |
| --- | --- | --- | --- | --- |
| S1 | Mooncake (FAST'25) + NVIDIA Dynamo 复现说明 | https://www.usenix.org/system/files/fast25-qin.pdf ; https://docs.nvidia.com/dynamo/dev/benchmarks/deepseek-v3-2-wideep-routing.md | conversation trace、长输入、prefix 复用 | high |
| S2 | vLLM prefix caching 命中率实践 | https://gigagpu.com/vllm-prefix-caching-performance-gains/ | 命中率 60–80% | medium |
| S3 | LMCache blog（CacheBlend / 多轮 agent） | https://blog.lmcache.ai/en/2025/03/31/cacheblend-best-paper-acm-eurosys25-enabling-100-kv-cache-hit-rate-in-rag/ ; https://blog.lmcache.ai/en/2026/05/12/benchmarking-lmcache-for-multi-turn-agentic-workloads-on-amd-mi300x/ | RAG/多轮复用 | medium |
| S4 | DistServe (OSDI'24) | https://www.usenix.org/conference/osdi24/presentation/zhong | TTFT/TPOT SLO 量级 | high |
| S5 | LayerKV (arXiv 2410.00428) | https://arxiv.org/abs/2410.00428 | TTFT 超线性、长上下文 SLO 压力 | high |
| S6 | CASTILLO (arXiv 2505.16881) / ShareGPT 统计 | https://arxiv.org/abs/2505.16881 | 短负载分布对照 | medium |
| S7 | LMSYS-Chat-1M | https://arxiv.org/abs/2411.17651 | 真实超长会话存在性 | medium |

## 7. 交付说明

- 本文件即票 02 Deliverable；票内已追加 `## Answer`；
- 数值档位（长度占比、λ 标定、SLO 表、locality 比例）均为可执行假设，
  正式报告必须标注 theory-only / assumption。
