# 真实在线长上下文工作负载调研

Status: resolved
Type: research
Blocked by:

## Question

为 32K–1M prompt 的在线推理实验提供可复现的负载规格，并有公开资料支撑：

- 长上下文在线服务（32K/64K/128K/256K/512K/1M）的 prompt 长度分布形态与典型分位（均值、p50/p90/p99）；
- 到达过程：QPS 量级、Poisson vs 突发（gamma）的典型用法与负载档（低/中/高/过载）设定方法；
- prefix cache 命中率与分层命中（GPU/CPU/RPS）的公开参考：session 内多轮复用、共享系统提示、跨 session 前缀复用比例；
- 长上下文服务的 SLO 参考：TTFT p95/p99、TPOT 量级（不同 prompt 长度档）；
- 输出一份可直接生成 Frontier trace CSV
  （列：`arrived_at,num_prefill_tokens,num_decode_tokens,session_id,block_hash_ids`）的工作负载规格与生成配方，
  覆盖 6 个长度档、2–3 个到达负载档、共享前缀/独立前缀两种 locality 模式、可指定分层命中率的场景模板。

## Deliverable

单一 Markdown 文件 `.scratch/gc-tail-study/research/02-online-long-context-workload.md`：
负载规格表、来源清单（URL/文件）、trace 生成配方（长度分档、block_hash_ids 构造、命中率控制方法）。

## Resolution

由 /research 子代理在 charting 会话中解决：claim → 调研 → 写 findings 文件 → 在票内追加 `## Answer`（gist + 链接）→
`Status: resolved` → 在 map.md 的 Decisions-so-far 追加一行上下文指针。

## Answer

调研完成（2026-08-05，主代理直接调研，子代理槽位被票 01 占用；findings：
`.scratch/gc-tail-study/research/02-online-long-context-workload.md`）：
负载规格采用六档重尾长度分布（32K/64K/128K/256K/512K/1M，占比 30/25/20/12/8/5%，
p50≈64K、p90≈256K、p99≈512K–1M）；到达过程用 Poisson，负载档按 GC-off 基线利用率
标定（40/70/90/110%）；prefix locality 分 SHARED（固定系统提示 50%）、SESSION（多轮复用）、
INDEP（独立前缀）三场景，命中率目标档 0.4/0.7/0.9（公开参考：vLLM 固定系统提示命中率
60–80%、Mooncake 池化命中 >95%）；SLO 按长度档缩放 TTFT p95（32K=2s … 1M=30s），
TPOT p95<150ms；trace 配方用 block_size=128、共享前缀固定 block ID + 私有前缀唯一 ID、
Poisson 到达、预热填充缓存。所有数值档位除文献锚点外均标注 assumption/theory-only。
