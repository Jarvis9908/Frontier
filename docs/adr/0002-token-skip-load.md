# Token-Skip Load Model

Load 路径从"同步延迟 + 重新调度"改为 token-skip 模型。请求不再因 below-hit 而离开调度队列——SSD 命中只增加 `num_computed_tokens`（减少需计算的 token 数），请求正常入队 running。对齐 LMCache 真实行为。

## 决策

- Below-hit 探测结果直接增加 ``num_computed_tokens``，请求一次调度完成入队（不 defer、不重新调度）
- 删除 carry blocks 机制（不再为 below-hit hashes 分配独立 HBM blocks）
- Load latency 通过 batch 级门控注入：``ReplicaScheduleEvent`` 推迟到所有待 load 的请求完成后（``min(tier_load_ready_at)``）
- Prefetch 功能整体移除（不再仿真 LMCache 的预测式 prefetch）
- Load 仅发生一次，gate 仅第一个 forward step（chunked prefill 不受影响）

## Considered Options

- **Sync defer（当前）**: 请求移出 waiting → 等 load → 重新入队 waiting → 二次调度。高估 TTFT（多一段重新排队时间）
- **Async background（当前 enable_async_load）**: 请求直接入 running，load 在后台完成。比 sync defer 更接近 LMCache，但仍需重新调度逻辑
- **Token-skip（选择）**: 请求一次调度入 running，load latency 只影响第一个 forward step 的开始时间。与 LMCache 真实行为最接近
