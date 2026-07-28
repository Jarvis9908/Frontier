# Frontier Multi-Tier KV Cache Simulation

仿真 LMCache/vLLM 的多级 KV 缓存卸载行为，重点关注 SSD GC 长尾对推理延迟的影响。

## Language

**Tier**:
一层物理存储（HBM / DRAM / SSD），有独立容量和带宽。每层可以有独立的驱逐策略。
_Avoid_: Level, layer (与 model layer 混淆)

**Transport**:
KV 数据在两个 Tier 之间的单向移动。一个 transport 包括 Start/End 事件对，其间隔为带宽延迟（+ 可能的 GC 排队等待）。
_Avoid_: Transfer, copy

**Below-hit**:
请求的 prefix 在 HBM 中缺失但在更低 Tier（SSD/DRAM）中命中。需要 transport（load）才能进入 HBM。
_Avoid_: Cache miss, external hit

**GC Pass**:
一次 SSD 垃圾回收暂停。由写入计数器跨越阈值触发，采样 lognormal 分布得到 stall 时长。期间 IO 按服务策略（FullBlock/DegradedBandwidth）处理。

**Layerwise Load**:
逐层加载，KV transport 与模型计算重叠。使用解析流水线公式：`effective = max(per_layer_load, total_load - efficiency * (L-1) * min(per_layer_load, per_layer_compute))`。其中 `layerwise_overlap_efficiency` 为可配置重叠效率因子（0~1，默认 1.0 = 完美重叠）。

**Layerwise Store**:
暂不建模。Store 在每 forward step 结束时一次性完成所有层的 GPU→DRAM 拷贝（与 LMCache `use_layerwise=False` 默认行为一致）。

**Layerwise Overlap Efficiency**:
重叠效率因子，1.0 = 完美流水线（I/O 与计算可完全重叠），0.0 = 无重叠（等价于纯带宽延迟）。TODO: 可用 LMCache 实测数据校准。

**Prefetch** (已移除):
仿真中不再建模 LMCache 的预测式 prefetch 功能。

**GDS** (GPU Direct Storage):
GPU 与 SSD 之间的直通 DMA 路径，绕过 CPU/DRAM。在仿真中建模为单段带宽路径（双向）。

**Store Deferred**:
Store transport 不阻塞下一个 batch 的调度。KVTierStoreStartEvent 和 ReplicaScheduleEvent 同时发射，Store End 仅记录指标。

**Async Load**:
Below-hit load 不延迟请求入队。请求直接进入 running，load 在后台完成。

**Token-skip** (Gap 3 对齐):
Below-hit 命中只增加 `num_computed_tokens`（减少需计算的 token 数），请求正常入队 running。Load latency 通过 batch 级门控注入：ReplicaScheduleEvent 推迟到所有请求的 load 完成后才发射。不再使用 carry blocks 机制。

**Batch-level gating**:
KV load 在 batch 级别等待：下一个 ReplicaScheduleEvent 推迟到 `min(tier_load_ready_at)` 所有请求的 load 都完成后。未完成的请求阻塞整个 batch（与 LMCache 真实行为一致）。

**Carry block** (已废弃):
旧的 below-hit 分配机制——为 SSD 命中的 prefix hash 分配空 HBM block。Token-skip 模型下不再需要。
