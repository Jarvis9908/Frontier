# Two-stage KV Store Transport

Store path 拆分为两个阶段：Stage 1 (GPU→DRAM, 同步) 和 Stage 2 (DRAM→SSD, 异步)。对齐 LMCache 真实行为——GPU→CPU memcpy 在 forward 结束后同步完成，CPU→Disk 由后台线程池异步处理，不阻塞推理。

## 决策

- Stage 1 (同步): ``KVTierStoreStartEvent → KVTierStoreStage1EndEvent``，延迟 = ``size / host_link_bw``，阻塞下一个 batch
- Stage 2 (异步): ``KVTierStoreStage1EndEvent → KVTierStoreStage2EndEvent``，延迟 = ``size / ssd_write_bw``，不阻塞 batch。物理写入已在 Stage 1 前的 `_store_completed_chunks_instant` 完成，Stage 2 仅建模传输延迟
- DRAM 暂存区暂不实现（后续补），Stage 1 和 Stage 2 之间仅建模时序，不建模 DRAM 内存分配和容量压力
- GDS 开启时 store 也走单段直通（之前仅 load 方向）
- Store 触发时机从 batch 边界改为每个 forward step 结束时

## Considered Options

- **单阶段模型（当前）**: `KVTierStoreStartEvent → KVTierStoreEndEvent`，一次性建模 GPU↔SSD 全部延迟。不符合 LMCache 两阶段异步行为
- **只建模 Stage 1**: 忽略 CPU→Disk 延迟。但存储写入会触发 GC，完全忽略会低估 GC 频率
- **两阶段全同步**: 两个阶段都阻塞 batch。会高估 store 对 TPOT 的影响
