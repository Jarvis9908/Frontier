# Frontier

Frontier 是 LLM 推理系统的离散事件仿真器；本术语表覆盖多级 KV 缓存与远端池化存储（RPS）建模的领域语言。

## Language

**多级 KV 缓存（multi-level KV cache）**:
前缀缓存块在 GPU、CPU、SSD 与远端池化存储各层持有独立副本的分层缓存体系；写入时 fan-out 到所有启用层，读取时按序查询并在命中低层时提升。
_Avoid_: 分级缓存、tier 缓存

**cache domain（缓存域）**:
一台机器上本地 CPU/SSD 池的最小隔离单元；不同域的副本互不可见。
_Avoid_: 节点缓存、域缓存

**远端池化存储（RPS）**:
跨缓存域共享的存储池，由一台或多台存储服务器聚合 SSD 构成，经 L1 switch 与计算集群通信。
_Avoid_: 远端缓存、remote KV、pooled KV

**存储服务器（storage server）**:
RPS 池内一台由 N 块同构 SSD 聚合而成的设备；同服务器内的并发 I/O 共享服务器级池带宽。
_Avoid_: 存储节点、pool node

**L1 switch（一级交换机）**:
连接计算集群与存储服务器的共享网络设备；所有 RPS 传输均经过它，按聚合理论带宽与固定延迟建模。
_Avoid_: 核心交换机、网络层

**传输模式（I/O mode）**:
RPS 的读写路径语义：`staged`（经 CPU 暂存的两段式读写，命中提升 CPU 副本）或 `rdma`（GPU 与存储服务器间单段直读直写，不产生 CPU 副本）。
_Avoid_: 传输路径、transport

**写穿（write-through fan-out）**:
batch 结束时把新完整前缀块同时写入所有已启用低层的副本。
_Avoid_: 级联写、同步写

**读时提升（read-through promotion）**:
低层命中并读回 GPU 时，顺带在更高层建立一份 READY 副本。
_Avoid_: 预取、缓存填充

**逐层加载（layerwise load）**:
按 transformer 层切分 KV 传输，并与逐层 prefill 计算重叠的异步加载语义。
_Avoid_: 分层加载

**聚合盘池（aggregated disk pool）**:
一台存储服务器内 N 块 SSD 的池化抽象；池的理论带宽 = N × 单盘带宽 × 池化效率。
_Avoid_: RAID、盘阵列

**池化效率（pooling efficiency）**:
聚合盘池有效带宽相对「盘数 × 单盘带宽」的折减系数，默认 1.0（线性聚合）。
_Avoid_: 聚合系数、带宽折减
