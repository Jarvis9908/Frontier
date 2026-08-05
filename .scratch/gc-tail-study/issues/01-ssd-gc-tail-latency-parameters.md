# 真实 SSD/RPS GC 长尾参数调研

Status: resolved
Type: research
Blocked by:

## Question

为 Frontier 的 `gc_*` 参数族提供有文献/公开数据支撑的**低/中/高三档 + 优化地板**参数集，
并给出把调研数值映射到仿真参数（`gc_fixed_overhead_ms`、`gc_copy_bandwidth_gbps`、`gc_lognormal_mu/sigma`、
`gc_trigger_mode` + 触发阈值、`gc_service_policy`、`gc_parameter_source=theory` 档）的对照表：

- 数据中心级 NVMe SSD（U.2/E1.S、TLC/QLC）GC 长尾 stall 的典型幅度（ms）、发生频率（按写量/时间/每 I/O 概率），
  分布形状与 p99/p99.9 尾部量级；
- 现代缓解手段（超配 OP、ZNS、host-aware GC、延迟写入/写缓冲、GC 调度错相）能把幅度与概率压到的“优化地板”量级；
- 服务器级聚合池（96–192 盘，如 V4/K3 的 RPS 配置）多盘并发/错相对单次 I/O 长尾的聚合影响；
- CPU(DRAM) 对照介质：DDR 带宽、NUMA 拷贝延迟、相对 SSD 长尾的数量级差异；
- 每项结论标注来源（论文/官方文档 URL 或本地文件引用）与置信度；明确哪些是 theory-only 假设。

## Deliverable

单一 Markdown 文件 `.scratch/gc-tail-study/research/01-ssd-gc-tail-latency-parameters.md`：
参数表（档位 x 幅度 x 概率 x sigma x 服务策略）、来源清单、映射到 `gc_*` 的推荐值、优化地板建议。

## Resolution

由 /research 子代理在 charting 会话中解决：claim → 调研 → 写 findings 文件 → 在票内追加 `## Answer`（gist + 链接）→
`Status: resolved` → 在 map.md 的 Decisions-so-far 追加一行上下文指针。

## Answer

调研完成（2026-08-05，主代理直接调研，与票 02 先例一致；findings：
`.scratch/gc-tail-study/research/01-ssd-gc-tail-latency-parameters.md`）：
采用三档 + 优化地板参数集——baseline A=100ms/p=5e-4/σ=1.0（FAST'21 持续写 >100ms、
FAST'13 1–20ms 中位、SSD-iq mean≈100µs/p99 200–500µs），幅度优化 30/10ms，
概率优化 p=1e-4，地板 10ms/1e-4（ZNS/GC 旁路可达，p99.99 降 25% 量级），
理论极限 1ms/1e-5；换算定稿：A = p99 目标、`mu = ln(A) − 2.326σ`、
`interval = E[stall]/p`（σ=1.0 时 100ms/5e-4 → 32.2s）；正式因子用
`gc_trigger_mode=periodic + explicit + full_block + lognormal` 解耦 A 与 p，
`write_volume/occupancy + theory` 作为负载耦合真实档；RPS 为 per-server GC
（机制实验 rps_num_servers=1 保确定性，多盘错相列扩展）；CPU(DRAM) 对照无 GC
（DDR 延迟 ns–µs 级 vs NVMe 100µs–100ms+）。所有数值 theory-only。
