# RPS（远端池化存储）数值验收报告

> 日期：2026-08-04；参数来源：`docs/deepseek-kimi建模信息.xlsx`
> 范围：co-location + `vllm_v1` + prefix caching + analytical 多级缓存；
> V4 = 8 机 x 8 卡（64 NPU，RPS-only），K3 = 16 机 x 8 卡（128 NPU，RPS-only）

## 1. 配平参数（与建模信息文件一致）

| 链路 | V4 | K3 | Frontier 配置 |
| --- | --- | --- | --- |
| 单盘读/写 | 40 / 20 GB/s | 40 / 20 GB/s | `rps_per_ssd_read/write_bandwidth_gbps = 320 / 160` |
| SSD 数 / 池读 | 96 / 3840 GB/s | 192 / 7680 GB/s | `rps_ssds_per_server = 96 / 192`、`rps_pooling_efficiency = 1.0` |
| NPU 上行（理论） | 4096 GB/s | 8192 GB/s | — |
| L1 switch（有效 = 上行 x 0.7） | 2867.2 GB/s | 5734.4 GB/s | `l1_switch_bandwidth_gbps = 32768 / 65536`、`l1_switch_efficiency = 1.0`、全局 `bandwidth_efficiency = 0.7` |
| DDR（staged 节点侧，每节点 32 GB/s） | 256 GB/s | 512 GB/s | `gpu_to_cpu_bandwidth_gbps = 256` |

读取平衡：池有效 2688 / 5376 GB/s vs switch 有效 2867.2 / 5734.4 GB/s，
池比 switch 慢约 6.7%，读瓶颈在存储池；写路径池受限（20/40 GB/s 固有）。

## 2. A/B：staged vs rdma（layerwise，配平参数）

两组均 online 模式 + 同一 trace（16 冷请求 + 8 命中请求），trace check R1–R26 全绿。
命中请求指标（TTFT 单位 ms，8 请求一致）：

| 模型 | 模式 | 冷 TTFT | 命中 TTFT | prefill | 串行 load | load 总时长 | 与计算重叠 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V4 | staged | 338.141 | **99.457** | 99.153 | 0.3038 | 18.532 | 18.228 |
| V4 | rdma | 338.141 | **99.403** | 99.153 | 0.2501 | 15.254 | 15.004 |
| K3 | staged | 119.968 | **64.509** | 64.095 | 0.4139 | 38.497 | 38.083 |
| K3 | rdma | 119.968 | **64.346** | 64.095 | 0.2509 | 23.335 | 23.084 |

结论：

- `rdma TTFT <= staged TTFT` 成立（V4 99.403 < 99.457；K3 64.346 < 64.509）；
- 差值 = staged 额外 `cpu_to_gpu` 首层串行填充（V4 约 0.054 ms，K3 约 0.163 ms），
  与「单段 vs 两段」解析界一致；
- 两种模式下 load 几乎完全被逐层 prefill 计算掩盖（overlap ≈ total），
  TTFT 逼近 `prefill + 首层串行填充`。

### 验收过程中发现并修复的问题

1. **rdma layerwise 零重叠 bug**：layerwise 准入门闩原先检查
   `plan.loaded_upto < 0`，而 rdma 计划没有 CPU 段、`loaded_upto` 恒为 -1，
   导致请求直到整个加载链完成才被准入（V4 rdma 命中 TTFT 高达 114.4 ms）。
   已改为 `plan.ready_upto() < 0`（rdma 返回 `rps_loaded_upto`），修复后
   load 完全隐藏（V4 99.40 ms；K3 87.5 -> 64.35 ms）。
2. **staged 指标低估**：layerwise `rps_to_cpu` 段未累计
   `plan.load_bytes / load_time_s`，导致 `ttft_layerwise_load_total` 只含
   CPU 段；已修复（V4 staged total 3.28 -> 18.53 ms）。

## 3. 字节口径审计（A'）

per-rank 前缀块字节 = 30 x C4 + 31 x C128，block=16：
`30 x 584 x 20 + 31 x 584 x 16 = 640,064 B`（C128 压缩 entry 按 `block // ratio = 0`）。

| 项 | 公式 | 期望 | trace 实测 |
| --- | --- | --- | --- |
| RPS store（共享账本） | 16 spans x 2 blocks x 8 ranks x 640,064 | 163,856,384 B | 163,856,384 B |
| RPS load（共享账本） | 488 x 1 block x (640,064 // 61) x 8 | 40,960,768 B | 40,960,768 B |
| 节点链路（staged cpu 段） | `ranks_per_node = 8` x per-rank per-layer | 83,936 B/span | 83,936 B/span |

结论：共享池/switch 记账 = `attn_tp x per-rank x blocks`，节点链路 =
`ranks_per_node x per-rank`，A' 字节口径与实现完全一致。

## 4. RPS GC 因果链

配置：`enable_rps_gc`、`write_volume`（阈值 1 B）、`full_block`、
`structured_jitter`、`gc_fixed_overhead_ms=200`、小容量（96 x 0.0005 GiB）。

| 指标 | 值 |
| --- | --- |
| GC pass 次数 | 16（每次 store 完成触发一次） |
| 总 stall | 4274.5 ms；p50 = 226.1 ms、p99 = 617.1 ms |
| 队列深度峰值 / blocked 传输 | 0（本组时序无传输与 GC 重叠） |
| trace check | R1–R26 全绿（含 R22/R26 GC 不变量） |

写量 -> GC 触发 -> 长尾 stall 的因果链成立；「GC 期间 I/O 被阻塞/降速」
路径由单元测试（`test_rps_store_end_triggers_per_server_gc_pass`）与
R26 不变量覆盖。另修复 r24：`gc_zero_when_disabled` 现同时识别
`rps_gc` 统计，不再把 RPS GC 误判为「未启用却有 GC 事件」。

## 5. 敏感性（V4 staged）

| 变体 | 命中 TTFT (ms) | 串行 load (ms) |
| --- | --- | --- |
| 基线（switch 32768、pooling 1.0） | 99.4571 | 0.3038 |
| switch 24576（0.75x） | 99.4571 | 0.3038 |
| switch 40960（1.25x） | 99.4571 | 0.3038 |
| pooling 0.85 | 99.4571 | 0.3038 |

结论：配平 + layerwise 下 load 被计算完全掩盖，TTFT 对池/switch 带宽不敏感
（计算受限）；串行填充由固定延迟（池 0.2 + 网络 0.05 ms/层）主导。带宽
敏感性只有在 load > compute（如 K3 状态缓存更大、带宽降档、或关闭
layerwise）时才会显现，是后续标定实验的观察点。

## 6. 结论

- 验收标准全部满足：配置/guard、状态机、A/B（rdma <= staged）、字节口径、
  GC 因果链、trace R1–R26、敏感性口径；
- **推荐 rdma 作为目标传输**：单段直读、无 DDR 暂存瓶颈（每节点 32 GB/s）、
  命中 TTFT 最低；staged 保留用于对照与无 RDMA 场景；
- 无实测数据前提下，参数锚点（单盘 40/20 GB/s、switch = 上行 x 0.7、
  池化线性）已与建模信息文件对齐，后续用真实测速数据标定 `pooling_efficiency`
  与固定延迟即可。
