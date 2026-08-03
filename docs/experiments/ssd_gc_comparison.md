# SSD GC 长尾时延仿真 - GC on/off 对比实测

> 状态：theory-only（dummy 计算 + 未标定 GC 参数；只用于机制与趋势验证）
> 标定状态：**待定**。用户确认需要真实使用本功能时，再指定目标硬件与实测数据源，
> 替换 `gc_*` 参数并升级为标定级结论（TODO(calibration)）。
> 日期：2026-08-03
> 分支：`codex/ssd`（layerwise M6 + SSD GC M0/M1/M3）

## 1. 实验配置

- 架构：`co-location` + `vllm_v1` + `enable_prefix_caching=True` + analytical 多级缓存；
- 模式：`online`（尊重 trace 到达时间）；
- 模型：`meta-llama/Llama-2-tiny`，dummy 执行时间 5ms（非实测性能）；
- trace：`examples/fixtures/prefix_cache_eviction_trace.csv`（3 个请求，t=0/100/200s，
  请求 3 复用请求 1 的前缀 11|22）；
- 缓存：GPU 3 blocks（block_size=16）、CPU ≈ 2 blocks（0.0000005 GiB）、SSD 8 GiB；
  CPU 容量故意设小，使请求 1 的副本被逐出 CPU、请求 3 命中 SSD（SSD-only 的 CPU=0 是
  本分支既有死锁，已通过配置校验 fail fast 修复；示例使用 CPU≈2 blocks 规避）；
- layerwise load：开启；
- SSD GC（on 组）：`periodic` 触发（interval=100s、phase=0，GC 落在 t≈0/100/200s）、
  `full_block` 服务策略、lognormal stall（mu=ln(100)、sigma≈0 → stall≈100ms）、seed=1。

运行命令等价于：

```bash
export ENABLE_SSD_GC=true bash examples/architecture/co-location/offline/dense_ssd_gc_prefix_caching.sh
export ENABLE_SSD_GC=false bash examples/architecture/co-location/offline/dense_ssd_gc_prefix_caching.sh
```

## 2. 结果：GC off vs GC on（100ms stall / full_block）

| 指标 | GC off | GC on | 差值 |
| --- | ---: | ---: | ---: |
| req1 TTFT | 180.0 ms | 180.0 ms | 0 |
| req2 TTFT | 180.0 ms | 180.0 ms | 0 |
| req3 TTFT（SSD below-hit） | 180.2 ms | 280.2 ms | **+100.0 ms** |
| TTFT p50 / p90 / p95 / p99 | 180.0 / 180.1 / 180.1 / 180.1 ms | 180.0 / 260.1 / 270.1 / 278.1 ms | 尾部 +100 ms |
| 仿真结束时间（makespan） | 200.360 s | 200.460 s | +0.100 s |
| SSD load 计数 | 2 | 2 | 0 |
| `ssd_gc_count` | - | 3 | - |
| `ssd_gc_blocked_load_count` | - | 1 | - |
| `ssd_gc_blocked_store_count` | - | 2 | - |
| `ssd_gc_extra_load_ms` | - | 100.0 ms | - |
| `ssd_gc_extra_store_ms` | - | 200.0 ms | - |
| `ssd_io_queue_depth_peak` | - | 1 | - |

解读：

1. **机制成立**：t=200s 的 GC 窗口与请求 3 的 SSD below-hit load 重叠，load 被排队到
   `gc_end + transfer_time`，TTFT 增量精确等于注入的 100ms stall；
2. **layerwise 掩不掉 GC 等待**：请求 3 的 load 是 layerwise（2 层），但 GC 排队等待
   以 `gc_wait_ms` 原样进入 TTFT（见 Perfetto 中 `kv_cache_load` span 的
   `gc_blocked=true`、`gc_wait_ms=100ms`）；
3. **store 阻塞不影响 TTFT**：请求 1/2 的 SSD store 在 GC 窗口内被延迟（+100ms each），
   但 store 是异步后台流量，本实验请求不依赖这些 block，故 TTFT 不变；在依赖
   `HIT_PENDING` 的场景会转为请求等待（模型行为，见设计文档 §5.8）；
4. **整体服务性能**：3 请求 / 200.36s（off）→ 200.46s（on），完成吞吐几乎不变
   （低负载下 GC 只延迟关键请求）；尾部时延（p90-p99）整体右移 100ms。

## 3. 参数扫描：服务策略 × stall 档位

`python scripts/sweep_ssd_gc.py`（7 次运行，同 trace/配置）：

| run | policy | stall | gc# | req1 | req2 | req3 | ΔTTFT3 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gc_off | - | 0 | 0 | 180.0 | 180.0 | 180.2 | 0.0 |
| full_block 20ms | full_block | 20 | 3 | 180.0 | 180.0 | 200.2 | +20.0 |
| full_block 100ms | full_block | 100 | 3 | 180.0 | 180.0 | 280.2 | +100.0 |
| full_block 500ms | full_block | 500 | 3 | 180.0 | 180.0 | 680.2 | +500.0 |
| degraded 20ms | degraded | 20 | 3 | 180.0 | 180.0 | 180.3 | +0.1 |
| degraded 100ms | degraded | 100 | 3 | 180.0 | 180.0 | 180.3 | +0.1 |
| degraded 500ms | degraded | 500 | 3 | 180.0 | 180.0 | 180.3 | +0.1 |

解读：

- `full_block` 是"长尾注入"模型：窗口内 I/O 整体等待到 GC 结束，TTFT 增量 ≈ stall；
- `degraded_bandwidth` 是"持续降速"模型：只放大窗口内传输本身（本实验 KV 块极小，
  传输仅 0.1ms，2 倍后 +0.1ms），GC 时长本身不直接进入 TTFT——它适合模拟低烈度
  后台 GC，不适合模拟长尾尖峰；
- 两个模型分别覆盖了真实 SSD GC 的两种表现形态，结论应按场景取用。

## 4. Perfetto 观察方式

```bash
python -m frontier.trace export \
  outputs/examples/co-location/offline/meta_llama_llama_2_tiny/online_serving/dense_ssd_gc_prefix_caching_gc_on \
  --format perfetto
# 用 ui.perfetto.dev 打开 export/perfetto_trace.json
```

在 GC on 的 trace 中应看到：

- `cat=gc` 的 `ssd_gc` "X" 区间（t≈0/100/200s，各 100ms，`tid=domain_id`）；
- `DES Events` 轨道上 `SSDGcStartEvent` / `SSDGcEndEvent` instant 标记；
- 请求 3 的 `kv_cache_load` span 在 t=200s 处 `gc_blocked=true`、`gc_wait_ms≈100ms`，
  时间上压过 `ssd_gc` 窗口；
- REQUEST span attrs 中 `gc_wait_ms` / `gc_load_wait_ms` / `gc_store_wait_ms` 归因完整；
- 结构化 trace check（r20-r24）全部通过：`trace_checks.json failed=[] warned=[]`。

GC off 的 trace 作为对照：无任何 GC event/span，请求 3 的 load 正常完成。

## 5. 结论边界

- 本实验为 **theory-only**：dummy 计算时延、未标定的周期触发与 100ms stall 均为假设；
- 结论仅支撑机制与趋势（GC 排队进入 TTFT、layerwise 掩不掉、full_block vs degraded
  的行为差异），不代表目标硬件的定量性能；
- 获得实测 SSD 数据后，替换 `gc_*` 参数（触发间隔/写量阈值、stall 分布、服务形态）并
  扩大 workload 矩阵，才能升级为标定级结论。

## 6. 产物位置

```text
outputs/examples/co-location/offline/meta_llama_llama_2_tiny/online_serving/
├── dense_ssd_gc_prefix_caching_gc_off/   # 对照 run（metrics + trace + perfetto）
└── dense_ssd_gc_prefix_caching_gc_on/    # GC run（metrics + trace + perfetto）
outputs/ssd_gc_sweep/                     # 7 组参数扫描 run
```
