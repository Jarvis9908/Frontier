# 多级 KV Cache — 阶段 3A：带宽争用模型 + 指标补全（设计与验证）

> 规则：每阶段先设计后开发；开发后回审视结构，再跑验证。
> 范围：3A 只做传输保真度与指标；3C（节点本地缓存/共享语义）单独设计，另行实施。

## 1. 阶段目标

1. **带宽争用模型**（默认开启）：同一物理链路（CPU↔GPU PCIe、SSD 读、SSD 写）上的
   并发传输按并发数共享带宽，结束事件释放份额；
2. **理论峰值参数**：SSD/PCIe 带宽按“理论峰值 × 效率因子”计算有效带宽；
   读写分离（SSD 顺序读 ≠ 顺序写）；
3. **指标补全**：per-tier lookup/hit/evict/占用、写放大、并发传输峰值，
   全部汇入 `system_metrics.json`；
4. 不改变调度状态机与事件语义，只改“传输耗时怎么算”和“指标怎么汇总”。

## 2. 架构设计

### 2.1 物理链路与并发账本

定义三类传输链路（每 replica 一个账本）：

```text
link "cpu"       : GPU <-> CPU（PCIe），store 与 load 共用
link "ssd_write" : GPU -> SSD 写（或经 CPU 级联写）
link "ssd_read"  : SSD -> CPU 读
```

新增 `TransferBandwidthLedger`（`frontier/kv_cache_transfer/bandwidth_ledger.py`）：

```python
class TransferBandwidthLedger:
    def begin(self, link: str) -> int:      # 登记，返回登记后的并发数
    def end(self, link: str) -> None:       # 传输结束释放
    def concurrency(self, link: str) -> int
    def make_stats(self) -> dict            # 各 link 峰值并发
```

并发模型（第一版）：

```text
有效带宽 = 理论峰值带宽 * bandwidth_efficiency / 当前并发数
```

按“启动时刻的并发数”定死该传输的耗时（不做中途动态提速），事件模型不变。

### 2.2 耗时计算改造

`AnalyticalTierTransferPredictor` 增加：

- `bandwidth_efficiency` 因子（配置项，默认 0.8，`(0, 1]`）；
- 所有 `get_*_time_ms` 增加 `concurrency: int = 1` 参数（默认 1，向后兼容）；
- 公式：`time = latency + size / (theoretical_bw * efficiency / concurrency)`。

调度器接入点（vllm_v1 scheduler）：

```text
创建 store/load 事件时：
  concurrency = ledger.begin(link)          # 先登记再算耗时
  duration = predictor.get_*_time_ms(..., concurrency)
  event 携带 duration
结束事件处理时：
  on_multi_level_cache_store_complete / load segment end -> ledger.end(link)
```

同步近似路径（`enable_async_load=False`）不产生事件、无并发重叠，
只应用效率因子（`concurrency=1`），行为与阶段 1 保持一致。

### 2.3 配置

新增字段（`AnalyticalMultiLevelCacheConfig`）：

```python
enable_bandwidth_contention: bool = True   # 默认开启
bandwidth_efficiency: float = 0.8          # 理论峰值 -> 有效带宽
```

既有字段语义明确为“理论峰值”：

- `gpu_to_cpu_bandwidth_gbps`：PCIe 理论峰值（读/写同值，不细分）；
- `gpu_to_ssd_bandwidth_gbps`：SSD **顺序写**理论峰值；
- `cpu_to_ssd_bandwidth_gbps`：SSD **顺序读**理论峰值；
- `ssd_capacity_gb`：SSD 容量（用户提供理论值）。

### 2.4 指标补全

`TieredCacheManager` 增加唯一副本记账：

```python
self._unique_hashes: set          # 任一层首次存储时登记
unique_blocks / unique_bytes      # unique_blocks * bytes_per_block
```

`vllm_v1` scheduler 新增 `make_multi_level_cache_stats()`：

```text
per-tier: lookup_count / hit_count / evict_count / used / capacity
unique_blocks / unique_bytes
bandwidth_peaks（各 link 峰值并发）
```

Simulator 在 `_write_output` 前收集所有 replica scheduler 的统计并传给
`MetricsStore.set_multi_level_cache_stats(...)`；system_metrics 新增：

```text
multi_level_kv_cache_statistics:
  per_tier: {cpu|ssd: {lookup, hit, evict, used_blocks, capacity_blocks}}
  unique_bytes
  write_amplification = total_store_bytes / unique_bytes
  bandwidth_contention_peak = {cpu, ssd_write, ssd_read}
```

## 3. 代码改动清单

| 文件 | 改动 |
| --- | --- |
| `frontier/config/multi_level_cache_config.py` | 2 个新字段 + 校验 + help 更新 |
| `frontier/kv_cache_transfer/bandwidth_ledger.py`（新） | 并发账本 |
| `frontier/kv_cache_transfer/analytical_tier_transfer_predictor.py` | 效率因子 + concurrency |
| `frontier/kv_cache/tiered_cache_manager.py` | 唯一副本记账 |
| `frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py` | ledger 接入、make_stats |
| `frontier/metrics/metrics_store.py` | final stats 合并 + 写放大 + 峰值 |
| `frontier/simulator.py` | 收集并注入 tier 统计 |
| `tests/unit/test_bandwidth_ledger.py`（新） | 账本单元测试 |
| `tests/unit/test_tiered_cache_manager.py` | 唯一副本测试 |
| `tests/unit/test_multi_level_cache_config.py` | 新字段校验 |

## 4. 验证设计

### 4.1 单元测试

- 账本：begin/end 并发计数、峰值、释放后恢复；
- predictor：效率因子缩放、并发分摊、默认 `concurrency=1` 向后兼容；
- 配置：`bandwidth_efficiency` 越界报错；`enable_bandwidth_contention` 默认 True；
- 唯一副本：同 hash 跨层只计一次；promotion 副本不计。

### 4.2 集成验证

- 回归：阶段 0–2 全部测试保持通过；
- 真实仿真（llama2_7b_dense_example + 三组共享前缀）：
  - 开启争用后，同一时刻的并发 store/load 耗时按并发数变长；
  - system_metrics 出现 per-tier hit/evict/占用、`write_amplification`、
    `bandwidth_contention_peak`；
  - 写放大 ≈ 层数（两层≈2，因 CPU 容量小可能部分 hash 只有 SSD 一份）；
- 关闭争用（`--no-analytical_multi_level_cache_config_enable_bandwidth_contention`）：
  行为与阶段 2 基线一致（仅效率因子影响，若效率=1 则完全一致）。

### 4.3 通过标准

1. 全部单元/回归测试通过；
2. 真实仿真跑通，指标齐全且数值符合公式；
3. 关闭争用开关时基线可复现；
4. 不改变调度状态机与事件语义。

## 5. 验证结果（2026-08-02）

### 5.1 测试结果

```text
单元（账本/效率因子/并发分摊/配置校验/唯一副本）：新增 9 个
回归（阶段 0–2 全部 + trace 三件套 + PDD guard）：107 passed
```

### 5.2 真实仿真验证

**争用生效场景**（单 replica，2 请求同 batch 同时写穿）：

```text
enable_bandwidth_contention=True（默认）：
  bandwidth_contention_peak = {cpu: 2, ssd_write: 2}
  store_time_ms = 1276.57   # 第二个并发 store 耗时翻倍

关闭争用 + bandwidth_efficiency=1.0：
  store_time_ms = 680.98    # = 2 x (CPU 33.6 + SSD 306.9)，与阶段 2 基线一致
```

**9 请求真实场景（llama2_7b_dense_example）完整指标**：

```text
per_tier:
  cpu: lookup=3171, hit=49, evict=127, used=64/64
  ssd: lookup=3122, hit=3119, evict=0, used=96/4096
unique_bytes = 805306368（96 blocks）
write_amplification = 2.021（≈两层写穿）
bandwidth_contention_peak = 1（该场景传输串行，无并发）
```

per-tier 指标解释：CPU 容量只有 64 block，命中仅 49 次，驱逐 127 次；
SSD 容量充足（4096 block），几乎每次探测都命中——说明该配置下
CPU 层形同虚设，缓存层次退化为 GPU+SSD 两级，可用于指导容量调参。

### 5.3 结构审视说明

- `lookup_count` 语义修正为“真实探测次数”（含 miss），`hit_count` 只计命中；
- 带宽账本按 replica 独立（每机独立 SSD 的部署语义）；跨 replica 争用
  属于 3C（节点拓扑/共享缓存）的建模范围；
- 关闭争用仅影响耗时计算，调度状态机与事件语义未变。

### 5.4 结论

阶段 3A 验收通过：带宽争用默认开启且可复现基线，指标补全到位。
下一阶段：3C（节点本地缓存/共享语义）单独设计与实施。
