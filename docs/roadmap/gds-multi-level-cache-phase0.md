# GDS 多级 KV Cache — 阶段 0：配置骨架与 Guards（设计与验证）

> 规则：每个阶段先完成架构设计与验证设计，再开发；开发后回审视结构，再跑验证。
> 完整设计见 [gds-multi-level-cache-design.md](./gds-multi-level-cache-design.md)。

## 1. 阶段目标

阶段 0 不实现任何 GDS 传输逻辑，只把"传输模式开关与约束"钉进配置体系：

1. 在 `AnalyticalMultiLevelCacheConfig` 新增 `ssd_io_mode`（`staged` | `gds`）
   与 `gds_*` 参数族；
2. 配置类 `__post_init__` 做字段级校验，非法组合 fail fast；
3. 全程默认 `staged`，**现有行为零变化**。

## 2. 架构设计

### 2.1 设计要点

GDS 是 **SSD tier 的传输模式**而非新 tier：副本、容量、查找顺序（GPU→CPU→SSD）、
驱逐与 pin 语义全部复用 `TieredCacheManager` 的 SSD 层。传输路径差异（单段直读、
直写链路、无 CPU 提升、对齐量化、注册 GPU 池预算）由 predictor、带宽账本与
调度器签发逻辑表达。

### 2.2 配置字段

```python
ssd_io_mode: str = "staged"          # staged | gds
gds_read_bandwidth_gbps: float = 56.0
gds_write_bandwidth_gbps: float = 28.0
gds_read_latency_ms: float = 0.02
gds_write_latency_ms: float = 0.05
gds_alignment_bytes: int = 4096
gds_buffer_pool_mb: float = 128.0
gds_chunk_size_mb: float = 0.0
gds_fallback_to_staged: bool = True
gds_supported: bool = True
gds_share_pcie_with_cpu: bool = False
```

### 2.3 校验规则（配置类 `__post_init__`）

```text
- ssd_io_mode 仅允许 staged | gds
- ssd_io_mode == gds 时要求 ssd_capacity_gb > 0（GDS 是 SSD tier 的模式）
- ssd_io_mode == gds 时要求 enable_async_load=True（DMA 异步事件语义）
- gds_supported=False 且 gds_fallback_to_staged=False 时报错（无回退路径）
- gds_alignment_bytes 为 2 的幂且 >= 512
- gds_buffer_pool_mb > 0；gds_chunk_size_mb >= 0
- gds_read/write_bandwidth_gbps > 0；latency >= 0
```

注意：默认 `ssd_io_mode="staged"`，`flat_dataclass` 急切实例化 analytical
子类时不会触发任何 GDS 校验；只有用户显式选择 `gds` 才会 fail fast。

## 3. 代码改动清单

| 文件 | 改动 |
| --- | --- |
| `frontier/config/multi_level_cache_config.py` | `ssd_io_mode` + `gds_*` 字段与校验 |
| `tests/unit/test_multi_level_cache_config.py` | GDS 配置校验测试 |
| `tests/unit/test_gds_multilevel_cache.py`（新） | GDS 配置/传输单元测试 |

## 4. 验证设计

### 4.1 单元测试

- 默认 `ssd_io_mode="staged"`，所有现有测试零改动通过；
- `ssd_io_mode="gds"` + `ssd_capacity_gb=0` 报错；
- `ssd_io_mode="gds"` + `enable_async_load=False` 报错；
- `gds_supported=False` + `gds_fallback_to_staged=False` 报错；
- 非法对齐值（非 2 的幂、< 512）报错；
- 非法带宽/延迟/池容量报错；
- flat CLI surface 生成 `--analytical_multi_level_cache_config_ssd_io_mode` 等参数。

### 4.2 回归

```text
pytest tests/unit/test_multi_level_cache_config.py
pytest tests/unit/test_multi_level_cache_lookup.py
pytest tests/unit/test_tiered_cache_manager.py
```

### 4.3 通过标准

1. 全部相关测试通过；
2. 默认配置构造/CLI 解析不报错；
3. GDS 非法组合 fail fast。

## 5. 验证结果（2026-08-03）

### 5.1 实现中的结构审视发现

- **发现**：`GdsIoBudget` 的 store 预算若在 batch end 被 defer，原实现要等
  下一次 batch end 才重试，长解码批次下可能明显延迟。**修正**：
  `ReplicaScheduleEvent` 在每次调度事件时顺带 drain 一次 deferred store
  描述符（`take_pending_multi_level_store_events` 改为保留未签发项）。
- **发现**：`KVCacheStoreEndEvent` 增加 `size_bytes` 关键字会破坏测试桩
  （`_FakeReplicaScheduler.on_multi_level_cache_store_complete`）。**修正**：
  回调签名保持原样，预算释放量在调度器内按
  `len(hashes) * bytes_per_block` 计算。
- **发现**：回退计数放在 `_ssd_transport_for_domain` 查询里会被
  `release_ssd_io_slot` 等路径重复累计。**修正**：helper 保持纯净，回退只在
  实际签发 store/load 传输的位置计数。
- **发现**：`flat_dataclass` 对函数内定义的 wrapper 类不生成 poly `_type`
  字段（现有测试都在模块级定义 wrapper）。**修正**：GDS flat CLI 测试的
  wrapper 移到模块级，与既有约定一致。

### 5.2 测试结果

```text
pytest tests/unit/test_gds_multilevel_cache.py
      tests/unit/test_multi_level_cache_config.py
      tests/unit/test_multi_level_cache_lookup.py
      tests/unit/test_tiered_cache_manager.py
      tests/unit/test_cache_domain.py
      tests/unit/test_ssd_gc_e2e.py
      tests/unit/test_prefix_cache_cluster_validation.py
-> 68 passed

全量 tests/unit（排除 torch 缺失的 3 个收集错误）：
基线（HEAD）: 55 failed / 953 passed / 8 skipped
本阶段改动后: 55 failed / 974 passed / 6 skipped
失败用例清单逐条 diff 为空（完全一致），确认全部为既有环境/平台问题
（torch 未安装、Windows 路径分隔符、caplog 捕获、bash 校验、config_optimizer
缺失等），本阶段零回归。
```

### 5.3 端到端冒烟（analytical + dummy，Windows 环境直跑 CLI）

```text
1. GDS-only + 共享 session trace：
   gds_store_count=1，ssd_io_mode=gds，gds_io_budget 峰值正确，
   bandwidth_contention_peak={"gds_write": 1}；
   trace check failed=['r12']（与 staged 基线完全一致，既有行为）。
2. GDS-only + eviction trace（强制 SSD 命中）：
   gds_load_count=1，ssd_hit_count=5，gds_store_count=2，
   单段 kv_cache_load span attrs: segment=ssd_to_gpu, transport=gds，
   load_time 含 4KB 对齐量化与 bandwidth_efficiency=0.8；
   trace check 全部通过。
3. CPU+GDS（eviction trace）：
   CPU 命中优先（cpu_hits=5），SSD store 走 gds_write；
   load_count=1，无 GDS load（CPU 层优先，符合查找顺序）。
4. layerwise GDS（eviction trace）：
   gds_load_count=2（2 层直读），layerwise_load_count=1，
   overlap 为单层直读时长，trace check 全部通过。
5. 回退（gds_supported=False）：
   ssd_load_count=1（staged 两段），gds_load/gds_store=0，
   gds_fallback_count=4（2 store + 2 load 传输），
   per_node 输出 gds_supported=False。
6. gds_share_pcie_with_cpu=True：
   bandwidth_contention_peak={"cpu": 1}（GDS 并入 PCIe 链路）。
```

### 5.4 结论

阶段 0 验收通过，且 M1（单段直读/直写核心路径）、M2（layerwise 直读流水线、
回退、metrics/trace、示例脚本）、M3（`GdsIoBudget` 池预算、PCIe 共享开关）
在同一轮开发中一并落地并完成端到端验证；默认 `staged` 行为零变化。
