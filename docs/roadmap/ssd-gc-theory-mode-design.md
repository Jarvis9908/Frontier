# SSD GC theory 参数推导模式（M4）详细设计

> 状态：已实现（M4，`codex/ssd` 分支；配置/推导/状态机/审计/示例/测试齐全）
> 上游：`docs/roadmap/ssd-gc-long-tail-latency-design.md`（GC 总体设计），
> 其中 §6.6 为理论调研、§6.7 为可行性评估、§6.7.6 为本设计的输入约束。
> 本文档是该理论模式的**独立详细设计**，包含配置模型、推导链、状态机扩展、
> 审计输出、验证方案与文件改动清单。

## 1. 背景与目标

### 1.1 背景

- 项目 SSD 无实测数据，只有理论峰值带宽（`gpu_to_ssd_bandwidth_gbps` /
  `cpu_to_ssd_bandwidth_gbps`）、容量（`ssd_capacity_gb`）与
  `bandwidth_efficiency`；
- 已实现的事件驱动 DES GC 状态机依赖手工 `gc_*` 参数（`explicit`），
  这些参数与容量/带宽解耦，且 `structured_jitter` 默认公式与 WA 理论
  不自洽（整盘有效页 vs 单次 pass 增量拷贝量，见总体设计 §6.7.2）；
- LLM 推理的 KV cache 访问是追加/顺序写主导，真实 FTL 的 GC 触发是
  空闲空间/水位驱动，而非纯字节数驱动（总体设计 §6.7.6）。

### 1.2 目标

1. 提供 `gc_parameter_source="theory"`：从 `{容量, 理论峰值带宽, 填充率,
   GC 带宽占比, 单次 pass 拷贝预算}` 自动推导全部 GC 参数，输出可审计的
   理论参数报告；
2. 新增 `occupancy` 触发语义：缓存区占用率达到高水位即触发 GC，适合
   KV cache 实际仿真场景；`write_volume` 保留并提供 WA 三档敏感性；
3. 保持 `explicit` 模式与 `enable_ssd_gc=False` 字节级回归；
4. 提供示例脚本与端到端验证，输出 Perfetto trace 与 theory-only 审计。

### 1.3 范围

- `frontier/config/multi_level_cache_config.py`：新增配置字段与校验；
- `frontier/kv_cache_transfer/ssd_gc_theory.py`：纯函数推导模块（新）；
- `frontier/kv_cache_transfer/ssd_gc_state.py`：theory 覆盖层、occupancy
  触发、审计统计；
- `frontier/scheduler/.../vllm_v1_engine_replica_scheduler.py`：注入
  SSD 占用率回调；
- `frontier/events/ssd_gc_events.py`、`frontier/metrics/metrics_store.py`、
  `frontier/trace/`：trace/metrics 审计扩展；
- 测试与示例脚本。

### 1.4 非目标

- 不做进程内 mini-FTL / segment 级仿真（总体设计 §6.7.4 方案 E，留作 v2）；
- 不接外部 FTL 仿真器（MQSim/SimpleSSD，方案 D，留作未来标定来源）；
- 不做解析排队论叠加（方案 C，可另起验证脚本）；
- 不改变 `periodic` 触发语义（机制验证入口保留）。

### 1.5 成功标准

- `explicit` 模式全量测试通过（字节级回归）；
- theory 模式下推导值与公式一致、守恒审计成立；
- occupancy 模式：低占用不触发、跨高水位必触发、pass 预算与水位差一致；
- 端到端仿真可观察到 GC span/事件，`trace check`（r20-r24）通过；
- 输出固定带 theory-only 标注与推导中间量。

## 2. 设计原则

1. **自洽优先**：触发阈值 T、单次 pass 拷贝预算 B_gc、stall 三者满足
   `B_gc = (WA-1) × T`、`stall = B_gc / copy_bw`；
2. **输入最小化**：只有容量与理论峰值带宽是设备事实，其余收敛为三档假设
   （low/base/high）并做敏感性；
3. **机制复用**：状态机、事件、队列、trace 结构全部复用，只增加推导层与
   触发分支；
4. **审计透明**：每次运行输出推导中间量、假设档位、期望 GC 次数与
   未触发原因，禁止绝对尾值外推；
5. **显式优先**：`gc_parameter_source="explicit"` 是默认值，行为不变。

## 3. 配置模型

`AnalyticalMultiLevelCacheConfig` 新增字段：

| 字段 | 默认 | 含义 | 校验 |
| --- | --- | --- | --- |
| `gc_parameter_source` | `"explicit"` | 参数来源：显式 or 理论推导 | 枚举 |
| `gc_theory_fill_ratio` | `0.8` | 缓存区填充率 u（有效数据/容量），驱动 `WA=1/(1-u)` | (0,1) |
| `gc_theory_gc_bandwidth_fraction` | `0.35` | GC 活跃期拷贝带宽占有效带宽比例 c | (0,1] |
| `gc_theory_pass_budget_mib` | `64.0` | write_volume/periodic 单次 pass 拷贝预算 B_gc | >0 |
| `gc_occupancy_high_watermark` | `0.8` | occupancy 触发高水位 | (0,1) |
| `gc_occupancy_low_watermark` | `0.5` | occupancy 回收低水位（决定 B_gc 与再武装债务） | (0,1) |

`gc_trigger_mode` 枚举扩展为 `("write_volume", "periodic", "occupancy", "off")`。

校验规则（`__post_init__`）：

- `gc_parameter_source` 必须为 `explicit` / `theory`；
- theory 模式：`0 < gc_theory_fill_ratio < 1`、`0 < gc_theory_gc_bandwidth_fraction <= 1`、
  `gc_theory_pass_budget_mib > 0`；
- `0 < gc_occupancy_low_watermark < gc_occupancy_high_watermark < 1`；
- `gc_trigger_mode="occupancy"` 不要求 theory 来源（显式模式也可用，
  stall 采用显式配置；theory 模式自动推导 stall）。

## 4. 理论推导链（纯函数）

新模块 `frontier/kv_cache_transfer/ssd_gc_theory.py`，导出不可变结果对象
`SsdGcTheoryParams` 与纯函数 `derive_theory_parameters(config, capacity_bytes)`。

```text
u       = gc_theory_fill_ratio
WA      = write_amplification if > 0 else 1 / (1 - u)
B_eff   = cpu_to_ssd_bandwidth_gbps × bandwidth_efficiency      # 有效峰值
copy_bw = B_eff × gc_theory_gc_bandwidth_fraction               # c

write_volume / periodic:
  B_gc   = gc_theory_pass_budget_mib × MiB
  T      = gc_trigger_write_gb > 0 ? 显式覆盖 : B_gc / (WA - 1)

occupancy:
  B_gc   = (high - low) × capacity_bytes
  T      = B_gc                          # 回收债务（见 §5.1）

stall_base_ms = B_gc / copy_bw × 1e3 + gc_fixed_overhead_ms
degraded_ratio = max(1 - c, 0.01)        # 仅 degraded 模式生效
lognormal_mu = ln(stall_base_ms)
```

守恒审计约束（推导即保证，运行时再断言）：

```text
write_volume: (WA - 1) × T == B_gc
occupancy:    单次 pass 回收 = (high - low) × capacity
全局:         sum(stall) × copy_bw ≈ (WA-1) × store_bytes（±jitter）
```

三档假设（默认扫描矩阵，来自总体设计 §6.7.3）：

| 假设 | low | base | high |
| --- | --- | --- | --- |
| u | 0.7 | 0.8 | 0.9 |
| c | 0.2 | 0.35 | 0.5 |
| B_gc | 16 MiB | 64 MiB | 256 MiB |
| sigma（复用 `gc_lognormal_sigma`） | 0.5 | 1.0 | 1.5 |

## 5. SsdGcState 状态机扩展

### 5.1 触发语义

**write_volume（theory）**：阈值 `T = B_gc/(WA-1)`；WA 按
`gc_theory_fill_ratio` 推导，或 `write_amplification > 0` 时用户覆盖。
每次累计主机写达到 T 触发一次；pass 结束后仅对窗口期内新增写量探测链式
触发（沿用现有逻辑）。

**occupancy（新增）**：

```text
触发条件：usage(SSD) >= high_watermark 且已武装（armed）
首次触发：armed 初始为 True（跨水位立即触发）
pass 预算：B_gc = (high - low) × capacity_bytes
再武装：pass 结束后，累计主机写 ≥ B_gc 时重新 armed
        （= 已回收的物理空间被新写入重新消耗，避免逻辑占用
          不下降导致的无限链式触发）
```

设计说明：分析模型中 `TieredCacheManager.usage(SSD)` 是**逻辑缓存占用**，
GC 回收的是物理空间，逻辑占用不会因 GC 下降，因此"持续到 u <= low"落地为
**回收债务再武装**规则：一次 pass 回收 `(high-low)×capacity`，此后只有
新写入重新消耗该空间（累计 `B_gc` 字节）才再次触发，且仍要求占用 ≥ 高水位。
该规则确定、可审计，且与真实 FTL 的"回收-再填满-再回收"节奏一致。

**periodic**：语义不变（机制验证入口）；theory 模式下 stall 仍由推导链给出。

### 5.2 stall 抽样

- `structured_jitter`（theory 默认）：`base = B_gc/copy_bw + overhead`，
  `stall = base × lognormal(0, sigma)`；
- `lognormal`：`stall ~ lognormal(mu=ln(base), sigma)`（mu 由推导给出，
  不再用手工 `gc_lognormal_mu`）；
- 显式模式沿用现有公式，字节级不变。

### 5.3 服务模型

- `degraded_bandwidth`：theory 模式降速比 `r = max(1-c, 0.01)`（与 c 联动，
  GC 占用 c 份额、业务 I/O 获得剩余份额）；显式模式用
  `gc_degraded_bandwidth_ratio`；
- `full_block`：语义不变（前台 GC 极端档）。

### 5.4 确定性

- 推导为纯函数，同一配置+容量输出相同参数；
- occupancy 的 usage 采样只读缓存管理器状态，不引入 RNG；
- stall RNG 消耗顺序仍等于 DES 事件顺序，seed 可复现；
- 新增字段不影响 `enable_ssd_gc=False` 路径。

## 6. 审计与可观测性

### 6.1 `SsdGcState.make_stats()` 新增

```text
gc_parameter_source: explicit | theory
theory_fill_ratio / theory_write_amplification
theory_effective_bandwidth_gbps / theory_gc_bandwidth_fraction
theory_copy_bandwidth_gbps / theory_pass_budget_bytes
theory_stall_base_ms / theory_degraded_ratio
gc_threshold_bytes（T 或回收债务）
observed_ssd_store_bytes（运行期累计主机写）
expected_gc_count:
  write_volume: floor(store_bytes / T)
  occupancy: usage_max >= high ? 1 + floor(store_bytes / B_gc) : 0
occupancy_usage_max / occupancy_usage_final
no_trigger_reason: store_volume_below_threshold |
  occupancy_below_high_watermark | trigger_mode_off | None
```

### 6.2 系统指标

- `multi_level_kv_cache_statistics.ssd_gc`：保持现有聚合（仅 count>0 时出现）；
- 新增 `multi_level_kv_cache_statistics.ssd_gc_audit`：theory 模式下
  输出（即使 GC 未触发也要输出，用于解释"为什么不触发"）。

### 6.3 trace

- `SSD_GC` span attrs 增加：`gc_parameter_source`、`usage_at_fire`、
  theory 推导中间量（fill/copy_bw/stall_base）；
- `SSDGcStartEvent/EndEvent` 的 event attrs 增加 `gc_parameter_source` 与
  `usage_at_fire`；
- 现有 r20-r24 校验不变。

## 7. 事件与接入点

- 无新事件类型；`GcPass` 增加 `usage_at_fire: Optional[float]`；
- scheduler 创建 `SsdGcState` 时注入
  `usage_fn = lambda: cache_domains[domain_id].usage(KVCacheTier.SSD)`；
- `plan_io` / `on_ssd_write_completed` / `on_gc_end` 为 occupancy 探测点。

## 8. 路径规划

### M4.1 配置 + 推导模块

- 配置字段与校验；`ssd_gc_theory.py` 纯函数 + 单测；
- 验收：推导公式与守恒断言单测通过；`explicit` 回归不变。

### M4.2 状态机：theory 覆盖层 + occupancy 触发

- `SsdGcState` 应用推导参数；occupancy 武装/再武装逻辑；
- 验收：单测覆盖三触发模式、armed 语义、链式与防御。

### M4.3 审计 + trace/metrics 接入

- `make_stats` 审计字段；metrics_store 透出 `ssd_gc_audit`；
- span/event attrs 扩展；
- 验收：trace check r20-r24 通过；审计字段端到端可见。

### M4.4 示例与端到端验证

- 示例脚本（theory + occupancy / write_volume 两种入口）；
- e2e 测试：theory 触发、审计、TTFT 影响（如可重叠）、回归；
- 验收：全部测试通过；Perfetto 可见 GC span；报告带 theory-only 标注。

## 9. 验证方案

### 9.1 单元测试

- 推导数学：WA/B_eff/copy_bw/B_gc/T/stall_base/r 各档数值；
- 守恒：`(WA-1)×T == B_gc`；occupancy `B_gc == (high-low)×capacity`；
- 敏感性单调：u↑ → WA↑ → T↓；c↑ → copy_bw↑ → stall↓；B_gc↑ → T↑、stall↑；
- occupancy 状态机：低占用不触发；跨水位首触发；pass 后未达债务不触发；
  达到债务且仍 ≥ 高水位再触发；usage 回调缺失不触发；
- 配置校验负例。

### 9.2 端到端

- theory + write_volume：小负载下按 `expected_gc_count` 触发，审计字段齐全；
- theory + occupancy：小容量缓存填满后触发，GC span 存在；
- 回归：`explicit` 与 `enable_ssd_gc=False` 输出不变；
- `python -m frontier.trace check` 通过（r20-r24）。

### 9.3 示例

- `examples/architecture/co-location/offline/dense_ssd_gc_theory_prefix_caching.sh`：
  SSD-only + theory + occupancy（小容量填满触发）与 theory + write_volume
  两种入口；
- 输出 metrics/trace，导出 Perfetto，报告 theory-only 审计。

## 10. 风险与开放问题

1. **u 的语义**：`gc_theory_fill_ratio` 是缓存区填充率假设；真实设备 u 随
   负载变化，v2 可改为仿真内生（方案 E）；
2. **occupancy 不反映物理空闲空间**：当前用逻辑占用代理，回收债务再武装
   是近似；如需更精确需 mini-FTL；
3. **短小负载无长尾效果**：theory 模式下 stall 与 B_gc/copy_bw 绑定，
   小容量/小负载天然小 stall；需要观察显著 TTFT 影响时应使用
   `periodic` 机制验证或大容量高填充场景，报告中必须区分；
4. **无实测标定**：所有输出保持 theory-only，禁止绝对尾值外推；
   获得实测后切换 `gc_parameter_source=explicit` 并替换参数即可。

## 11. 文件改动清单

新增：

```text
docs/roadmap/ssd-gc-theory-mode-design.md                 # 本文档
frontier/kv_cache_transfer/ssd_gc_theory.py               # 推导纯函数
tests/unit/test_ssd_gc_theory.py                          # 推导/状态机单测
tests/unit/test_ssd_gc_theory_e2e.py                      # 端到端
examples/architecture/co-location/offline/dense_ssd_gc_theory_prefix_caching.sh
```

修改：

```text
frontier/config/multi_level_cache_config.py               # 新字段 + 校验
frontier/kv_cache_transfer/ssd_gc_state.py                # theory 覆盖层 + occupancy
frontier/scheduler/replica_scheduler/vllm_v1_engine_replica_scheduler.py  # usage_fn
frontier/events/ssd_gc_events.py                          # event attrs
frontier/metrics/metrics_store.py                         # span attrs + audit 透出
docs/roadmap/ssd-gc-long-tail-latency-design.md           # 状态标注（实现后）
scripts/sweep_ssd_gc.py                                   # theory 档位支持（可选）
```

## 12. 参考

- `docs/roadmap/ssd-gc-long-tail-latency-design.md` §6.6/§6.7/§6.7.6；
- Dayan et al., Modelling and Managing SSD Write-amplification
  （arXiv 1504.00229）：`WA ≈ 1/(1-u)`；
- Hu et al. (SYSTOR'09)、Bux & Iliadis (IEEE'17)：写放大/trim 模型；
- FAST'17 TTFlash、FAST'21 Jiang et al.：GC 尾延迟量级；
- MQSim/SimpleSSD/EagleTree：未来离线标定来源（§6.6）。
