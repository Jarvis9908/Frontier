# 多级 KV Cache — 阶段 0：配置骨架与 Guards（设计与验证）

> 规则：每个阶段先完成架构设计与验证设计，再开发；开发后回审视结构，再跑验证。

## 1. 阶段目标

阶段 0 不实现任何缓存逻辑，只把“功能的开关与约束”钉进配置体系：

1. 新增 `multi_level_cache_config` 多态配置（`none` = 关闭，默认；`analytical` = 启用）；
2. 新增 4 个 EventType 枚举（本阶段不创建事件类）；
3. 在 `SimulationConfig.__post_init__` 加 release guards，非法组合 fail fast；
4. 全程默认关闭，**现有行为零变化**。

## 2. 架构设计

### 2.1 配置体系（复用现有 poly-config 模式）

照搬 `kv_cache_transfer_config` 的模式：

- `frontier/types/multi_level_cache_type.py`：`MultiLevelCacheType(NONE=0, ANALYTICAL=1)`；
- `frontier/config/multi_level_cache_config.py`：
  - `BaseMultiLevelCacheConfig(BasePolyConfig)`；
  - `NoneMultiLevelCacheConfig`（默认，`get_type() == NONE`）；
  - `AnalyticalMultiLevelCacheConfig`（容量、驱逐、带宽/延迟、压缩参数）；
- `SimulationConfig.multi_level_cache_config` 字段，`default_factory=NoneMultiLevelCacheConfig`；
- flat CLI 自动生成：`--multi_level_cache_config_type none|analytical`、
  `--analytical_multi_level_cache_config_cpu_capacity_gb` 等。

容量 0 表示禁用该层。两层都为 0 属于“功能级非法配置”，在
`SimulationConfig._validate_multi_level_cache_config` 中报错，**不能在配置类
`__post_init__` 报错**——因为 `flat_dataclass` 重建配置时会实例化所有 poly 子类
（包括未选中的 analytical），默认 (0,0) 必须可构造。

### 2.2 Guards（`SimulationConfig._validate_multi_level_cache_config`）

在 `__post_init__` 中、`_validate_open_source_release_architecture_guard()` 之后调用：

```text
- 配置类型 == NONE            -> 直接返回（关闭）
- sys_arch != co-location     -> 报错（第一版仅 MONOLITHIC）
- replica_scheduler 非 vllm_v1 -> 报错
- enable_prefix_caching=False  -> 报错
```

cluster_type == DECODE 的 guard 放到阶段 2 接入时再加（本阶段只允许 co-location，
不存在 DECODE cluster）。

### 2.3 事件枚举

`EventType` 新增：

```text
KV_CACHE_LOAD_START = 26
KV_CACHE_LOAD_END = 27
KV_CACHE_STORE_START = 28
KV_CACHE_STORE_END = 29
```

只加枚举值，不建事件类（阶段 1/2）。`EventType` 无注册表，新增值不影响现有调度。

## 3. 代码改动清单

| 文件 | 改动 |
| --- | --- |
| `frontier/types/multi_level_cache_type.py`（新） | 类型枚举 |
| `frontier/types/__init__.py` | 导出枚举 |
| `frontier/config/multi_level_cache_config.py`（新） | 多态配置 + 参数校验 |
| `frontier/config/config.py` | 导入、SimulationConfig 字段、guard 方法 |
| `frontier/types/event_type.py` | 4 个新事件值 |
| `tests/unit/test_multi_level_cache_config.py`（新） | 配置与 guard 测试 |

## 4. 验证设计

### 4.1 单元测试

- 默认 `MultiLevelCacheType.NONE`，`NoneMultiLevelCacheConfig.get_type()` 正确；
- `AnalyticalMultiLevelCacheConfig`：两层容量都为 0 报错；非法带宽/延迟/压缩比/`store_threshold` 报错；
- guard 各分支：
  - 关闭（NONE）时任何配置组合都不报错；
  - 启用 + 非 co-location 报错；
- 启用 + 非 vllm_v1 scheduler 报错；
- 启用 + `enable_prefix_caching=False` 报错；
- 启用 + CPU/SSD 容量都为 0 报错；
- 启用 + co-location + vllm_v1 + prefix caching + 容量 > 0 → 通过。

### 4.2 回归

- `pytest tests/unit/test_prefix_cache_cluster_validation.py tests/unit/test_kv_transfer_completion_contract.py -q`
- `pytest tests/unit/test_multi_level_cache_config.py -q`
- 相关 trace 测试：`pytest tests/unit/test_trace_structured_run.py -q`（如环境允许）。

### 4.3 通过标准

1. 全部测试通过；
2. `SimulationConfig` 默认构造/CLI 解析不报错（默认 none）；
3. `--multi_level_cache_config_type analytical` + 非法组合被 fail fast 拒绝。

## 5. 验证结果（2026-08-02）

### 5.1 实现中的结构审视发现

- **发现**：`flat_dataclass.reconstruct_original_dataclass()` 会实例化 poly 配置的**所有子类**
  （包括未选中的 `AnalyticalMultiLevelCacheConfig`），因此配置类 `__post_init__` 不能对
  “两层容量都为 0”报错（默认构造会被 CLI 解析触发）。
- **修正**：容量校验移到 `SimulationConfig._validate_multi_level_cache_config`（功能级 guard），
  配置类只做字段级合法性校验；文档第 2.1 节已同步。
- 另一个小修正：`compression_ratio` 语义为“1.0 = 不压缩”，校验改为 `>= 1.0`。

### 5.2 测试结果

```text
pytest tests/unit/test_multi_level_cache_config.py \
      tests/unit/test_prefix_cache_cluster_validation.py \
      tests/unit/test_kv_transfer_completion_contract.py \
      tests/unit/test_trace_structured_run.py \
      tests/unit/test_trace_check.py \
      tests/unit/test_trace_diff.py \
      tests/unit/test_pdd_public_surface_docs.py \
      tests/unit/test_pd_transfer_types_and_configs.py -q
-> 83 passed
```

CLI 冒烟：

```text
python -m frontier.main --help
-> 出现 --multi_level_cache_config_type 与 --analytical_multi_level_cache_config_* 全部参数

python -m frontier.main --multi_level_cache_config_type analytical \
  --replica_scheduler_config_type sarathi
-> ValueError: requires replica_scheduler_config_type=vllm_v1（fail fast）

python -m frontier.main --multi_level_cache_config_type analytical \
  --replica_scheduler_config_type vllm_v1
-> ValueError: requires enable_prefix_caching=True（fail fast）
```

基线对比：全量 `tests/unit` 中与本功能无关的失败（torch 未安装、缺失
`tests/debug/e2e-level/...` 脚本、`frontier.config_optimizer` 模块缺失、GBK 解码等）
在 stash 掉本阶段改动后的基线上同样存在/挂起，确认非本阶段引入。

### 5.3 结论

阶段 0 验收通过：

- 默认关闭，现有行为零变化；
- 配置 surface 与 guards 全部生效并 fail fast；
- 4 个 EventType 枚举就位；
- 全部相关回归通过。

下一阶段：阶段 1（CPU-only 写穿 + 同步近似）的架构设计与验证设计。
