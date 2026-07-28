# Layerwise Overlap Efficiency Factor

Layerwise load 的解析流水线公式增加可配置的重叠效率因子，允许建模非完美重叠场景。

## 决策

- 新增 ``layerwise_overlap_efficiency`` 配置（`MultiTierStorageConfig`，默认 1.0，范围 0.0~1.0）
- 公式改为：``effective = max(per_layer_load, total_load - efficiency * (L-1) * min(per_layer_load, per_layer_compute))``
- ``efficiency = 1.0`` = 完美流水线（与旧行为一致），``efficiency = 0.0`` = 无重叠（等价纯带宽延迟）
- Store 方向不建模 layerwise（与 LMCache `use_layerwise=False` 默认行为一致）
- 标记为可改进：未来可用 LMCache 实测数据校准默认值

## Consequences

- 后端兼容：默认 1.0 保持与旧公式数值一致
- 敏感度分析：可 sweep efficiency 参数评估流水线效率对 TTFT 的敏感度
