# Ascend 950PR 8x8 数值端到端验收清单（V4，无真机）

> 对应设计文档 [deepseek-v3-ascend-950pr-simulation-design.md](./deepseek-v3-ascend-950pr-simulation-design.md)
> §5.4。执行入口：`bash scripts/run_numerical_acceptance.sh`。
> 当前无昇腾集群，验收全部在本地数值仿真层面完成；若未来获得真机，
> 可复用同一示例与清单做环境级复验与校准。

## 环境（仅本地数值仿真）

- [ ] Python 环境含 numpy/pandas/scipy/sklearn/plotly/fasteners/ddsketch；
      `PYTHONPATH` 指向仓库根
- [ ] `outputs/` 可写；仓库为只读挂载时可使用 `--tmpfs` 挂载 outputs/cache

## 执行

- [ ] `bash scripts/preflight_numerical_acceptance.sh` 通过
- [ ] 本地单进程运行 DSV3 64-NPU layerwise 示例（servers=8 x gpus_per_server=8）
- [ ] 运行结束 `exit 0`，无 release guard 报错

## 产物验证

- [ ] `python -m frontier.trace check <run_dir>` 全绿（online 模式下已验证无 r12/r15）
- [ ] `frontier.trace export --format perfetto` 成功，layer/domain lane 可辨识
- [ ] `system_metrics.json` 含 `multi_level_kv_cache_statistics.per_node`（8 条）、
      `ttft_statistics`、`tpot_statistics`、`system_architecture_info`
- [ ] `request_metrics.csv` 行数 = 请求数
- [ ] 连续两次运行 ttft/tpot 均值一致（确定性）
- [ ] 敏感性扫描：compute/bandwidth efficiency ±20%，`sensitivity.csv` 数值合理
- [ ] SSD+GDS 组合：`ssd_load_count > 0`、`gds_fallback_count == 0`（GDS 可用）；
      `GDS_SUPPORTED=false` 时 `gds_fallback_count > 0` 且 load 走 staged 两段
- [ ] GDS layerwise：load span 带 `layer_id`（0..60）与 `transport=gds`；
      `layerwise_layers_loaded == 8 × 61`
- [ ] 记录运行时长、内存峰值、输出规模到验收报告

## 未来真机校准（非硬性门槛）

- [ ] 若后续获得昇腾集群并可运行真实 DSV3 推理（昇腾 SGLang/vLLM），采集吞吐/时延与仿真对比，
      产出偏差分析并记录到验收报告，供后续调整 compute/bandwidth efficiency。
