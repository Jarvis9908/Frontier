# SSD GC 长尾时延对在线长上下文推理服务的影响：实验设计方案

> 状态：定稿（对应 wayfinder effort `ssd-gc-longtail-online`，8/8 张决策票已解决）
> 日期：2026-08-05
> 结论级别：**机制与趋势级**——所有 `gc_*` 参数均为 theory-only，未用真实 SSD 实测标定；获得实测数据后可替换参数并升级为标定级结论。

## 0. 目的与依据

本文是后续实现与执行的唯一设计依据，汇总了 8 张决策票的结论：

| 决策票 | 核心结论 |
| --- | --- |
| 目标与成功判据 | SLO 分档与“不可用”判据 |
| 在线工作负载设计 | 长度/命中率/prefix 结构/到达过程/trace 规则 |
| 缓存层级与命中介质矩阵 | 三臂对照、容量与带宽、传输模式、GPU 命中 |
| GC 场景参数化 | mixture 模式与四档映射、频率锚定 |
| 指标与GPU气泡量化 | bubble 定义、指标字典、可视化 |
| 等待/重算决策策略 | 决策规则、v0–v3、评估指标 |
| 实验矩阵与预算 | 四阶段矩阵、预算红线、执行编排 |
| 报告与交付物结构 | 报告大纲、图表、trace 产物 |

## 1. 研究问题与成功判据

### 1.1 研究问题

- **Q1**：频繁 SSD GC 长尾时延是否会使整体在线推理服务从“个别请求劣化”演变为“整体不可用”？
- **Q2(a)**：降低极端时延幅度（100→10 ms）、降低极端概率（5e-4→1e-4）、两者同时优化，分别带来多少收益？
- **Q2(b)**：若 GC 已优化到不可再优化，推理框架能否通过等待/重算决策补回剩余损失？

### 1.2 机制假设

- **H1（掩盖余量假设）**：layerwise 下 GC 暴露量取决于“每层 load 时延 − 每层 compute 时延”的余量；prompt 越长、每层 KV 字节越大，余量越小，GC 越容易暴露。
- **H2（耦合假设）**：命中率同时影响 load 暴露（命中率低 → load 字节多）与 GC 频率（命中率低 → store 写量大 → write_volume 触发更频繁）；主矩阵用 periodic 解耦，write_volume 组显式呈现耦合。
- **H3（相变假设）**：存在 GC 频率拐点，超过后 SLO 违规率 / 吞吐 / 排队深度急剧恶化（“整体不可用”）。
- **H4（策略收益假设）**：等待/重算策略可补回部分损失；oracle（v1）给出上界，observable（v2）接近，layer-abort（v3）额外收益有限。

### 1.3 SLO 与不可用判据（2026-08-05 更新为相对口径）

| prompt 长度 | TTFT SLO（绝对参考档） |
| --- | ---: |
| 32K | ≤ 2 s |
| 128K | ≤ 4 s |
| 512K | ≤ 8 s |
| 1M | ≤ 12 s |

**主判据（相对口径，用户确认）**：请求 TTFT 超过**同配置无 GC 基线 run 的 p99 的 2 倍**即视为 SLO 违规；绝对档位仅作为参考列保留（预测器绝对时长与绝对档位不一致，见 §10.1）。

“整体不可用” = 满足其一：

1. 相对 SLO 违规率（p99 口径）> 10%，或 p95 违规率 > 5%；
2. 完成吞吐 < 同负载无 GC 基线 run 的 70%。

以上为基准档阈值，正式分析做灵敏度确认（违规率 5%/20%、吞吐 60%/80%）。

## 2. 仿真基线与系统配置

### 2.1 基线约束

- `co-location` + `vllm_v1` + `enable_prefix_caching=True` + `analytical` 多级缓存；
- 理论 roofline predictor（Ascend 950PR：BF16 500T / FP8 1P / FP4 2P；`compute_efficiency=0.35`、`bandwidth_efficiency=0.7`、`precision=fp8`）；
- `decode_cuda_graph_mode=none`；`enable_layerwise_load=True`、`load_pipeline_depth=2`（1/4 为可选敏感性）；
- 不启用 speculative decoding；`--cc_backend_config_type astra_sim_analytical`。

### 2.2 模型与集群（配平）

| 项 | DeepSeek-V4-Pro | Kimi-K3 |
| --- | --- | --- |
| 集群 | 8 机 × 8 卡 = 64 NPU | 16 机 × 8 卡 = 128 NPU |
| 并行 | TP8 × DP8，EP64 | TP8 × DP16，EP128 |
| 层数 | 61（C4/C128/SWA 混合） | 93（69 KDA + 24 Gated MLA） |
| KV 字节 | 584 B/token/层布局；≈40 KB/token 全层 | MLA 1024 B/token；KDA 状态 ≈222 MiB/请求 + 前缀边界状态 |
| cache domains | 8（session_hash） | 16（session_hash） |

### 2.3 三臂对照

| 臂 | 配置 | 作用 |
| --- | --- | --- |
| A. RPS-GC | RPS-only + rdma + layerwise + `enable_rps_gc`（四档场景） | 目标系统 |
| B. RPS-noGC | 同 A，GC 关闭 | 纯 GC 效应隔离；Q1/Q2 基线 |
| C. CPU-local | CPU-only（每域 1 TB，`rps=0`、`ssd=0`），无 GC | 部署替代对照 |

结论框架：**部署替代对比 + GC 效应分离对比**；报告显式列出三臂带宽/容量不对称表；可选灵敏度 run（RPS 共享前缀缩到 CPU 可容纳水平）用于剥离容量效应。

### 2.4 缓存参数

| 参数 | V4 | K3 |
| --- | ---: | ---: |
| RPS SSD 数 / server | 96 | 192 |
| 池读 / 写带宽 | 3840 / 1920 GB/s | 7680 / 3840 GB/s |
| L1 switch | 32768 Gbps | 65536 Gbps |
| 传输模式 | rdma 主，staged 对照 | 同左 |
| 节点 DDR（staged） | `gpu_to_cpu_bandwidth_gbps=256` | 按验收表校准 |
| CPU 容量 | 8 域 × 1 TB | 16 域 × 1 TB |
| GPU 命中 | 4K 系统提示词常驻 | 同左 |

### 2.5 约束与 guard

- RPS tier 仅 `co-location` + `vllm_v1` + prefix caching；`enable_rps_gc=True` 要求 `rps_ssds_per_server>0` 且 `enable_async_load=True`；
- CPU-only 对照组：`cpu_capacity_gb>0`、`rps_ssds_per_server=0`、`ssd_capacity_gb=0`；
- 大容量盘在短仿真中写不到物理阈值，GC 触发用显式参数锚定（`gc_trigger_write_gb` / `gc_interval_sec`）。

## 3. 在线工作负载

### 3.1 长度与命中率档位

- 长度：32K / 128K / 512K / 1M 离散四档；末尾 1 组混合长度校验 run。
- 命中率设计档位：0 / 50% / 80% / 95%；预算裁剪后宽扫描用 {0, 50, 95}，80% 为预算恢复项（仍属设计档位）。
- 介质可行性裁剪：
  - RPS：全档；
  - CPU-local：32K/128K 全档，512K/1M 取 {0, 50}；
  - GPU：4K 级小前缀高热度场景（独立臂），不参与命中率档位矩阵。

### 3.2 prefix 结构与 trace 生成

三级前缀：

1. 全局系统提示词 4K（所有请求共有，hash `S_i`）；
2. 文档前缀（同一文档组共有，hash `D_{doc,j}`，长度 = 命中率 × L − 4K）；
3. 请求独有后缀（hash `U_{req,j}`）。

文档热度 Zipf；每个文档组先冷后热（冷请求写缓存、热请求命中）。

trace 列：`arrived_at, num_prefill_tokens, num_decode_tokens, session_id, block_hash_ids`；`block_size=128`（1M → 7,813 块/行）；确定性 seed；新生成脚本 `scripts/generate_long_context_trace.py`。

### 3.3 到达与负载

- Poisson 基线；QPS 由“无 GC 标定 run”反推目标利用率 50 / 75 / 90%，标定后所有场景配对复用同一 trace / QPS；
- Gamma（CV≈2）突发到达敏感性；
- decode 长度固定 128（64–512 为可选敏感性）。

### 3.4 请求量与运行时长

| 长度 | 每 run 请求数 |
| --- | ---: |
| 32K / 128K | 500 |
| 512K | 200 |
| 1M | 50–100（Phase 0 smoke 后定） |

## 4. GC 建模与四档场景

### 4.1 mixture 模式（需新增的小扩展）

`gc_stall_mode="mixture"` + `gc_extreme_stall_ms`（M）+ `gc_extreme_probability`（p）：

- **概率口径**：单次 I/O（layer load 传输）以概率 p 遭遇极端 stall（对标 SSD p99.95 长尾）；GC pass 频率单独控制；
- **M 语义**：极端时总 stall 时长（含正常部分）；
- 每次 I/O 服务抽样：概率 1−p 走正常 structured stall，概率 p 取 M；
- 校验：`0 < p < 1`、`M > 0`；trace/指标沿用 `gc_stall_mode` 与 `gc_wait_ms` 归因，不新增事件类型。

### 4.2 四档映射

| 场景 | gc_extreme_stall_ms | gc_extreme_probability |
| --- | ---: | ---: |
| baseline | 100 | 5e-4 |
| 幅度优化 | 10 | 5e-4 |
| 概率优化 | 100 | 1e-4 |
| 整体优化 | 10 | 1e-4 |

四档共用同一 GC 频率。

### 4.3 频率锚定

- 主矩阵：`periodic`，每 run GC 次数 10 / 30 / 100；
- 真实性对照：`write_volume` 阈值 1 / 5 / 20 / 100 GB（GC 频率随 store 写量变化，与命中率耦合显式呈现）；
- 服务模型：`full_block` 主（长尾尖峰语义），`degraded_bandwidth` 可选敏感性；
- 多服务器：主配置 1 台存储服务器；敏感性 4 台 + 相位错开；GC seed = 42 + server_id（`gc_random_seed` 全局覆盖）。

## 5. 指标与分析

### 5.1 指标字典

| 指标 | 定义 | 来源 |
| --- | --- | --- |
| TTFT / TPOT p50/p95/p99 | 现有 | `system_metrics.json` |
| SLO 违规率 | 按 1.3 分档 SLO 统计 | `request_metrics.csv` 派生 |
| 完成吞吐 | 现有 | `system_metrics.json` |
| `gc_wait_ms`（load/store 分列） | 现有 | `request_metrics.csv` / REQUEST span |
| `exposed_load_ms` | 逐层 compute wait 求和 | trace 派生 |
| `bubble_rate` | exposed_load 合计 / (wall × replicas)；另报 ×ranks 的 NPU-seconds | trace 派生 |
| `gc_exposed_ms` | 直接归因 + 配对差值 | trace 派生 |
| I/O 队列深度 | 峰值（现有）+ p95/p99（trace 派生） | 现有 + 派生 |
| store 阻塞 | `gc_store_wait_ms`、blocked store 计数 | 现有 |

### 5.2 bubble 定义

`exposed_load_ms = Σ_i max(0, L_i − T_i)`：L_i 为第 i 层 KV 就绪时刻，T_i 为无 load 约束时计算到达第 i 层的时刻。从 `frontier_trace.jsonl`（TRANSFER span + 逐层 compute span，均带 `layer_id`）后处理派生，不改仿真。

### 5.3 GC 归因

- 直接归因：关键路径上 `gc_blocked=true` 的 `gc_wait_ms`；
- 配对差值：同 trace / seed 下 `exposed_load(GC on) − exposed_load(GC off)`。

### 5.4 恢复比例

`recovery = (wait_only − policy) / (wait_only − no_gc)`；同时报告 SLO 违规率、`bubble_rate`、吞吐。

### 5.5 可视化产物

- TTFT CDF（按场景分面）；SLO 违规率 vs GC 频率曲线（标出不可用阈值线）；
- 吞吐 / 队列深度 vs GC 频率；三臂与四档的 exposed_load / bubble_rate 对比；
- GC 归因瀑布图（TTFT 分解：prefill / masked load / exposed GC load / 排队）；
- 优化收益热图（四档 × 长度 × 命中率）；恢复比例条形图（v1/v2/v3）；
- per-server GC 热力图（时间 × server）；请求级时间线缩略图（compute / load / GC 甘特）；
- **每个场景抽样典型 run 的 Perfetto trace**（不只锚点 run），供人工观察。

## 6. 等待/重算策略

- 决策规则：`predicted_load_time > predicted_prefix_compute_time`（重算共享前缀所需 compute）→ 放弃加载、全量重算；否则等待；
- 重算语义：按无缓存命中处理（compute 用完整 `num_prefill_tokens`），KV 仍写回缓存；不做 checkpoint 部分重算；
- 版本：v0 wait-only（基线）→ v1 oracle 请求级（完美预知，上界）→ v2 observable 请求级（`gc_free_at` + 现有预测器）→ v3 layer-abort 层级别（敏感性，简化全量重算）；
- 主评估场景：整体优化档；baseline 档敏感性；
- 实现要点：vllm_v1 准入路径加策略钩子；向调度器暴露 `gc_free_at`；trace 标记 `load_policy=recompute`。

### 6.1 已实现（2026-08-05）

- 配置：`--vllm_v1_scheduler_config_load_policy {wait_only,recompute_oracle,recompute_observable,layer_abort}` + `--vllm_v1_scheduler_config_load_policy_margin`（默认 10.0）；
- v1/v2 准入决策已实现：预测 load = 无争用 layerwise 传输时间（`AnalyticalTierTransferPredictor` per-layer 调用）+ GC 预测（observable = 当前 `gc_free_at` 剩余；oracle = 额外加 mixture 期望极端 `p×M×层数`）；预测 compute = roofline 全量 prefill（fake batch 调 `predict_stage_execution_time`）；`predicted_load > margin × predicted_prefix_compute` 时清空命中块、按冷请求重算；
- trace：REQUEST span 新增 `load_policy`、`load_policy_predicted_load_ms`、`load_policy_predicted_prefix_compute_ms`；
- 修复 MoE layerwise 恢复路径同类 bug：`PrefillSyncEvent` 恢复时补 `stage_execution_time`（正常流程为 `schedule_time + attention_time`）；
- v3 layer-abort 已实现（RPS rdma 主路径）：load segment end 观测到 GC stall 后，若 `观测 stall + 剩余 load 预测 > margin × 重算共享前缀 compute`，中止剩余层、释放 GPU 分配并取消 plan，请求按冷请求重新准入；staged/SSD 分支暂回落等待（进入矩阵前如需补齐）。

### 6.2 校准限制与敏感性

- roofline compute 代理**低估**端到端 prefill 成本（忽略调度迭代开销；32-token V4 预测量级 0.1 ms，而端到端冷 prefill 约 338 ms）。因此默认 `load_policy_margin=10` 保守化决策；正式矩阵将 margin 作为敏感性扫描（1/10/100），并在分析中报告决策分布；
- 端到端验证（V4 验收 fixture，16 冷 + 8 命中，mixture M=1000 ms p≈1）：

| 策略 | 命中 TTFT p50 | RPS loads | 决策 |
| --- | ---: | ---: | --- |
| wait-only（上界） | 64.6 s | 488 | 等待 |
| v1 oracle | 198 ms | 0 | 全部重算 |
| v2 observable（5 s busy 窗口） | 198 ms | 0 | 全部重算 |
| v3 layer-abort | 1.34 s | 8 | 观测 stall 后中止 |

  恢复比例：v1 ≈ 99.8%，v3 ≈ 98.1%（已付第一层 stall 的代价）；决策与规则一致性断言通过。

## 7. 实验矩阵与预算

### 7.1 阶段划分（约 430 runs）

| 阶段 | 内容 | 规模 |
| --- | --- | ---: |
| Phase 0 | 机制与规模验证（RPS GC on/off、mixture sanity、1M smoke） | ~10 |
| Phase 1 | Q1 宽扫描（1 seed）+ 聚焦量化（3 seeds） | ~200 + ~60 |
| Phase 2 | Q2 四档对比（3 seeds） | ~66 |
| Phase 3 | 恢复策略（3 seeds） | ~78 |
| 补充 | GPU 命中独立臂 + 全层级 run（按票「缓存层级与命中介质矩阵」，每模型 10） | ~20 |

> 票「实验矩阵与预算」原始合计 ~410 不含 GPU 臂补充项；补充后约 430。预算红线不变，超限时 GPU 臂为最后裁剪项。

### 7.2 预算红线

- 串行等价 ≤ 48 CPU·小时；4 worker 并行，墙钟约 12–16 小时（Phase 0 实测后校准，见 11.2）；
- 裁剪顺序：① 1M 频率 30 档 → ② 512K/1M 的 50% 命中格 → ③ 聚焦 seed 3→2 → ④ 4 服务器敏感性 → ⑤ GPU 臂补充 run。

### 7.3 输出保留

- 全量 trace：Phase 0、聚焦量化、Phase 3 全部 + 宽扫描每格 1 个代表 run；
- 其余 run 只保留 `system_metrics.json` + `request_metrics.csv`；
- Perfetto：锚点 run 必导 + 每场景典型 run 抽样导出。

### 7.4 执行编排

- `scripts/experiment_ssd_gc_longtail.py`：矩阵定义 → run manifest CSV（每 run 完整参数）→ 4 worker 并行 → 汇总；
- `scripts/analyze_ssd_gc_longtail.py`：读 metrics + trace，输出指标表、CDF、SLO 曲线、热力图、时间线缩略图；
- 配对设计：同 trace / seed 跨臂复用；GC seed 与 workload seed 分离。

## 8. 交付物与报告

- 主报告：`docs/experiments/ssd_gc_longtail_online.md`（纯中文）；
- 产物根目录：`outputs/experiments/ssd_gc_longtail/`；
- 报告大纲：9 节 + 3 附录（见 8.1 与 8.2）；
- 图表清单：见 5.5；
- trace 调试产物：保留 run 的 `frontier_trace.jsonl` + `trace_checks.json`（R1–R26 全绿）；锚点 / 典型 run 的 `export/perfetto_trace.json`；配对 `frontier.trace diff`；SQLite query 示例。

### 8.1 报告大纲

1. 研究问题与假设；2. 方法与仿真配置；3. 机制验证（Phase 0）；4. Q1 结果；5. Q2 结果；6. 恢复策略结果；7. 敏感性；8. 结论与讨论；9. 复现指南。

附录 A：完整 run manifest 摘要；附录 B：指标定义表；附录 C：trace 调试产物说明与正确性 checklist。

### 8.2 正确性 checklist（附录 C）

1. TTFT 增量 ≈ `gc_wait`（确定性注入对照）；
2. trace check R1–R26 全绿（含 R25/R26 RPS 不变量）；
3. mixture 抽样统计：实测极端率 ≈ p、极端幅度 ≈ M；
4. 配对差值单调性与 GC 频率正相关；
5. rdma ≤ staged（同配置）；
6. 无 GC 时 RPS 与 CPU-local 的 load 掩盖率符合 `max(load, compute) + fill` 解析解。

## 9. 复现指南（草案）

```bash
# 环境
export PYTHONPATH=$PWD
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1

# 示例基线（RPS）
bash examples/architecture/co-location/offline/deepseek_v4_pro_ascend_rps.sh   # V4
bash examples/architecture/co-location/offline/kimi_k3_ascend_rps.sh            # K3

# trace 工具
python -m frontier.trace check <run_dir>
python -m frontier.trace export <run_dir> --format perfetto
python -m frontier.trace diff <gc_off_dir> <gc_on_dir>
python -m frontier.trace query <run_dir> "SELECT ..."

# 正式矩阵
python scripts/experiment_ssd_gc_longtail.py \
  --manifest outputs/experiments/ssd_gc_longtail/manifest.csv
python scripts/analyze_ssd_gc_longtail.py \
  --output-root outputs/experiments/ssd_gc_longtail
```

## 10. 风险与局限

1. **theory-only**：`gc_*` 参数未标定，结论为机制与趋势级；获得实测数据后替换参数升级为标定级；
2. **K3 参数**：`kv_lora_rank` 等字段待官方 config 最终确认；带宽效率 0.7 为假设；
3. **layerwise 均匀近似**：单层传输时延按 `total/num_layers` 均匀近似（V4 C4/C128 层字节差约 ±11%）；
4. **预算风险**：1M 档墙钟依赖 smoke 实测，超限按 7.2 裁剪；
5. **策略原型**：v2/v3 需要小规模新代码（`gc_free_at` 暴露、准入钩子、trace 标记）；
6. **并发编辑**：本地 tracker 允许多 session 并行编辑，冲突以 map 的 Decisions so far 为准。

### 10.1 执行期发现（2026-08-05，正式矩阵前必须解决）

1. **V4 稀疏注意力 O(n²) bug（已修复）**：`_predict_v4_attention_time` 把
   prefill 注意力写成 `prefill × prefill_seq`（T²），与设计公式
   `2·T·heads·head_dim·(window+topk)/TP`（线性）不符；128K roofline 因此高达
   4,778 s。已改为线性（128K ≈ 243 ms、1M ≈ 1.94 s），并新增线性缩放单测。
2. **真实 stage 预填仍约为 roofline 的 1000×（未解决，阻塞正式矩阵）**：
   **已澄清（2026-08-05）**：此前探针把 `cluster_type` 传成字符串导致跳过通
   信分支，属探针错误；用正确枚举后真实 batch 与预测器完全一致（16K chunk
   每层 block = 501.4554 ms，V4 128K 冷 prefill ≈ 244 s，1M ≈ 1,958 s；
   K3 16K chunk 每层 ≈ 166.5 ms，1M ≈ 991 s）。V4 稀疏注意力 O(n²) 修复仍然
   有效（1M roofline 从 3.5 天降到 ~2 s 量级，但真实服务时间由 MoE/通信主导）。
3. **绝对 SLO 与预测器绝对时长不一致**：V4 128K 冷 prefill 约 244 s、1M 约
   32 min，远超 4 s/12 s 绝对 SLO；需要改用相对 SLO（如相对无 GC 基线 p99
   的倍数）或按预测器时长重新校准绝对档位。
4. **DES 墙钟与矩阵预算不匹配（正式矩阵规模需重新决策）**：V4 每个 128K
   请求的 DES 墙钟约 65–80 s（per-layer MoE sync 事件链），150 请求/cell
   需要约 2–3 小时；376 cells 按实测墙钟估算约 208 CPU·小时，超出 48 h 红线
   4 倍以上。driver 已把每 cell 请求数降到 4–30 并启用预算裁剪，但完整矩阵
   仍不可行。候选方向：A. 接受裁剪后的子集（约 87 cells/48 h，以 32K/128K
   为主）；B. 提高预算（>100 h 多日运行）；C. 进一步压缩（每 cell 5–10 请求、
   减少 seed/长度档）；D. 优化 DES 速度（MoE per-layer sync 路径）后再跑。
5. **DES 速度优化（2026-08-05，D 方向已执行）**：cProfile 显示热点是
   503K 次 DecodeSync 事件 + 208 万次 logging 调用（日志机制占墙钟 ~60%）。
   矩阵运行加 `--log_level WARNING` 后，V4 单请求 128K 墙钟从 65–80 s 降到
   **28.6 s（~2.5×）**；剩余成本为逐层 MoE sync 事件链（共享域 idle lane
   已走 IDLE_COMPACT 零事件路径）。配合每 cell 请求数降到 4–30，376 cells
   估算约 86 CPU·小时，48 h 裁剪可容纳约 160 cells（4 worker 墙钟约 12 h）。
   方向评估：D 有效（非“不能提速”），按用户指示保留优化；矩阵采用
   “优化 + A 式裁剪子集”。验证 cell（V4 128K/50%，20 请求）TTFT p50 =
   236.6 s（与模型服务时间一致、无排队），相对 SLO 违规 0%，GC 18 次。

## 11. Phase 0 执行结果（2026-08-05）

### 11.1 机制验证（RPS GC 因果链 + mixture 端到端）

使用 `scripts/phase0_rps_gc_validation.py`（online + Llama-2-tiny dummy + RPS-only rdma + layerwise + prefix caching + eviction fixture，3 请求），三组配对 run：

| 场景 | req3 TTFT (ms) | 相对 off 增量 (ms) | gc_wait (ms) | trace check |
| --- | ---: | ---: | ---: | --- |
| rps_gc_off | 180.25 | — | 0 | R1–R26 全绿 |
| rps_gc_lognormal_ref（100 ms pass） | 280.25 | +100.00 | 100.06 | R1–R26 全绿 |
| rps_gc_mixture_det（M=100 ms，p≈1，2 层） | 310.56 | +130.31 | 200.06 | R1–R26 全绿 |

结论：

- mixture 的 per-I/O 极端 stall 端到端生效：`ssd_gc_extreme_io_count=2`、`ssd_gc_extreme_total_ms=200`，REQUEST span 的 `gc_wait_ms` 与逐传输归因一致（R23 通过）；
- 极端 stall 中 70 ms 被重叠的 layer compute 掩盖（TTFT 增量 130.31 < gc_wait 200.06），符合 `max(load, compute)` 掩盖模型；
- **修复 bug**：layerwise 恢复链在 batch 等 load 时，把 load 就绪时刻当作该层完成时刻发出 `PrefillLayerEndEvent`，丢掉一层 compute 时长并导致 compute span 重叠（R16/R17/R25 失败）。修复为 `ready_time + layer_execution_time`（`vllm_v1_engine_replica_scheduler._resume_layerwise_waiting_batches`），并更新/新增回归单测。

### 11.2 规模 smoke（1M tokens，冷请求，metrics-only）

| 模型 | 请求数 | 墙钟 (s) | run 目录 (MB) | 备注 |
| --- | ---: | ---: | ---: | --- |
| V4（61 层） | 30 | 269 | 4.5 | ~9 s/请求 |
| V4（61 层） | 50 + 全量 trace | >600（超时） | trace 1769 MB | trace check 无法在 10 min 内完成 |
| K3（93 层） | 20 | 516 | 3.1 | ~26 s/请求 |

预算重校准：

- **1M 档必须 metrics-only**（`--no-metrics_config_enable_structured_trace`）；trace 校验只在小长度（≤128K）与专门的 5–10 请求 1M 校验 run 上做；
- 1M 每 run 请求数：V4 建议 30–50（4.5–7.5 min），K3 建议 20–30（9–13 min）；512K/128K/32K 按比例下调预期；
- 长上下文必须 `--vllm_v1_scheduler_config_enable_chunked_prefill`（默认 False，长 prompt 会静默跳过准入）；
- 原 §7.2 裁剪顺序保持有效；1M 档在预算超限时优先按请求数减半执行。

### 11.3 新增基础设施

- `scripts/generate_long_context_trace.py`：32K–1M prefix 结构 trace 生成器（三级前缀 + Zipf 文档热度 + block_size=128）；
- `scripts/phase0_rps_gc_validation.py`：Phase 0 机制验证（off / lognormal 参照 / mixture 确定性三组配对 + 断言）；
- `scripts/phase0_scale_smoke.py`：1M 规模 smoke（V4/K3，可配 trace/GC/命中率/block 参数）；
- `scripts/phase0_policy_validation.py`：等待/重算策略端到端验证（V4 验收 fixture，wait-only / oracle / observable / layer-abort 四组）；
- `scripts/experiment_ssd_gc_longtail.py`：Phase 1–3 矩阵 driver（manifest CSV、trace 缓存、4 worker 并行、预算守卫、resume）；
- `scripts/analyze_ssd_gc_longtail.py`：矩阵分析（TTFT/TPOT 分位、SLO 违规率、GC/缓存统计、ECDF/SLO-vs-freq/恢复条形图）。

## 12. 最终实验结果（2026-08-06，383/392 cells）

### 12.1 执行修正（与第一批差异）

1. **HBM 单位 bug 修复**：`_memory_ms` 曾把 1600 GB/s 当 Gb/s（多除 8），
   所有 memory-bound 时间放大 8×；修复后 V4 128K prefll ≈ 39.8 s、1M ≈
   318.5 s、32K ≈ 9.95 s（实测 40.0/329.7/9.0 s 一致）。
2. **GPU 容量修正**：32K→512、128K→2048、512K→8192、1M→16384 blocks，
   强制 KV 溢出到 RPS（`rps_load_count` 从 0 变为 366–793）。
3. **vLLM-v1 重复准入 bug 修复**：请求在 batch 等 layerwise load 时被再次
   准入 → `on_cache_hit` 抛错；加入 `_scheduled`/running 守卫后修复。
4. **9 个 K3 cell 死锁（未解决）**：K3 32K h50（6）、128K staged（2）、
   hierarchy（1）在 MoE decode AF 管线确定性死锁（事件队列耗尽、非空调度
   状态）。属模拟器边界 bug，非本实验参数问题；覆盖率为 97.7%。

### 12.2 核心结果

**Q1：设计参数（p=5e-4、M=100 ms、freq 10/30/100，h95，相对 SLO 违规率 %）**

| 模型 | 32K | 128K | 512K | 1M |
| --- | ---: | ---: | ---: | ---: |
| V4 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| K3 | **11.1 / 11.1 / 0** | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

（freq 10/30/100；K3 32K 是设计参数下唯一出现违规的格子，且随极端事件数
波动。）write_volume 臂（V4 128K，GC 5–118 次）违规率 0%。

**Q2：四档对比（p2，128K/1M）**：TTFT p99 相对无 GC 基线比值全部 1.000，
极端事件 0——四档在 128K/1M 被 compute 完全掩盖，无可观测差异。

**Q3：策略（p3，128K/1M）**：wait_only / oracle / observable / layer_abort
完全一致（V4 128K ≈ 40.0 s、V4 1M ≈ 329.7 s、K3 128K ≈ 294.8 s、K3 1M ≈
1,593 s）——准入预测 load 恒小于 margin×compute，策略从不触发。

**敏感性（sens，M=1000 ms、freq 100、h95，极端事件已可观测）**

| 模型 | 长度 | p | TTFT p50 | p99 | 相对 SLO 违规% | 极端次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V4 | 32K | 0.05 | 9.0 s | 10.3 s | 0 | 35 |
| V4 | 32K | 0.50 | 38.4 s | 110.6 s | **75** | 405 |
| V4 | 128K | 0.50 | 40.0 s | 75.9 s | 0 | 189 |
| K3 | 32K | 0.05 | 76.3 s | 113.6 s | 11 | 22 |
| K3 | 32K | 0.50 | 146.2 s | 196.9 s | **69** | 245 |
| K3 | 128K | 0.50 | 316.7 s | 720.2 s | 0 | 193 |

（staged 与 rdma 结果一致；staged 无同配置 no-GC 基线，相对违规列未计。）

### 12.3 结论

1. **暴露边界在短 prompt**：GC 长尾（极端 stall 注入到 RPS load 路径）在
   32K 可造成显著 SLO 违规（V4 p=0.5 时 75%、K3 69%），在 128K 只推高尾部
   （V4 p99 41→76 s，约 1.9× 基线，未过 2× 阈值），在 1M 完全掩盖。
2. **设计参数（5e-4/100 ms）下整体不可用不发生**：唯一例外是 K3 32K 的
   11% 违规（样本 20，约 2 请求）。Q1 答案：在该包络内为“否”，除非极端
   概率/幅度显著高于设计值。
3. **四档优化与策略在该包络内无可观测收益**（Q2/Q3 均无差异），因为
   compute 掩盖 I/O 的本质约束；重算策略从不触发。
4. **机制有效性已由 sens 与 Phase 0 双重确认**：极端事件数量随 p 线性增长、
   32K 暴露符合 `max(load, compute)` 掩盖模型。

### 12.4 遗留与建议

- 9 个 K3 死锁 cell 待后续调试（MoE decode AF 管线）；修复后补跑即可。
- 若要观察四档在暴露区的差异，可把 p2 的 32K 点加入（当前 sens 已覆盖
  M/p 曲线）。
- 数值验收文档（`docs/roadmap/*numerical-acceptance*`）中的旧绝对时长需按
  HBM 修复同步更新。

## 附录 A：关键参数汇总

以示例脚本 env 变量为准（`examples/architecture/co-location/offline/deepseek_v4_pro_ascend_rps.sh`、`kimi_k3_ascend_rps.sh`、`dense_ssd_gc_theory_prefix_caching.sh`），正式矩阵经 `scripts/experiment_ssd_gc_longtail.py` 生成。新增参数：

- mixture：`gc_stall_mode="mixture"`、`gc_extreme_stall_ms`、`gc_extreme_probability`；
- 策略：`load_policy` 相关配置（v0/v1/v2/v3，原型阶段实现）。

## 附录 B：指标定义

见 5.1 指标字典与 5.2–5.4 公式；所有派生指标由 `scripts/analyze_ssd_gc_longtail.py` 从 `system_metrics.json`、`request_metrics.csv`、`frontier_trace.jsonl` 计算。

## 附录 C：正确性 checklist

见 8.2；执行时每个保留 trace 的 run 必须 `frontier.trace check` 全绿，机制验证阶段的因果链断言逐条写入 Phase 0 报告。

## 13. v2 设计：agent-GC 因果链重设计（2026-08-06 确认）

> 本章为 v2 设计，替代 v1 的 §3–§8 实验矩阵；v1 结果（§11–§12）保留作为对照与边界证据。
> 理论依据与一手来源见 `docs/research/ssd_gc_kv_cache_impact.md`。

### 13.1 动机与关键机制修正

- v1 结论：设计参数（p=5e-4、M=100 ms、h95）下 GC 无聚合影响，128K+ 被 compute 掩蔽；只有 32K 或极端参数可观察。
- **关键修正**：前缀命中请求的执行批次只算未缓存的新 token（`num_new_tokens = num_prefill_tokens − cached_tokens`），并非全量。实测同一 128K h95 cell：冷请求 TTFT≈41.3 s，warm 请求（cached=124,416）TTFT≈2.06 s、layerwise load 43 ms。因此 warm 请求每层计算从约 677 ms 降到约 32 ms，100 ms 的 GC stall 不再被掩蔽。
- 推论：agent 高命中长输入不是"掩蔽区间"，而是 GC **尾延迟/饱和区间**；v1 的"长上下文掩蔽"结论只对冷请求成立。
- 真实 SSD GC 是时间相关突发（FAST'21：阻塞 >100 ms、劣化持续约 60 s；池化/多租户放大），i.i.d. mixture 低估相关性，需 pass 模式对照。

### 13.2 研究问题与因果链主张

- **Q1**：agent 长输入短输出 + 高前缀命中场景下，SSD/RPS GC 长尾是否造成可观察的服务劣化（TTFT 尾延迟、队列传播），成立区间在哪里。
- **Q2**：优化 GC（降低极端幅度/概率、控制频率、多租户隔离）的收益与"劣化临界曲线"。
- 因果链：SSD GC → 读路径 tail spike → warm 请求 load stall 暴露 → TTFT 膨胀/排队传播 → 相对 goodput 下降；优化 GC → 尾部移除 → 收益可量化。

### 13.3 仿真基线与工作负载（已确认决策）

| 维度 | v2 设定 |
| --- | --- |
| 架构/缓存 | co-location + vllm_v1 + prefix caching；analytical 多级缓存 RPS-only、layerwise、async、rdma/staged 对照 |
| 模型 | V4（64 NPU）、K3（128 NPU），理论 roofline，`astra_sim_analytical`，`decode_cuda_graph_mode=none` |
| 输入长度 | 32K / 64K / 128K / 256K / 512K / 1M 六档 |
| 命中率 | 85% / 95% |
| 输出长度 | 256（TraceLab 中位数 252） |
| 到达过程 | Poisson；QPS 按无 GC 利用率 {50%, 75%, 90%} 标定后固定；另加突发到达（Gamma/工具间隙相位）敏感性 run |
| trace 结构 | 三级前缀 + 文档组先冷后热；冷约 15%（写缓存）、warm 约 85%（命中） |
| 每 run 请求量 | 32K/64K/128K=500；256K=300；512K=200；1M=50（V4）/30（K3），1M metrics-only |

### 13.4 GC 参数策略

- realistic 基准：`gc_stall_mode="mixture"`，p=5e-4、M=100 ms；另加 `lognormal_ref`/pass 模式对照（相关突发）。
- 强度扫描找临界曲线：p ∈ {5e-4, 1e-3, 1e-2, 1e-1} × M ∈ {100, 500, 1000} ms（聚焦长度档）。
- 频率机制：periodic {10, 30, 100} 解耦；`write_volume` 阈值 {1, 5, 20, 100 GB} 呈现"高命中 → store 少 → GC 频率低"耦合。
- 多租户：RPS 存储服务器 1 台 vs 4 台（共享池尾延迟）。
- 带宽锚点（不可更改）：SSD 理论峰值读 40 GB/s、写 20 GB/s；Phase 0 数值验收；聚焦区加 `bandwidth_efficiency` {0.5, 0.7, 0.9} 敏感性（峰值不变）。

### 13.5 主矩阵与种子策略

- 主矩阵：6 长度 × 2 命中率 × 3 利用率 × 2 模型 = **72 cells**，1 seed 宽扫。
- 聚焦区（h95 × 利用率 90% 与强度扫描临界点附近）：3 seeds。
- 1M 档 p99 不单独断言：跨 seed/跨 cell 合并样本或报告置信区间。
- 宽扫以 metrics-only 为主，保留 trace 的 run 按 v1 规则（≤128K + 专门 1M 校验 run）。

### 13.6 判定指标（替代任意绝对 SLO）

- 每请求配对 `ΔTTFT = TTFT(GC) − TTFT(no-GC)`（同 trace/seed/QPS），warm/cold 分层报告 p50/p90/p99。
- 暴露率：遭遇 ≥1 次未掩蔽 stall 的 warm 请求占比；附 `exposed_load_ms`/bubble rate。
- 尾比率 `p99(GC)/p99(no-GC)`：1.5×/2× 仅作敏感性判定线。
- 相对 goodput：在 no-GC 基线的 p99×1.5 阈值内完成的请求占比。
- 队列传播：高利用率下 p50 是否劣化（车队效应）。
- 绝对时长仅作参考列，不参与判定。

### 13.7 Phase 0 验证

1. 暴露公式单请求确定性注入：`exposed ≈ max(0, S − (α·C̄ − L_i))`。
2. 冷/热分层：warm TTFT ≈ (1−h)·L 计算 + h·L 加载；cold ≈ L 计算。
3. mixture 统计：实测极端事件数 ≈ p × I/O 次数。
4. pass 对照：同参数下 pass 模式应产生连续 I/O 阻塞，暴露强于 i.i.d. mixture。
5. 带宽锚点数值验收：load 时延 ≈ bytes / (40 GB/s × efficiency × 争用衰减)；池总量 = servers × 96 × 40 GB/s。

### 13.8 与 v1 的差异

| 维度 | v1 | v2 |
| --- | --- | --- |
| 长度档 | 4（32K/128K/512K/1M） | 6（+64K/256K） |
| 命中率 | {0, 50, 80, 95} | {85, 95}（agent 依据） |
| 输出 | 128 | 256 |
| QPS | 利用率 50/75/90 标定 | 同左，另加突发敏感性 |
| GC 参数 | 设计档 + 频率扫描 | realistic 基准 + p×M 强度扫描 + pass 对照 |
| 多租户 | 1 台服务器为主 | 1 vs 4 台 |
| 判定 | 相对 SLO（2× p99）为主 | 配对 ΔTTFT 分层 + 暴露率 + p99 比率 + goodput |
| 统计 | 全请求聚合 | warm/cold 分层，warm 为主 |
| 带宽 | 锚点 40/20 GB/s | 锚点不变 + efficiency 敏感性 |

### 13.9 对齐与遗留

- 命中省计算语义已对齐（调度器 `num_new_tokens` + 实测 warm/cold 数字）。
- EP/SP 通信低估：prefill 每层 +0.6%–3%、decode 每步 +0.5%–5%，不改变掩蔽方向；记录为已知局限。
- GC 相关突发：i.i.d. mixture 由 pass 模式对照覆盖。
- **死锁根因已定位并修复（2026-08-06）**：`vllm_v1` 准入路径中，`allocate_slots(register_pending_load=True)` 会把块加入 `kv_cache_manager._pending_load_hashes`；当所属请求/plan 提前结束而少数块的加载未完成时，这些 hash 永久处于 `HIT_PENDING`，后续 warm 请求每次准入都 `defer_load=True`（无 batch、无后续事件），事件队列耗尽即死锁。最小复现：V4 32K h95、6 请求、num_docs=4（K3 的 9 个死锁 cell 同因）。修复：新增 `_cleanup_orphaned_pending_loads()`（清理无存活 plan/请求的孤儿 pending 块）+ `Simulator._try_recover_empty_queue_scheduler_work()`（队列空但调度器非空时，有界注入调度事件并清理孤儿，100 轮上限防死循环）。修复后最小复现与 Phase 0 全部通过。
- 预算预估：约 200–250 runs（含 Phase 0 与敏感性），较 v1 约 430 runs 缩减约 40%。

### 13.10 执行与产物

- 复用 `scripts/experiment_ssd_gc_longtail.py` / `scripts/analyze_ssd_gc_longtail.py` 框架，新增 v2 manifest（含 6 长度、85/95 命中、利用率标定、强度扫描、pass 对照、服务器数、efficiency）与 warm/cold 分层分析。
- 产物目录：`outputs/experiments/ssd_gc_longtail_v2/`。
- 报告：v2 结果作为新章节追加到本文档，v1 保留为边界证据。

### 13.11 Phase 0 机制验证结果（2026-08-06，V4 32K h95，n=8）

复现 run：`outputs/experiments/ssd_gc_longtail_v2/phase0/`；决策日志证据见 `diag4_sched_decisions.jsonl`（请求 5 反复 `defer_load=true`、`pending_load_hashes=[4000043..45]`）。

| 检查项 | 结果 | 判定 |
| --- | --- | --- |
| 冷/热分层 | warm 服务 p50=206 ms，cold 服务 p50=4507 ms（≈4.6% ≈ 1−h） | 通过 |
| 暴露公式 | 确定性注入（p≈1，M=100 ms）：预测 ΔTTFT 5.92 s（α=1）/5.75 s（α=2），实测 p50=5.93 s | 通过 |
| mixture 统计 | 极端事件 11 次 vs 预期 p×I/O≈15.2（5 warm × 61 层 × 0.05） | 通过 |
| pass 对照 | lognormal（中位 100 ms）warm Δp99≈157 ms；mixture（M=1000 ms）Δp99≈42.3 s；两者参数未对齐，仅作机制展示 | 信息项 |
| 带宽锚点 | 有效池带宽 58.9 GB/s vs 锚点 40×0.7=28 GB/s（容差 0.2–3×） | 通过 |

四组 run（no_gc / mixture_det / mixture_prob / lognormal）全部 `ok`；`analyze_ssd_gc_longtail_v2.py` 在 phase0 manifest 上验证了 warm/cold 分层 ΔTTFT、暴露率、p99 比率与 goodput 输出。

### 13.12 执行修正（2026-08-06）

- **请求量下调（默认）**：实测 DES 墙钟（decode=256、WARNING）V4 32K≈30 s/req、128K≈42 s/req，K3 32K≈105 s/req、128K≈130 s/req；设计档 500 请求会导致主矩阵约 615 串行小时（不可行）。默认请求量改为 V4 40/40/30/20/10/5、K3 30/30/20/12/6/3（按长度 32K–1M）；`--requests-full` 可恢复设计档 500。预算裁剪后 v2_main 为 101 cells/48 h 串行（4 worker ≈ 12 h 墙钟）。
- **QPS 标定**：`scripts/calibrate_qps_v2.py` 以短 no-GC run 实测 busy 利用率（Σ服务时间/仿真时长），得到斜率后线性外推 {50,75,90}% 目标 QPS，并写入 `outputs/experiments/ssd_gc_longtail_v2/qps_file.json`（V4/K3 的 32K/128K 实测，其余长度按冷服务时长比例缩放继承）。
- **不可用优化说明**：`enable_monolithic_moe_stage_aggregation` 会跳过 layerwise 加载门控，改变 GC 暴露语义，矩阵运行**不启用**；速度优化需另立专项。

### 13.13 预期结果解析推导（2026-08-06，V4 h95 示例）

**模型输入（实测锚点）**：冷服务 S_cold（32K=9.66 s、128K=40.69 s、1M=330.32 s）；warm 每 token 计算约为冷服务的 0.43 倍（Phase 0 实测 206 ms vs 0.05×9.66 s）；每层计算 `C_i = 0.43×(1−h)×S_cold/N`（N=61）；有效池带宽 59 GB/s（Phase 0 实测）；每 warm 请求 load I/O 次数 = N（逐层传输）；GC 事件 λ_s = N×p；单次暴露 `Δ = max(0, M − C_i)`（Phase 0 验证 α=1 与实测吻合）。

**公式**：warm 基础 TTFT ≈ `0.43×(1−h)×S_cold + h×L×584×N/BW_eff`；每请求至少一次 stall 概率 `P(≥1) = 1−exp(−λ_s)`；直接期望增量 `E[ΔTTFT] ≈ λ_s×Δ`；p99 增量 ≈ `k99(λ_s)×Δ`（Poisson 分位）。利用率 u 的车队效应：M/D/1 平均队长 `Q = u²/(2(1−u))`（u=0.5→0.25、0.75→1.13、0.9→4.05），每个 stall 额外拖慢约 Q 个排队请求。

**预期结果（V4 h95，warm 请求）**：

| 长度 | warm 基础 TTFT | C_i | p=5e-4: P(≥1) | p=5e-4: p99 Δ | p=1e-2/M=100: p99 Δ | p=0.1/M=1000: p99 Δ | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32K | 0.23 s | 3.4 ms | 3.0% | +100 ms（+43%） | +300 ms（+130%） | +11 s（≈48×） | p=5e-4 弱可见，扫描强可见 |
| 64K | 0.37 s | 5.5 ms | 3.0% | +100 ms（+27%） | +300 ms（+81%） | +11 s（≈30×） | 同左 |
| 128K | 0.95 s | 14.3 ms | 3.0% | +100 ms（+10%） | +300 ms（+32%） | +11 s（≈12×） | p=5e-4 尾延迟，扫描明显 |
| 256K | 1.54 s | 22.9 ms | 3.0% | +100 ms（+6%） | +300 ms（+19%） | +11 s（≈7×） | 同左 |
| 512K | 3.84 s | 58.1 ms | 3.0% | +100 ms（+2.6%） | +300 ms（+8%） | +11 s（≈3.9×） | p=5e-4 基本不可见 |
| 1M | 7.70 s | 116 ms | 3.0% | +100 ms（+1.3%） | +300 ms（+4%） | +11 s（≈2.4×） | M=100 掩蔽；M≥500 才暴露 |

**样本量检验（关键）**：p=5e-4 时每 warm 请求 λ_s≈0.03；40 请求 run（≈35 warm）预期只有 **≈1 次 stall 事件**（K3 32K 26 warm×93×5e-4≈1.2 次）。因此 **1-seed 的 p=5e-4 基准 cell 的 p99 全是噪声**（0–2 事件），与 QPS 无关。要让真实长尾可测，需要在关键 cell 上 pooling ≥10 seeds（累计 10–30 事件），或依赖强度扫描（p≥1e-2 时每 run 事件数 ≥20）。

**结论**：
1. 标定后的绝对 QPS（32K≈0.3–0.5/s、128K≈0.06–0.1/s、1M≈0.003–0.013/s）不是"太低"——这是长上下文单引擎服务的固有量级（服务时间 0.2–8 s/请求），利用率标定本身正确。
2. 探测 GC 影响的真正瓶颈是**事件率×样本量**：realistic p=5e-4 需要 seed pooling；强度扫描（p≥1e-2）与 u=0.9 的 convoy 放大才是因果链的主证据。
3. 预期主线结论：p=5e-4/M=100 下 32K 只有弱尾效应、128K+ 基本不可见（与 v1 一致，属诚实边界）；从 (p,M)≈(1e-2,100)（32K/64K）到 (1e-1,1000)（512K/1M）出现可观察劣化，"临界曲线"成立。

### 13.14 扩展 GC 网格（2026-08-06 确认：p 扩至 1e-2/1e-1，M 扩至 1000 ms）

**主网格（`--phase v2_gc_grid`，88 cells / ≈49.8 h 串行 / ≈12.5 h 墙钟 @4 worker）**：

| 轴 | 取值 |
| --- | --- |
| 模型 | V4、K3 |
| 长度 | 32K / 64K / 128K / 256K / 512K / 1M |
| 命中率 | h95 全网格；h85 仅 32K/128K/256K（(1e-2, 1000) 组） |
| 利用率 | u90 全网格；u50/u75 仅 32K/128K（(1e-2, 1000) 组） |
| GC 网格 | (p,M) ∈ {(1e-2,100), (1e-2,500), (1e-2,1000), (1e-1,1000)} |
| 样本量 | V4 n=30/30/30/30/20/15；K3 n=30/30/20/15/10/8（按 32K–1M）；GC 与 no-GC twin 同 n 保证配对 |
| no-GC 基线 | 每 (model,length,h,u) 一个共享 twin（12 个 h95/u90 + h85/u 敏感性组） |

**realistic 边界（`--phase v2_boundary`，24 cells / ≈13.8 h 串行）**：p=5e-4/M=100，32K/128K × h95 × u90 × 3 seeds（GC+no-GC 配对），pooling 后累计约 6–12 个极端事件，作为"真实参数下无/弱影响"的边界证据。

**效率与可检测性（V4 h95，warm 请求，解析模型）**：

| (p,M) | 每 run 事件数（n=30） | 32K p99 比率 | 128K | 256K | 512K | 1M | 覆盖判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| (1e-2, 100) | ≈15 | 1.3× | 0.3× | 0.2× | 0.1× | 0.04× | 仅 ≤64K |
| (1e-2, 500) | ≈15 | 6.6× | 1.6× | 1.0× | 0.4× | 0.2× | ≤256K |
| (1e-2, 1000) | ≈15 | 13× | 3.2× | 1.9× | 0.8× | 0.4× | ≤256K 强、512K 边缘 |
| (1e-1, 1000) | ≈150 | 57× | 14× | 8.4× | 3.4× | 1.7× | 全域可见，1M 边缘 |

**效率要点**：
1. 样本量由"每 run ≥15 个极端事件"反推（p=1e-2→n≈30，p=1e-1→n≈15），避免在 p=1e-1 上浪费样本；
2. no-GC twin 按 (model,length,h,u) 共享，一个基线服务多个 GC 组合；
3. 总预算：网格 + 边界 ≈ 64 h 串行 ≈ 16 h 墙钟（4 worker），其余频率/服务器/带宽/突发臂按需追加；
4. 预期因果链："临界曲线"从 (1e-2,100)（短上下文）过渡到 (1e-1,1000)（1M），u90 的车队效应放大中位数。

### 13.15 gc_potim 四档优化对齐（待补跑，2026-08-07 记录）

`docs/gc_potim.md` 的四档场景（baseline 100ms/5e-4、幅度优化 10ms/5e-4、概率优化 100ms/1e-4、整体优化 10ms/1e-4）全部位于网格最小强度（p=1e-2）之下，且 baseline 已被 v2_boundary 实测为"掩蔽区"（p99 比率≈1.0、暴露率 0–4%）。推断：四档之间无可测差异、优化收益≈0。

**待补跑**：`--phase v2_opt_tiers`（36 个 GC-only cells：2 模型 × 2 长度 × 3 档 × 3 seeds，复用 v2_boundary 的 no-GC twin），预计 ≈12h 串行 / ≈1.5h @8 workers，作为"四档优化收益≈0"的实测证据。有空时执行，报告期纳入 §14。

### 13.16 首批执行结果（2026-08-07，128 runs 全部 ok）

- v2_gc_grid 60/60、v2_boundary 24/24、v2_gc_grid_sens 28/28、v2_u90_verify 16/16，0 死锁/失败（含 manifest 崩溃修复后补记与续跑）。
- 二阶 QPS 标定验证通过：实测利用率 u50≈50–54%、u75≈71–76%、u90≈82–89%。
- 因果链主证据（ΔTTFT，warm）：32K (1e-1,1000) Δp50≈31s、goodput 91.3%；1M 仅 (1e-1,1000) 可见（Δp50≈21s）；p=5e-4/M=100 边界无可见影响。
- **convoy 主张修正**：强 GC 下 Δp50 由每请求直接暴露主导（λ≈6 次/请求），u50→u90 未放大 Δp50；"u90 车队放大"在现样本量下证据不足（u90 基线高方差使 p50 配对不稳定，d99 稳定）。报告按此如实陈述。
- 产物：`outputs/experiments/ssd_gc_longtail_v2/report_v2_grid_boundary.md`、`summary_metrics_v2.csv`、`qps_file.json`（修正版）。
