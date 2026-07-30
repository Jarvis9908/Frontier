# DeepSeek-V3 SSD GC 实验阶段提交日志

记录日期：2026-07-30

分支：`feat/fine-grained-trace-phase-a`

## 提交批次

### 1. 目标硬件、模型与并行支持

- 提交：`0cdc38e feat(deepseek): add target NPU model and parallelism support`
- 内容：NPU/节点 SKU、8 节点拓扑、DeepSeek-V3 模型语义、共享专家与
  MoE 层识别、并行筛选脚本及筛选说明。
- 固定配置：PP=1；Attention TP=8、DP=8；MoE TP=1、EP=64。
- 验证：脚本 `py_compile` 通过；DeepSeek/硬件专项测试 10 项通过。

### 2. SSD GC、分盘并发与 TTFT 因果建模

- 提交：`e641035 feat(multi-tier): model striped SSD GC impact on TTFT`
- 内容：4 SSD 条带化、DP-local 盘组、逐盘串行 I/O 与 GC 状态、GDS/CPU
  路径、KV 精度配置、load barrier、layer-wise 单次掩盖和请求级 TTFT
  分解指标。
- 验证：多级缓存配置、Phase 3 GC、Phase 5 异步缓解共 48 项测试通过。

### 3. 可复现实验工具、负载与测试

- 提交：`a909215 test(experiment): add DeepSeek SSD GC experiment harness`
- 内容：校准/并发/GC-overlap 负载、端到端实验驱动、确定性微实验、结果
  分析器和专项回归测试。
- 验证：4 个脚本 `py_compile` 通过；DeepSeek 硬件、GC overlap 和多级
  缓存配置共 40 项测试通过。

### 4. 阶段总结与提交日志

- 提交：本文件所在的 `docs(experiment): record DeepSeek SSD GC stage results`
  提交。
- 内容：阶段边界、机制验证结果、适用范围、下一阶段实验矩阵和数据需求。

## 当前结论边界

当前结果证明仿真器中的因果机制可以工作：

```text
SSD GC -> KV load 排队 -> 排队无法被 layer-wise compute 掩盖 -> TTFT 长尾
```

30 秒 GC 窗口是为了确定性重叠而设置的故障注入，不是任何真实 SSD 的参数。
因此当前结果可用于检查机制、设计指标和选择实验矩阵，不能用于宣称 SSD-A
相对 SSD-B 的真实提升比例。

## 测试债务处理状态

- 旧 Phase 4 below-hit 测试已改用 17-session、8-DP、每 DP rank 64 blocks
  的确定性轨迹，重放请求会同时得到正的 cached tokens 和
  `ttft_kv_tier_load`。
- 旧 Phase 2 断言已按当前异步 store 语义更新：允许时间从
  `tpot_computation` 转移到 `tpot_kv_tier_store`，同时验证二者之和守恒且
  重复运行的请求指标保持确定性。

2026-07-30 复核时，DeepSeek 与 multi-tier 专项测试共 86 项全部通过。
Windows 最小环境中的全量 `tests/unit` 仍有与本实验无关的既有基线问题，
包括一个测试文件语法错误、两个缺少可选 `torch` 依赖的 profiling 测试，
以及 Bash/终端编码相关失败；正式全量基线应在 Linux 或发布 Docker 环境中
再次执行。

## 2026-07-30 确定性实验复跑

使用提交 `9fec7b8a4a6d05f6a570aff13167336a1161dcea` 对机制实验进行了复跑。
运行时工作树包含本轮尚未提交的测试与 provenance 改动，因此 manifest 中
如实记录 `git_dirty=true`。

复跑参数：

```text
trace=data/workloads/deepseek_v3_ssd_gc_overlap.csv
scenarios=a_native,b_native
seed=1
num_blocks=64
gc_trigger_scale=0.001
gc_mu_ms_override=30000
gc_sigma_override=0
```

复跑结果与本阶段记录表一致：SSD-A/SSD-B 的正常 raw load 分别为
1.799/5.782 ms；GC-on 重放请求的 blocked time 分别为 14.005/14.021 s；
layer-wise 只隐藏正常带宽时间，不隐藏 GC/media queue wait。

产物位于 `outputs/deepseek_v3_ssd_gc_overlap/`：

- `command_manifest.json`：输入哈希、运行环境、命令、完成状态及 16 个核心
  request/system metrics 文件的 SHA-256；
- `microexperiment.csv` 与 `microexperiment_metadata.json`；
- `e2e_forced_ab_summary.csv` 与对应 metadata sidecar；
- 8 个运行目录中的原始 `request_metrics.csv` 和 `system_metrics.json`。

复核结果为 8/8 E2E 运行完成、16/16 核心产物哈希匹配、microexperiment
8 行结果哈希匹配。所有结果继续标记为 `mechanism-only-uncalibrated`。

## 2026-07-30 no-GC 饱和 QPS pilot

新增 `scripts/deepseek_v3_no_gc_saturation.py`，提供以下能力：

- 生成聚合 Poisson 到达的多 session trace；
- 各 QPS 点使用 matched seed，同一组指数随机样本只按 QPS 缩放；
- 固定输入/输出长度与 Prefix reuse，只改变 offered QPS；
- 输出 achieved QPS、吞吐效率、drain time、等待时间和 TTFT/E2E 分位数；
- 用吞吐效率、增量吞吐斜率、TTFT 和等待膨胀中的至少两个信号判断拐点；
- 保存 trace、命令、输入与结果哈希，并支持跳过已完成点继续运行。

为了快速定位区间，首轮采用 16 requests、8 sessions、512-token prefill、
8-token decode、50% Prefix reuse、seed 1 和 SSD-A/GDS、GC-off。粗筛
0.5/1/2/4/8 QPS 后，再扫描 0.6/0.7/0.8/0.9/1.0 QPS。

细化结果：

| offered QPS | achieved QPS | efficiency | wait P95 | TTFT P95 |
|---:|---:|---:|---:|---:|
| 0.6 | 0.537 | 89.5% | 0.0 ms | 1147.0 ms |
| 0.7 | 0.601 | 85.9% | 0.0 ms | 1147.0 ms |
| 0.8 | 0.651 | 81.4% | 352.2 ms | 1499.2 ms |
| 0.9 | 0.708 | 78.6% | 806.7 ms | 1953.7 ms |
| 1.0 | 0.735 | 73.5% | 879.6 ms | 2026.6 ms |

当前判据把机制级饱和 bracket 定位为 0.7--0.8 QPS。该结果只用于选择
下一轮负载点；由于请求数较少、decode 长度为 8，且仍使用 dummy compute 与
analytical fabric，不能直接作为正式 32/64-token workload 的饱和 QPS。

产物位于：

- `outputs/deepseek_v3_no_gc_saturation_pilot/`：粗筛；
- `outputs/deepseek_v3_no_gc_saturation_refine/`：0.6--1.0 QPS 细化扫描。

## 原计划执行顺序（已由 2026-07-31 条目结案）

1. 修正两项旧测试债务并建立全量回归基线。
2. 在 GC 关闭时搜索系统饱和 QPS。
3. 以饱和 QPS 的 30%/50%/70%/85%/95%/110% 运行 Poisson 到达负载。
4. 对 GC 频率、GC 暂停烈度、输入长度、Prefix 复用率和随机种子做矩阵。
5. 对 SSD-A/SSD-B、GDS on/off、GC mitigation on/off、layer-wise on/off
   做因子分析。
6. 获得真实 SSD 数据后替换 low/base/high 假设参数并复跑正式矩阵。

## 2026-07-31 理论约束下的最终实验

- 修正语义：
  - 异步 store 的 GC write accounting 从 batch-end 移到 stage-2
    `KVTierStoreEndEvent`；
  - below-hit prefix 为每个加载 block 分配真实 HBM carry block。
- 补齐八组合正交设计：
  `media(A/B) × GDS(on/off) × GC-profile(A/B)`。
- 新增理论包络与 matched-seed factor analyzer。
- 产物：
  - `outputs/deepseek_v3_theoretical_envelope/`
  - `outputs/deepseek_v3_ssd_gc_factorial_final/`（32 runs，64 artifacts）
  - `outputs/deepseek_v3_ssd_gc_factorial_stress/`（48 runs，96 artifacts）
  - `outputs/deepseek_v3_ssd_gc_final/micro_gc_envelope.csv`
  - `outputs/deepseek_v3_no_gc_saturation_final_{a,b}/`
- 哈希复核：两组 factorial manifest 中全部 160 个 request/system
  artifact 均与记录 SHA-256 一致。
- 回归：全部 DeepSeek-V3 / multi-tier 相关测试 `94 passed`。
- 结论状态：`theory-only-conditional`。不能将 dummy compute、analytical
  fabric 或假设 GC 分布解释为目标硬件实测。
