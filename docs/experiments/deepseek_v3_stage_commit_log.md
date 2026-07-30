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

## 已知测试债务

- 旧 Phase 4 below-hit 测试的短轨迹不能在当前 DP-aware 映射下稳定制造
  HBM 淘汰；新的 17-session 轨迹可以确定性覆盖该路径。
- 旧 Phase 2 的一个断言假定启用异步 store 后 TPOT 分解逐字节不变；当前
  指标语义会记录 store 相关分解，需要后续更新该旧断言。

这些问题没有阻塞本阶段机制验证，但下一阶段扩展正式实验矩阵前应更新旧
测试夹具和断言，使全量相关测试恢复通过。

## 下一步执行顺序

1. 修正两项旧测试债务并建立全量回归基线。
2. 在 GC 关闭时搜索系统饱和 QPS。
3. 以饱和 QPS 的 30%/50%/70%/85%/95%/110% 运行 Poisson 到达负载。
4. 对 GC 频率、GC 暂停烈度、输入长度、Prefix 复用率和随机种子做矩阵。
5. 对 SSD-A/SSD-B、GDS on/off、GC mitigation on/off、layer-wise on/off
   做因子分析。
6. 获得真实 SSD 数据后替换 low/base/high 假设参数并复跑正式矩阵。
