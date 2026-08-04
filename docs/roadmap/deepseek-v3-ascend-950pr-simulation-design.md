# DeepSeek-V3 × Ascend 950PR 多机仿真总体设计（多级 KV Cache + Layerwise Load）

> 状态：设计评审中（需求已确认，尚未开始实现）
> 目标版本：`pre-release-v0.2` 之后的增强
> 关联文档：[multi-level-kv-cache-design.md](./multi-level-kv-cache-design.md)、
> [multi-level-kv-cache-phase3c.md](./multi-level-kv-cache-phase3c.md)、
> [layerwise-kv-load-design.md](./layerwise-kv-load-design.md)、
> [trace-debug-visibility-plan.md](./trace-debug-visibility-plan.md)

## 1. 目标

在 Frontier 中支持 **DeepSeek-V3（DSV3）** 模型的**单引擎多机多卡（8 机 × 8 卡，共 64 NPU）**
仿真，运行在 **co-location** 架构上，并叠加：

1. **理论数值执行时间建模**：不依赖真实 GPU profiling 数据，基于昇腾 950PR 的
   理论规格（峰值算力、HBM 带宽、计算效率、带宽效率）按 roofline 公式计算算子耗时；
2. **多级 KV cache（CPU/SSD）**：每机本地一个 cache domain，域间不可见（无跨机 remote tier）；
3. **Layerwise KV 异步 load**：低层级 KV 按 transformer 层流水线加载，与 prefill 计算重叠。
4. **完整验证设计**：配置/建模单测 → 集成仿真 → 多机场景 → 真机端到端的分层验证体系；
5. **数值端到端验收**：无真机集群，全部验收在本地数值仿真层面完成（64 NPU 拓扑、
   多级缓存、layerwise、确定性、敏感性扫描），并产出验收报告。

## 2. 需求基线（已确认）

| 编号 | 需求 | 确认内容 |
| --- | --- | --- |
| R1 | 模型 | DeepSeek-V3：256 routed experts、top-8、1 shared expert、前 3 层 dense（`first_k_dense_replace=3`）、MLA、官方 FP8 权重 |
| R2 | 设备 | 昇腾 950PR：HBM 128 GB、1.6 TB/s（公开口径）；FP8 = 1 PFLOPS；BF16/FP16 = 500 TFLOPS（推算值）；互联 2 TB/s（灵衢） |
| R3 | 计算效率 | 计算侧有效算力 = 峰值 × 0.35（`compute_efficiency=0.35`） |
| R4 | 带宽效率 | 带宽侧独立系数，默认 `bandwidth_efficiency=0.8`（与多级缓存默认一致，可配） |
| R5 | 精度 | 主精度 FP8（权重 W8A8、MoE GEMM FP8）；attention 用 BF16；KV cache 默认 BF16（FP8 仅作可选对照） |
| R6 | 并行架构 | 单引擎跨机：`num_replicas=1`、`world=64`、PP=1、ATTN_TP=8、ATTN_DP=8、MOE_TP=1、MOE_EP=64（本地 4 experts/NPU） |
| R7 | 通信后端 | `astra_sim_analytical`（8 servers × 8 GPUs，机间 2 TB/s 起点，可校准） |
| R8 | 多级缓存 | 每机一个 cache domain（`cache_domains_per_replica=8` + `session_hash`）；CPU/SSD 仅本地；无跨机 remote tier |
| R9 | Layerwise | `enable_layerwise_load=True`，load 与 prefill 按层流水线重叠 |
| R10 | 约束 | 仅 co-location + `vllm_v1` + `enable_prefix_caching=True` + analytical 多级缓存后端 |
| R11 | 不做 | MTP / spec decode、PDD / 并行集群、跨域 remote tier、grouped top-k 精确建模、FP4 |
| R12 | 验证 | `frontier.trace check/export` 通过；per-node / per-layer 指标；TTFT 分解 |
| R13 | 验证设计 | 分层验证体系：配置/建模单测 → 集成仿真 → 多机场景 → 真机端到端验收（见 §5） |
| R14 | 数值验收 | 本地单机完成 64-NPU 端到端验收（拓扑/缓存/layerwise/确定性/敏感性），不依赖真机（见 §5.4） |

## 3. 现状与差距（已核实）

### 3.1 已具备

- **多级 KV cache**：CPU/SSD 分级、写穿透、有序查找、带宽争用账本、异步 load、SSD GC、GDS 已实现；
- **Layerwise load**：M0–M6 已落地（`LayerwiseLoadPlan`、逐层 load 事件、MoE 逐层门控、per-layer trace span）；
- **Cache domain**：`cache_domains_per_replica` / `cache_domain_assignment`（replica / session_hash / round_robin）
  已实现并验收（phase3c：DP 多机与单引擎跨机两个场景）；
- **并行字段**：PP / ATTN_TP / ATTN_DP / MOE_TP / MOE_EP / total_expert_num / router_topk / local_expert_num 齐备；
- **MLA 绑定**：`deepseek-v3.json` 已能实例化，attention 绑定为 `latent_mla_attention/mla`；
- **MoE 运行框架**：grouped GEMM、routing 模拟、EP allreduce/alltoall、共享专家算子、MoE 逐层事件；
- **量化接口**：`QuantizationConfig` 已解析 block-wise FP8；KV transfer 已有量化精度字节数接口。

### 3.2 关键差距

1. **DSV3 未被识别为 MoE**：`model_config.py` 用 `num_experts` 判 MoE，DSV3 的 HF 配置用
   `n_routed_experts`，当前加载结果是 `is_moe=False`（已验证），MoE / 共享专家 / top-8 全部丢失；
   profiling 侧 `profiling/common/model_config.py` 同样只认 `num_experts`；
2. **缺少 `deepseek_v3` 架构 profile**：注册表只有 step3_text / step2_mini / generic，
   DSV3 回落到 generic，无共享专家算子、无 MLA shape log、EP 默认 allgather 而非 alltoall；
3. **理论执行时间预测器不存在**：现有 predictor 依赖 profiling CSV 训练模型，或 dummy 固定时间；
4. **设备 SKU 字段不足**：`BaseDeviceSKUConfig` 只有 `fp16_tflops` / `total_memory_gb`，
   无 FP8 算力、HBM 带宽、效率系数；
5. **FP8 显存口径缺失**：`MemoryPlanner._get_parameter_memory_per_device()` 恒按 2 bytes/param 计算，
   FP8 权重会高估一倍；KV cache memory planner 同样硬编码 2 bytes/元素；
6. **默认 analytical CC 后端不区分机内/机间**：多机通信用 `astra_sim_analytical` 解决（已确认）；
7. **示例缺失**：phase3c 承诺的 `multinode_multilevel.sh` 不存在；无 DSV3 / MoE layerwise 示例。

## 4. 总体架构设计

```text
┌──────────────────────────────────────────────────────────────────┐
│ 应用层：示例脚本 + 多 session 前缀缓存 trace fixture                 │
├──────────────────────────────────────────────────────────────────┤
│ 验证层：frontier.trace check/export · per_node/per_layer 指标 · TTFT │
├──────────────────────────────────────────────────────────────────┤
│ 调度层：vllm_v1 replica scheduler（prefix caching + chunked prefill）│
│   └─ 多级缓存：8 cache domain（每机一域） + LayerwiseLoadPlan 门控    │
├──────────────────────────────────────────────────────────────────┤
│ 并行层：单引擎跨机 64 NPU（PP1 × ATTN_TP8 × ATTN_DP8）              │
│   MoE 域 = ATTN_TP×ATTN_DP = MOE_TP×MOE_EP = 64（vLLM EP 语义）     │
│   └─ CC：astra_sim_analytical（8 servers × 8 GPUs，灵衢 2TB/s）     │
├──────────────────────────────────────────────────────────────────┤
│ 建模层：TheoreticalExecutionTimePredictor（roofline）               │
│   time = max(FLOPs/(peak×compute_eff), bytes/(BW×bw_eff))          │
│   └─ 设备：Ascend 950PR SKU（128GB / 1.6TB/s / FP8 1P / BF16 500T）│
├──────────────────────────────────────────────────────────────────┤
│ 模型层：DSV3 解析修复 + deepseek_v3 架构 profile（MoE/MLA/FP8/EP）  │
└──────────────────────────────────────────────────────────────────┘
```

### 4.1 模型语义层

#### 4.1.1 HF 配置解析修复（`frontier/config/model_config.py`）

在 `_create_from_hf_json` 的 MoE 检测与字段映射中增加 DSV3 兼容：

| HF 字段 | 映射到 Frontier 字段 | 说明 |
| --- | --- | --- |
| `n_routed_experts` (256) | `num_experts` | 判 MoE 的主字段 |
| `num_experts_per_tok` (8) | `num_experts_per_tok` | 已有映射 |
| `moe_intermediate_size` (2048) | `mlp_hidden_dim` | 已有映射（MoE 分支） |
| `n_shared_experts` (1) | `share_expert_dim = moe_intermediate_size × n_shared_experts` | 与 vLLM `DeepseekV2MLP` 的 shared expert 中间维一致（=2048） |
| `first_k_dense_replace` (3) | `moe_layers_enum = "3,4,...,60"` | 前 3 层 dense，其余 58 层 MoE |
| `moe_layer_freq` (1) | 校验 | 确认无隔层 MoE |

同步修改 `frontier/profiling/common/model_config.py`（同一套解析逻辑）。

#### 4.1.2 新增 `deepseek_v3` 架构 profile（`frontier/model_architectures.py`）

注册新的 `ModelArchitectureProfile`：

- `profile_id = "deepseek_v3"`，match：`model_type == "deepseek_v3"`；
- `attention_shape_log_kind = "mla"`，并要求 attention family 为 `latent_mla_attention`；
- `expert_parallel_collective = ALLTOALL`（EP dispatch/combine 语义）；
- `always_supports_share_expert = True`，`counts_share_expert_param_memory = True`；
- 共享专家按 vLLM 语义为**每个 EP rank 全量复制**（无额外 TP allreduce 算子；待实现时用单测确认）；
- `fused_add_norm` 已允许（`FUSED_ADD_NORM_MODEL_TYPE_ALLOWLIST` 已含 `deepseek_v3`）；
- 预留 `moe_tensor_parallel_allgather_op` 等字段按实际算子集决定。

### 4.2 设备与理论建模层

#### 4.2.1 Ascend 950PR 设备 SKU

扩展 `BaseDeviceSKUConfig` 并新增注册：

```python
@dataclass
class BaseDeviceSKUConfig(BaseFixedConfig):
    fp16_tflops: int
    total_memory_gb: int
    # 新增：
    fp8_tflops: int = 0            # 无原生 FP8 的旧 SKU 保持 0
    hbm_bandwidth_gbps: float = 0.0

@dataclass
class Ascend950PRDeviceSKUConfig(BaseDeviceSKUConfig):
    fp16_tflops: int = 500         # 推算值（公开仅 FP8=1P）
    fp8_tflops: int = 1000
    total_memory_gb: int = 128
    hbm_bandwidth_gbps: float = 1600.0   # 1.6 TB/s
```

新增节点 SKU `ASCEND_950PR_LINGQU`（`num_devices_per_node=8`），供机内/机间布局解析使用。

#### 4.2.2 TheoreticalExecutionTimePredictor（roofline）

新增 `ExecutionTimePredictorType.THEORETICAL` + 配置类 + 注册项。

**核心公式**（每算子独立计算后组装进现有 `ExecutionTime` / `AttentionTime` / `MoETime`）：

```text
t_compute = FLOPs / (peak_tflops × compute_efficiency × 1e12) * 1e3   # ms
t_memory  = bytes / (bandwidth_gbps × bandwidth_efficiency / 8 / 1e9) * 1e3  # ms
t_op      = max(t_compute, t_memory)
```

**算子 FLOPs / bytes 口径**（关键项）：

| 算子类 | 计算项（FLOPs ≈ 2×M×N×K） | 带宽项 |
| --- | --- | --- |
| dense 线性/投影（attention qkv/o、gate、shared expert） | 按 TP 分片后每 rank 的 M/N/K | 参数 + 激活读写 |
| MoE grouped GEMM（up/down） | 按 routing 模拟得到每专家 token 数，逐专家 GEMM 求和，按 EP 分片 | 激活/参数 |
| MoE gating / routing | 小 GEMM + topk，计入 gating 算子 | — |
| MLA prefill/decode kernel | 可忽略或并入 | `tokens × kv_lora_rank(+rope) × seqlen` 等按 family 布局 |
| KV cache save / load | — | 每层每块字节 × 层数（走现有 transfer predictor） |
| EP alltoall（dispatch/combine） | — | 数据量走 CC 后端（astra_sim_analytical） |

**精度选择**：

- FP8 路径：GEMM 用 `fp8_tflops=1000`，权重/激活 1 byte；
- BF16 对照路径：GEMM 用 `fp16_tflops=500`，权重/激活 2 bytes；
- KV cache 默认 BF16（2 bytes），FP8 对照为可选配置（1 byte）。

**显存口径修正**：

- `MemoryPlanner._get_parameter_memory_per_device()`：按模型量化精度（FP8=1 byte、BF16=2 bytes）折算；
- KV cache 块字节：引入与 KV transfer 一致的量化精度（现有 `get_quantization_manager()` 的
  `kv_cache_transfer` precision 或新增显式 `kv_cache_dtype` 字段），memory planner 不再硬编码 2 bytes。

### 4.3 并行与部署层（单引擎跨机）

#### 4.3.1 并行拓扑（对应 vLLM `EP = TP × DP` 语义）

```text
num_replicas = 1
world_size   = PP × ATTN_TP × ATTN_DP = 1 × 8 × 8 = 64
共享域 MoE 不变式：ATTN_TP × ATTN_DP == MOE_TP × MOE_EP
                => MOE_TP = 1, MOE_EP = 64
local_expert_num = 256 / 64 = 4 experts per NPU
```

含义（与 vLLM 文档一致）：

- attention 在 8 个 DP group 内各做 TP8，每个 DP group 独立 KV cache（≈每节点本地）；
- MoE 专家层跨全部 64 rank 分片（EP64），dispatch/combine 走 alltoall；
- 校验项：`total_expert_num % moe_expert_parallel_size == 0`（256 % 64 == 0 ✓）；
  `num_layers % num_pipeline_stages == 0`（61 % 1 == 0 ✓，PP 固定 1）。

**MLA 的 TP 语义（已对照 vLLM 代码确认）**：MLA 支持 TP 分片，vLLM 生产实现为
"**头分片 + latent 全量复制**"：

- 注意力头按 TP 分片：`num_local_heads = num_heads / tp_size`（128/8=16），
  约束 `num_heads % tp_size == 0`（128 % 8 == 0 ✓）；
- latent KV（`kv_lora_rank + qk_rope_head_dim = 576`）**不按 TP 分片**，每个 TP rank
  **全量复制**：`kv_a_proj` 以 `disable_tp=True` 构建（复制语义），KV cache spec 为
  `num_kv_heads=1, head_size=576`；
- `kv_b_proj` 按头分片（ColumnParallel），`o_proj` 按输出分片并做 TP allreduce；
- 即每个 TP rank 的 KV 显存 = 576 元素 × dtype 字节 × token 数 × 层数
  （DSV3 BF16 下 ≈ 1152 B/token/layer）；Frontier 的 MLA family 布局
  （`num_kv_heads=1`、`head_size=576`）与 vLLM 口径一致，TP8 场景可直接复用。

#### 4.3.2 CC 后端

- 使用 `astra_sim_analytical`；集群布局由运行时从 `node_config.num_devices_per_node=8` 与
  `cluster_total_devices=64` 解析为 `servers=8, gpus_per_server=8`；
- 机间带宽起点 2 TB/s（灵衢），机内带宽可配更高（作为校准旋钮）；
- `analytical` 后端保持现状（默认仍用于单机示例）。

### 4.4 多级 KV Cache 与 Layerwise 层

配置口径（均已有实现，DSV3 场景参数化）：

```text
multi_level_cache_config_type = analytical
cache_domains_per_replica     = 8      # 8 机，每机一域
cache_domain_assignment       = session_hash   # 需要 workload 提供 session_id
enable_async_load             = True
enable_layerwise_load         = True
load_pipeline_depth           = 2      # LMCache 双缓冲等价
load_compute_interference_factor = 0.0 # 可调
bandwidth_efficiency          = 0.8    # 已确认
ssd_io_mode                   = gds    # 已确认可用；NVMe 读写带宽/延迟/buffer pool 为校准旋钮
gds_supported                 = True
gds_fallback_to_staged        = True   # 保留降级开关
```

- CPU/SSD 容量、带宽为**每域（每机）值**；集群总量 = 8 × 每域值；
- KV 块字节按 MLA latent 布局（`kv_lora_rank + qk_rope_head_dim = 576` 每 token 每层，BF16）；
- 跨域副本不可见（无 remote tier，R8/R11）；
- layerwise load 对 dense/MoE 均生效：MoE 路径已有逐层 prefill 事件与门控。

**GDS/SSD 组合（已端到端验证，online 模式、64-NPU）**：

- GDS 可用（`ssd_io_mode=gds`、`gds_supported=true`）：8 个 round-3 请求共
  `488` 次逐层 SSD→GPU 直读（8 × 61），`layerwise_layers_loaded=488`，
  `gds_fallback_count=0`，load span 全部 `transport=gds`、带 `layer_id 0..60`；
- GDS 不可用（`gds_supported=false` + fallback）：`gds_fallback_count=24`，
  load 走 staged 两段（`ssd_to_cpu` + `cpu_to_gpu` 各 488 次），layerwise 仍生效；
- 两种变体 trace check 均全绿。示例：`deepseek_v3_ascend_gds_ssd.sh`。

### 4.5 验证与示例层

新增：

1. `examples/architecture/co-location/offline/deepseek_v3_ascend_multinode_layerwise.sh`
   —— DSV3 + 950PR + 单引擎 64 NPU + 多级缓存 + layerwise 一键示例；
2. `examples/architecture/co-location/offline/multinode_multilevel.sh` —— 补齐 phase3c 承诺的通用多机模板；
3. 多 session 前缀缓存 trace fixture（≥8 个 session、两轮共享前缀，强制 CPU tier 命中以触发 layerwise）；
4. 验收标准：`frontier.trace check` 全绿；span 含 `attn_mla_*`、`moe_gating_*`、
   `moe_grouped_gemm`、`share_expert_*`；`per_node` 指标覆盖 8 个 domain；TTFT 分解中
   `TTFT_MULTI_LEVEL_LOAD` 与 `TTFT_PREFILL_ONLY` 呈现重叠（TTFT ≈ max(load, compute) + fill）。

## 5. 验证设计

### 5.1 验证分层（金字塔）

| 层 | 范围 | 执行环境 | 通过标准 |
| --- | --- | --- | --- |
| V0 配置/解析单测 | DSV3 解析（`n_routed_experts` / `share_expert_dim` / `moe_layers_enum`）、并行约束（64 卡不变式、EP 整除、PP=1）、950PR SKU 数值、多级缓存配置校验 | pytest（CI/本地） | 全部通过；默认配置零行为变化 |
| V1 建模单测 | roofline 算子公式（GEMM / attention / MoE / KV）、FP8 显存折算、MLA 块字节、BF16 vs FP8 时间比、domain 映射确定性、layerwise 门控不变量 | pytest（CI/本地） | 公式与口径断言通过 |
| V2 集成仿真（单机小规模） | theoretical 模式端到端跑 DSV3（先小并行，如 8 卡 world=8 起步），多级缓存 + layerwise 开启 | 本地/CI | `trace check` 全绿；span 含 `attn_mla_*` / `moe_*` / `share_expert_*`；TTFT 分解合理 |
| V3 多机场景验证（单机模拟 64 卡配置） | world=64、EP64、servers=8 布局、8 cache domain、layerwise per-layer span | 单机/容器 | 配置可实例化、无 guard 报错、指标符合预期 |
| V4 数值端到端验收 | 本地仿真端到端验收：64-NPU 拓扑 + 多级缓存 + layerwise + 确定性 + 敏感性扫描 | 本地单机 | 见 §5.4 |

### 5.2 需求 → 验证映射矩阵

| 需求 | 验证方式 | 验收标准 |
| --- | --- | --- |
| R1 模型 | V0 / V2 | `is_moe=True`；MoE/MLA/共享专家 span 出现 |
| R2 设备 | V0 / V1 | SKU 数值正确（128GB / 1.6TB/s / FP8 1P / BF16 500T）；显存按 128GB 与 FP8 1B/param 规划 |
| R3 计算效率 | V1 | `t_compute = FLOPs / (peak × 0.35)` |
| R4 带宽效率 | V1 | `t_memory = bytes / (BW × 0.8)` |
| R5 精度 | V1 / V2 | FP8 主路径；BF16 对照可切换；KV cache 默认 BF16 |
| R6 并行 | V0 / V3 | `ATTN_TP × ATTN_DP == MOE_TP × MOE_EP`；world=64、EP64、PP=1 校验通过；MLA 头分片 + latent 全量复制口径与 vLLM 一致（V1） |
| R7 通信 | V3 | astra 布局解析为 servers=8；EP alltoall 时间 > 0 且随跨机数据量单调 |
| R8 多级缓存 | V2 / V3 | 8 个 domain 隔离；`per_node` 输出 8 行；CPU/SSD store/load 行为正确 |
| R9 layerwise | V2 / V3 | load span 带 `layer_id`；TTFT ≈ max(load, compute) + fill |
| R10 约束 | V0 / V2 | 非 co-location / vllm_v1 / prefix caching 配置被 guard 拦截 |
| R11 不做项 | V0 | MTP / remote tier / grouped top-k 不进入配置面 |
| R12 trace/metrics | V2 / V3 | `trace check` 全绿；指标文件齐全 |
| R13 验证设计 | 本文档 | 各层验收项全部执行并留档 |
| R14 真机验收 | V4 | 集群跑通 + 验收报告 |

### 5.3 建模口径验证

- **单调性与量纲**：单算子时间非负；GEMM 时间随 tokens/batch 单调；带宽受限算子与
  `1.6 TB/s × 0.8` 口径一致；
- **MLA TP/内存口径**：每 TP rank 的 KV 块字节 = 576 元素 × dtype 字节
  （BF16 1152 B/token/layer），与 vLLM `num_kv_heads=1, head_size=576` 的 KV cache spec 一致；
- **精度对比**：同一 batch 下 BF16 / FP8 时间比 ≈ 2（同峰值反推口径）；
- **参考量级**：与公开 DSV3 部署（如 8×H200 FP8）的吞吐量级做数量级对照（仅 sanity，
  不作精确校准）；
- **参数敏感性**：`compute_efficiency` / `bandwidth_efficiency` / 机间带宽各 ±20% 扫描，
  输出敏感性表，确认结果对旋钮不异常敏感。

### 5.4 数值端到端验收（V4，无真机）

**前置说明**：当前没有昇腾 8×8 集群，所有验收都在本地数值仿真层面完成。Frontier 为
单进程离散事件仿真（DES），节点数/卡数由配置表达（`servers=8 × gpus_per_server=8`），
因此"8 机 × 8 卡"的部署拓扑、通信、缓存与 layerwise 行为可以在单机完整验证。

**步骤**：

1. Preflight：本地 Python 依赖、`PYTHONPATH`、`outputs/` 可写（无硬件要求）；
2. 本地运行 DSV3 64-NPU 示例（theoretical + 多级缓存 + layerwise，
   servers=8 × gpus_per_server=8），运行结束 `exit 0`，无 release guard 报错；
3. `python -m frontier.trace check <run_dir>` 全绿（已知 r12/r15 例外见风险 10/11）；
   `export --format perfetto` 确认 layer / domain lane；
4. 指标完整性：`system_metrics.json` 含 `multi_level_kv_cache_statistics.per_node`
   （8 条）、`ttft_statistics`、`tpot_statistics`、`system_architecture_info`；
   `request_metrics.csv` 行数 = 请求数；
5. 确定性：同一配置连续两次运行核心指标一致（DES 确定性）；
6. 敏感性扫描：`compute_efficiency` / `bandwidth_efficiency` / 机间带宽各 ±20%，
   输出敏感性表，确认结果对旋钮不异常敏感；
7. 记录运行时长、内存峰值、输出规模，写入验收报告。

**通过标准**：以上 1–7 全部满足，环境信息与配置摘要归档。

**未来校准（非硬性门槛）**：若后续获得昇腾集群并运行真实 DSV3 推理，可采集真实吞吐/时延
与仿真对比，产出偏差分析用于调整效率系数；不改变"理论建模、不依赖 profiling"口径。

### 5.5 回归与兼容性

- 既有单测/集成测试零改动通过（新增功能默认关闭）；
- 新配置项均有默认值，默认行为与现状一致；
- 回滚：删除新增枚举/注册项与示例即可还原，无数据迁移。

### 5.6 验收报告模板

环境信息（节点数/卡数/软件版本）｜配置摘要（模型/设备/并行/缓存）｜运行结果
（exit code/时长/资源）｜检查表（trace/metrics/确定性）｜偏差与风险记录｜结论。

## 6. 关键数据表

### 6.1 昇腾 950PR（Ascend 950PR）

| 指标 | 数值 | 来源 |
| --- | --- | --- |
| HBM 容量 / 带宽 | 128 GB / 1.6 TB/s（HiBL 1.0） | 公开口径（用户确认采用） |
| FP8 / MXFP8 / HiF8 | 1 PFLOPS | 多来源一致 |
| MXFP4 / HiF4 | 2 PFLOPS | 不建模（R11） |
| BF16 / FP16 | 500 TFLOPS（已确认设定） | 用户确认采用；可按昇腾官方 benchmark 二次校准 |
| 互联 | 2 TB/s（灵衢，18×400G 端口） | 公开口径，作为 CC 校准起点 |
| 支持精度 | FP32/HF32/FP16/BF16/FP8/MXFP8/HiF8/MXFP4/HiF4 | 公开口径 |

### 6.2 DeepSeek-V3 关键拓扑

| 项 | 值 |
| --- | --- |
| hidden_size / intermediate_size | 7168 / 18432（dense 前 3 层） |
| moe_intermediate_size | 2048（per-expert FFN） |
| n_routed_experts / topk | 256 / 8 |
| n_shared_experts / share_expert_dim | 1 / 2048 |
| num_hidden_layers / first_k_dense_replace | 61 / 3（58 层 MoE） |
| MLA | kv_lora_rank=512, qk_rope_head_dim=64, v_head_dim=128, q_lora_rank=1536 |
| 量化 | block-wise FP8（W8A8，官方权重即 FP8） |

## 7. 配置示例（CLI 草案）

> 具体 flag 名以 dataclass flatten 规则为准，实现时用 `--help` 校验。

```bash
python -m frontier.main \
  --simulation_mode online \
  --sys_arch co-location \
  --cc_backend_config_type astra_sim_analytical \
  --cluster_config_num_replicas 1 \
  --replica_config_model_name deepseek-v3 \
  --replica_config_device ascend_950pr \
  --replica_config_network_device ascend_950pr_lingqu \
  --replica_config_num_pipeline_stages 1 \
  --replica_config_attn_tensor_parallel_size 8 \
  --replica_config_attn_data_parallel_size 8 \
  --replica_config_moe_tensor_parallel_size 1 \
  --replica_config_moe_expert_parallel_size 64 \
  --replica_config_total_expert_num 256 \
  --replica_config_router_topk 8 \
  --replica_config_moe_routing_mode simulation \
  --replica_scheduler_config_type vllm_v1 \
  --decode_cuda_graph_mode full_decode_only \
  --vllm_v1_scheduler_config_enable_prefix_caching \
  --vllm_v1_scheduler_config_enable_chunked_prefill \
  --execution_time_predictor_config_type theoretical \
  --theoretical_execution_time_predictor_config_compute_efficiency 0.35 \
  --theoretical_execution_time_predictor_config_bandwidth_efficiency 0.8 \
  --multi_level_cache_config_type analytical \
  --analytical_multi_level_cache_config_cpu_capacity_gb <per-node-gb> \
  --analytical_multi_level_cache_config_ssd_capacity_gb <per-node-gb> \
  --analytical_multi_level_cache_config_enable_layerwise_load \
  --analytical_multi_level_cache_config_cache_domains_per_replica 8 \
  --analytical_multi_level_cache_config_cache_domain_assignment session_hash \
  --analytical_multi_level_cache_config_bandwidth_efficiency 0.8 \
  --metrics_config_write_metrics
```

## 8. 实施路径规划

| 阶段 | 任务 | 验收标准 | 依赖 |
| --- | --- | --- | --- |
| P1 | DSV3 模型语义：解析修复 + `deepseek_v3` profile + 单测 | `is_moe=True`、`share_expert_dim=2048`、`moe_layers_enum=3..60`；dummy 模式 trace 出现 `attn_mla_*`/`moe_*`/`share_expert_*` | 无 |
| P2 | 950PR 设备建模：SKU 扩展 + 新设备/节点注册 | 设备可实例化；显存规划按 128GB/FP8 正确 | P1 |
| P3 | Theoretical 预测器：枚举/配置/注册 + roofline 算子公式 + FP8 显存口径 | 非 dummy 可运行；BF16 vs FP8 时间比 ≈ 2×；op trace 含各算子 | P1、P2 |
| P4 | 单引擎跨机：64 NPU 配置校验 + astra_sim_analytical 布局 + EP64 alltoall 验证 | world=64、servers=8、EP 通信跨机；无 guard 报错 | P3 |
| P5 | 多级缓存 + layerwise 组合：domain 映射、MLA 块字节、per-node/per-layer 指标 | layerwise span 带 `layer_id`；TTFT 重叠；8 domain 隔离 | P3、P4 |
| P6 | 示例与回归（本地验收）：两个示例脚本 + session fixture + 文档 + 全量单测 | 一键脚本通过；`trace check` 全绿；既有测试零改动通过（V0–V3 验收项） | P5 |
| P7 | 数值端到端验收：本地一键验收（示例运行 + trace check + 指标校验 + 确定性 + 敏感性扫描 + 报告） | §5.4 通过标准 1–7 全部满足（V4，无真机） | P6 |

里程碑建议：P1–P3 为第一个可交付里程碑（"DSV3 理论建模可跑"），P4–P5 为第二个
（"多机多级缓存可跑"），P6 为本地交付（"示例与验收"），P7 为最终真机验收（"8×8 集群跑通"）。

## 9. 风险与开放项

1. **BF16/FP16 500 TFLOPS 已设定为确定值**：不再作为风险；实现后可选用昇腾官方
   benchmark 做二次校准（非阻塞）；
2. **互联 2 TB/s 口径**（双向/单向、单端口）未明确：作为 CC 配置旋钮，默认 2 TB/s，支持校准；
3. **共享专家复制语义**：按 vLLM"每个 EP rank 全量复制"假设建模，需单测确认参数计数与算子集；
4. **MLA TP 分片已确认**：vLLM 实现为"头分片 + latent 全量复制"（每 rank 576 元素），
   TP8 有效；实现时验证 Frontier MLA family 布局与 vLLM KV cache spec 一致即可；
5. **GDS/昇腾存储路径已设定为可用**：默认 `ssd_io_mode=gds`、`gds_supported=True`；
   NVMe 读写带宽/延迟/buffer pool 参数按真实存储基准校准，保留 `gds_fallback_to_staged`
   降级开关；
6. **grouped top-k 不建模**：路由用 balanced/random/skewed/zipf 近似，负载敏感场景需要后续扩展；
7. **`session_hash` 依赖 session_id**：示例 fixture 必须提供 session 字段，否则回落 `round_robin`；
8. **FP8 KV cache 对照**：memory planner 需新增 KV dtype 口径，默认 BF16 不影响现有行为。
9. **无真机集群**：验收全部在数值仿真层完成（单机运行 64-NPU 配置）；理论系数
   （compute/bandwidth efficiency、灵衢 2 TB/s）通过敏感性扫描评估影响；未来获得真机后
   可再做校准（非阻塞）。
10. **共享域 EP lane × 多级缓存（已修复）**：多级缓存域原本按 DP/EP lane 私有实例化，
    导致跨 lane 的 CPU/SSD 命中全部丢失；已实现 replica 级共享上下文
    （`frontier/kv_cache/shared_multi_level_cache.py` + `base_cluster_scheduler` 装配），
    per-node 指标按 (replica, domain) 去重（64 → 8）。
11. **offline 一波准入 vs 多级缓存命中（已定位，行为约束）**：offline trace replay 会把整条
    trace 在同一波准入，所有 CPU/SSD lookup 都发生在任何 store 完成之前，因此一轮 trace 内
    不可能出现低层级命中（探针验证：每个 hash 的最后一次 lookup 都早于其 store-end）。
    这不是缓存逻辑缺陷；dense 基线能命中是因为块容量强制了跨波重准入。64-NPU 示例改用
    **online 模式**（到达驱动）后，round-3 在 round-1 store 完成后重新准入，实测
    load=8、hit=16、trace check 全绿（r12/r15 同步消失）。

## 10. 参考

- vLLM EP 部署语义：`E:\code\llm_simulator\vllm\docs\serving\expert_parallel_deployment.md`
  （EP_SIZE = TP_SIZE × DP_SIZE；attention 按 DP group 本地化）
- SGLang DeepSeek-V3 精度与部署：[sglang deepseek_v3.md](https://github.com/sgl-project/sglang/blob/main/docs/basic_usage/deepseek_v3.md)
- LMSYS GB200 精度口径：[Deploying DeepSeek on GB200 (Part II)](https://www.lmsys.org/blog/2025-09-25-gb200-part-2)
- 昇腾 950PR 公开规格：[百度百科](https://baike.baidu.com/item/%E6%98%87%E8%85%BE950PR%E8%8A%AF%E7%89%87/66772899)、
  [中国电子报](https://epaper.cena.com.cn/pad/content/202509/23/content_15322.html)
- Frontier 内部：`frontier/config/model_config.py`、`frontier/model_architectures.py`、
  `frontier/config/device_sku_config.py`、`frontier/execution_time_predictor/execution_time_predictor_registry.py`、
  `frontier/config/multi_level_cache_config.py`、`frontier/scheduler/replica_scheduler/layerwise_load_plan.py`
