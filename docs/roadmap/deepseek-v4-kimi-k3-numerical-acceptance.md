# DeepSeek-V4-Pro / Kimi-K3 数值验收摘要（P8–P11）

> 环境：Windows + Anaconda Python，`PYTHONPATH=仓库根`；全部为理论数值仿真
> （昇腾 950PR：128GB HBM / 1.6TB/s / BF16 500T / FP8 1P / FP4 2P，
> 计算效率 0.35，带宽效率 0.7，灵衢 2TB/s）。

## 1. 单元/公式验收

- `tests/unit/test_deepseek_v4_model_semantics.py`（8 项）：
  - V4 官方 config 加载；`compress_ratios` 61 层表（30×C4 + 31×C128，
    第 62 项 0 为 MTP 尾项）；
  - 每层每 128-token 块字节：C4=93,440、C128=75,336、全模型 5,138,616 B；
  - sparse_mla_v4 绑定/架构 profile；FP4=2P SKU；
  - K3 官方 config 加载（69 KDA + 24 MLA、latent 3584、896/16 专家）；
  - KDA 状态字节：recurrent 3,145,728 B + conv 221,184 B = 3,366,912 B/层；
    TP=8 时 420,864 B/层/rank；
  - K3 混合缓存字节：MLA 24 层 × 1024 B/token + KDA 69 层状态。
- 相关回归组（attention family、operator registry、op_trace、理论预测器、
  DSV3 语义）全绿。

## 2. 端到端数值仿真（online 模式）

### V4-Pro（64 卡 = 8 机 × 8 卡；TP8 × DP8，EP64）

| 用例 | 结果 |
| --- | --- |
| `deepseek_v4_pro_ascend_multinode_layerwise.sh` | store 16 块（20.48 MB）、CPU load 8 次、layerwise 488 层（8×61）、最大重叠 3.11 ms；trace check 全绿 |
| `deepseek_v4_pro_ascend_gds_ssd.sh` | GDS store 16、GDS layer load 488 次、fallback=0；trace check 全绿 |

### K3（128 卡 = 16 机 × 8 卡；TP8 × DP16，EP128）

| 用例 | 结果 |
| --- | --- |
| `kimi_k3_ascend_online_basic.sh` | 93 层 KDA/MLA 混合跑通（含 Latent MoE、NoPE MLA）；trace check 全绿 |
| `kimi_k3_ascend_state_cache_layerwise.sh` | store 16 块（941.85 MB，含 KDA 状态）、CPU load 8 次、layerwise 744 层（8×93）、CPU hit 16；trace check 全绿 |
| `kimi_k3_ascend_gds_ssd.sh` | GDS store 16、GDS layer load 744 次、fallback=0；trace check 全绿 |

## 3. 已知近似与后续项

1. Layerwise 单层传输时延按 `total/num_layers` 均匀近似（V4 层间字节差
   ±11%；K3 的 KDA 状态层与 MLA 块层差异较大，后续可做精确逐层传输表）。
2. KDA 前缀状态按“每 prefix block 一份”计入容量（示例 block=16；
   长上下文建议 128，容量随粒度线性下降）。
3. Latent MoE 的 down/up 投影时延折入 `moe_grouped_gemm_time`。
4. `_trace_recorder`（结构化 trace 录制）与若干 bash 脚本类单测在本机
   环境（Windows/缺 torch）下仍为既有失败，与本次改动无关。
