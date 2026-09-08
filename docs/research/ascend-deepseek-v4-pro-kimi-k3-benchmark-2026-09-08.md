# 昇腾与相近硬件上的 DeepSeek-V4-Pro / Kimi-K3 Benchmark 检索

> 检索日期：2026-09-08  
> 范围：公开的一手资料、上游项目 issue/报告和可复核的实际部署记录。  
> 目标：区分目标模型在昇腾上的直接实测、官方性能验证但未公开原始数据，以及可用于量级校准的相近模型/硬件结果。

## 结论摘要

1. **Kimi-K3 有直接的昇腾实机数据。** 上游 vLLM-Ascend issue 记录了 16 节点 Ascend 910A3、W4A8、8P+8D 的测试；40K 输入、700 输出、并发 1、20 个请求下，P 节点 `enable_flashcomm1=false` 时 TTFT P50/P90/P99 为 13.740/13.860/14.388 s，打开后为 17.565/17.644/18.344 s。这个结果是工程回归/特性对比，不是完整的性能排行榜。
2. **DeepSeek-V4-Pro 已在昇腾上做过官方性能验证，但公开资料没有给出原始 tok/s、TTFT 或 TPOT 表。** vLLM-Ascend 的测试结论明确列出 A3 两节点、W8A8C8、large-EP、1P1D，以及 16K/128K/40–80K prefill、decode 和 E2E 场景；公开的部署指南也给出了 A3/A2 的部署形态和准确率，但没有性能结果数字。
3. **V4-Pro 的公开绝对时延数字目前主要来自 8×NVIDIA B200 的独立上游 issue。** 单节点 8×B200、n=1 的报告给出 128K/512K/1M prompt wall time 为 12.9/41.6/148.1 s；这是 nightly 软件和单次实验，不应当当作稳定生产基准。
4. **最有用的昇腾服务器量级锚点是 CloudMatrix384 的 DeepSeek-R1，而不是这两个目标模型。** 384×Ascend 910C 的论文报告 decode 1,943 tok/s/NPU、TPOT 49.4 ms（batch 96、KV 4,096）；另外，同家族 DeepSeek-V4-Flash 在 Ascend 910B4 上有 32K+1K 的 1,423→1,554 tok/s、TTFT 6.182→5.813 s、TPOT 186.4→171.8 ms 的实测。两者都只能作为硬件/软件栈锚点，不能替代 V4-Pro 实测。

## 证据矩阵

| 证据 | 模型与硬件 | 工作负载/配置 | 公开结果 | 适用性 |
|---|---|---|---|---|
| [vLLM-Ascend issue #14567](https://github.com/vllm-project/vllm-ascend/issues/14567) | Kimi-K3 W4A8；Ascend 910A3；报告为 16 节点、每节点 16×64 GB HBM；DP8/TP16/EP128；8P+8D | 随机输入 40,000、输出 700、20 请求、并发 1；比较 Prefill 侧 `flashcomm1` 开关 | 关闭：TTFT P50/P90/P99 = 13.740/13.860/14.388 s；开启：17.565/17.644/18.344 s | **直接昇腾实测**；是特性回归对比，非完整 baseline 曲线 |
| [vLLM-Ascend v0.26.0rc1 test conclusion](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.26.0rc/tests/vllm_ascend_v0.26.0rc1_test_conclusion.md) | DeepSeek-V4-Pro W8A8C8；A3 两节点；large EP；1P1D | Prefill/decode：16K+1K、128K+1K、40–80K+2.5K；E2E：16K+1K 0% prefix、128K+1K 90% prefix、1M+1K | GPQA 91.92；文档写明完成性能验证，但没有发布 tok/s/TTFT/TPOT 原始表 | **直接官方验证**；可确认场景和拓扑，不能直接提取性能数 |
| [DeepSeek-V4-Pro deployment guide](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/DeepSeek-V4-Pro.md) | DeepSeek-V4-Pro W4A8-MTP；2×Atlas 800 A3（128 GB×8/节点）或 4×A2（64 GB×8/节点） | 另给出 1P1D、2 prefill + 2 decode A3、64 NPU 的部署参考 | 给出 GPQA/GSM8K 等准确率和启动命令；无公开吞吐/时延结果表 | **部署可行性**；不作为性能校准数 |
| [vLLM-Ascend Kimi-K3 experimental guide](https://docs.vllm.ai/projects/ascend/en/v0.26.0rc1/tutorials/models/Kimi-K3.html) | K3；4/8×Atlas 800 A3、8×A2，以及 4/8×Atlas 950DT 的验证配置 | 包含 4P+4D、DP/TP/EP 配置和 `vllm bench serve` 命令；K3 初始为 experimental | 8×A3 GPQA 92.42/OCRBench 0.88；1×950DT GPQA 93.5/OCRBench 0.891；没有原始 tok/s/TTFT 表 | **直接官方验证/部署 recipe**；950DT 配置有，但公开页没有性能数字 |
| [vLLM issue #43753](https://github.com/vllm-project/vllm/issues/43753) | DeepSeek-V4-Pro；单节点 8×NVIDIA B200 SXM6，192 GB/GPU | Federalist 文本；max concurrency 1；n=1；最多 64 completion tokens | 128K/512K/1M prompt wall time = 12.9/41.6/148.1 s；另一个 1M chat spot 为 142.85 s | **相近高端硬件的直接实测**；nightly、样本很小，不能外推生产吞吐 |
| [vLLM Kimi-K3 benchmark blog](https://vllm.ai/blog/2026-07-27-k3) | K3；GB300 NVL72；TP8/TP16；batch size 1 | 8K input + 1K output；分别报告普通 decode 与 DSpark | 普通：111/118 tok/s/user；DSpark：331/370 tok/s/user（TP8/TP16） | **相近高端 NVIDIA 服务器实测**；非昇腾，软件栈和 workload 需重新对齐 |
| [CloudMatrix384 paper](https://arxiv.org/abs/2506.12708) | DeepSeek-R1 671B INT8；384×Ascend 910C + 192×Kunpeng CPU | CloudMatrix-Infer；decode batch 96、KV 4,096 | 1,943 tok/s/NPU，TPOT 49.4 ms；TPOT 30 ms/15 ms 时分别为 974/538 tok/s/NPU | **昇腾服务器级间接锚点**；模型不是 V4-Pro/K3 |
| [DeepSeek-V4-Flash on 910B4](https://github.com/vllm-project/vllm/issues/45350) | DeepSeek-V4-Flash；Ascend 910B4 | 32K input + 1K output；IndexCache 前后对比 | 吞吐 1,423→1,554 tok/s；TTFT 6,182→5,813 ms；TPOT 186.4→171.8 ms | **同家族/同生态间接锚点**；Flash 不能替代 Pro |

## 英伟达补充检索

### DeepSeek-V4-Pro

- [NVIDIA Dynamo 官方 recipe](https://docs.nvidia.com/dynamo/dev/recipes/deepseek-v4-pro) 已经给出可部署的 B200/H200 目标：B200 使用 `nvidia/DeepSeek-V4-Pro-NVFP4`，8×B200 聚合或 16×B200 1P1D，最大 1M context；H200 使用公开 FP8 checkpoint，8×H200 聚合或 32×H200 1P3D，但 HBM 将 context 限制在 86,016。该页面提供 MoonTrace（平均 64K 输入、400 输出、90% KV reuse）的 AIPerf recipe，但没有展示原始 tok/s/TTFT 表；因此它是官方部署/复现实验入口，不是完整结果表。
- [NVIDIA 技术博客](https://developer.nvidia.com/blog/build-with-deepseek-v4-using-nvidia-blackwell-and-gpu-accelerated-endpoints/) 引用公开 InferenceX 测试称 GB200 NVL72 上 V4-Pro 超过 150 tokens/s/user；博客同时给出 HGX B300 的 1K/1K ISL/OSL Pareto 图，但正文没有可下载的原始数值。应把它标为“厂商引用的第三方测量”，不能与固定 workload 的 B200 issue 直接横比。
- [8×B200 社区原始压测](https://github.com/gddezero/b200-perf-opt/blob/main/09_deepseek_v4_b200.md) 报告了 4,500 input + 150–200 output、无 prefix cache 的固定随机 workload：SGLang V4-Pro 峰值并发 200 时 1,146 tok/s、并发 1 时 47 tok/s、TTFT 0.78 s；vLLM baseline 分别为 930 tok/s、66 tok/s、0.49 s。该记录给了吞吐数字，但不是 NVIDIA/vLLM 官方 benchmark，软件和测试脚本需要复核。

### Kimi-K3

- [vLLM 官方 K3 benchmark](https://vllm.ai/blog/2026-07-27-k3) 在 GB300 NVL72 的 TP8/TP16、batch size 1 上报告：无 speculative decoding 为 111/118 tok/s/user，DSpark 为 331/370 tok/s/user；官方还提供 8K/1K random 和 SPEED Bench 的复现命令。这里的数字是单用户 decode/interactivity，不是系统总吞吐。
- [NVIDIA Dynamo K3 recipe](https://docs.nvidia.com/dynamo/dev/recipes/kimi-k3) 已列出 GB200/GB300 的聚合和 P/D 分离配置：GB200 为 16×聚合或 16×prefill+16×decode；GB300 为 16×聚合（两副本）或 8×prefill+16×decode，MXFP4 experts + BF16 dense + FP8 KV、最大 1M context。页面主要是部署 recipe，未给出原始性能表。
- [16×H200 社区长上下文测试](https://huggingface.co/Inferact/Kimi-K3-DSpark/discussions/2) 使用 PP2×TP8、FP8 KV、DSpark、并发 1、512 输出 token：DSpark decode 在 128K/256K/512K 为 117.07/41.18/35.66 tok/s，target-only 为 58.61/56.27/52.71 tok/s。测试者同时观察到约 196K 以后 draft acceptance 从 30.31% 降至 2.27%，说明 speculative decoding 的收益强烈依赖上下文长度；这是社区实测且使用了本地 H200 兼容补丁，不能视为官方稳定基线。

### 英伟达侧的综合判断

- 英伟达侧比昇腾侧更容易找到**带绝对性能数字的实测**：K3 的 GB300 单用户 decode、H200 长上下文 A/B，以及 V4-Pro 的 B200 wall time/社区吞吐记录都可复核。
- 但目前仍缺少一组公开、完全同口径的 V4-Pro vs K3、同 GPU、同量化、同拓扑、同 prompt 分布的 benchmark；尤其不能把 B200 的 NVFP4、H200 的 FP8、GB300 的 MXFP4 结果合成一条芯片性能曲线。

## 解释与使用边界

### 对“有没有实测”的直接回答

- **Kimi-K3：有。** 至少有一组可以复核原始 TTFT 数字的 Ascend 910A3 实测；官方文档还列出了 A3、A2 和 950DT 的部署/验证形态。
- **DeepSeek-V4-Pro：有实际昇腾验证，但公开数字不完整。** 官方测试结论和部署指南足以证明不是纯参数推算，但目前公开页面没有可以直接拿来校准的 Ascend tok/s/TTFT 曲线。
- **不要把 950DT 对 B300 的网络说法直接当成实测。** 对比时必须检查是否给出了机器、量化、拓扑、输入/输出长度、并发、软件 commit 和原始 percentile；只有芯片参数推导或宣传性 ratio 的结果不进入本表的“直接实测”。

### 对 Frontier 校准的建议

1. V4-Pro 先把官方 A3 两节点 W8A8C8 1P1D 作为“拓扑/量化/场景契约”，不要用 K3 的 910A3 TTFT 数字拟合 V4-Pro 每层时间。
2. K3 可把 issue #14567 的 40K/700、并发 1、TTFT P50/P90/P99 作为一个外部 sanity check；同时记录模型量化（W4A8）、DP/TP/EP、P/D 划分和 `flashcomm1` 状态。
3. 需要比较绝对吞吐时，至少分别记录 prefill、decode、E2E 三类指标，并统一 TTFT、TPOT、ITL、p50/p90/p99 的定义；否则 CloudMatrix 的 decode tok/s/NPU 与 K3 的 per-user tok/s 不能直接横比。
4. 当前公开资料更适合做“量级和趋势校验”，还不足以对 Frontier 的 Ascend 950PR 理论 roofline 给出硬件校准结论；要做硬校准，需要同版本 checkpoint/量化、同 NPU 拓扑、同 prompt distribution 和可重复 benchmark 原始日志。

## 主要来源

- vLLM-Ascend： [DeepSeek-V4-Pro guide](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/tutorials/models/DeepSeek-V4-Pro.md)、[Kimi-K3 guide](https://docs.vllm.ai/projects/ascend/en/v0.26.0rc1/tutorials/models/Kimi-K3.html)、[v0.26.0rc1 test conclusion](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.26.0rc/tests/vllm_ascend_v0.26.0rc1_test_conclusion.md)。
- 上游实测记录： [Kimi-K3/910A3 issue #14567](https://github.com/vllm-project/vllm-ascend/issues/14567)、[DeepSeek-V4-Pro/B200 issue #43753](https://github.com/vllm-project/vllm/issues/43753)、[DeepSeek-V4-Flash/910B4 issue #45350](https://github.com/vllm-project/vllm/issues/45350)。
- 服务器级间接锚点： [CloudMatrix384 / DeepSeek-R1 paper](https://arxiv.org/abs/2506.12708)。
