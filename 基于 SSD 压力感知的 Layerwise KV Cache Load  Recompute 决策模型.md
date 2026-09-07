# 基于 SSD 压力感知的 Layerwise KV Cache Load / Recompute 决策模型

## 0. 背景与问题定义

### 0.1 背景

在大模型推理服务中，KV Cache 通常占用大量 GPU HBM。为了支持更长上下文、更高并发以及更大的 Prefix Cache 容量，可以将 KV Cache 扩展到 DRAM、SSD 等多级存储介质中。

对于存储在 SSD 中的 Prefix KV Cache，一种进一步的优化方法是 **Layerwise Prefetch**：

在计算第 \(l-1\) 层的同时，从 SSD 预取第 \(l\) 层所需要的 Prefix KV Cache：

\[
\text{Compute}_{l-1}
\parallel
\text{Load}(KV_l)
\]

理想情况下，SSD I/O 可以被上一层 GPU 计算完全掩盖：

```text
time →

Layer l-1 Compute:
████████████████████

KV_l Load:
████████████
```

此时 SSD 不会进入 GPU 关键路径。

但是 SSD 的实际性能并不稳定，其时延和有效带宽会受到：

- I/O Queue Depth；
- 并发请求；
- GC；
- 读写竞争；
- 内部介质状态；
- Tail Latency；

等因素影响。

因此在高 SSD 压力状态下，可能出现：

```text
time →

Layer l-1 Compute:
████████████

KV_l Load:
█████████████████████████
            |------------|
                 Bubble
```

此时 GPU 必须等待 KV Cache 加载完成，从而产生计算 Bubble。

---

### 0.2 核心问题

对于第 \(l\) 层，如果预测 SSD 加载时间过长，可以考虑放弃继续等待 SSD，转而利用已有的 Prefix Hidden State，在 GPU 上局部重新生成该层需要的 KV Cache。

目标场景为：

```text
Layer l-1
    │
    │ 正常执行
    ▼
Layer l
    │
    ├── LOAD KV_l from SSD
    │
    └── LOCAL RECOMPUTE KV_l
    │
    ▼
Layer l+1
    │
    │ 恢复正常 Layerwise Load
    ▼
...
```

因此本文研究的问题不是：

\[
\text{整个请求 LOAD}
\quad vs \quad
\text{整个请求 RECOMPUTE}
\]

而是：

\[
\boxed{
\text{针对单个 Layer 的局部 LOAD / RECOMPUTE 决策}
}
\]

目标是根据当前 SSD 状态，构建：

\[
\boxed{
\pi_l
\in
\{\mathrm{LOAD},\mathrm{RECOMPUTE}\}
}
\]

---

# 1. 模型定义与相关信息

## 1.1 模型成立的核心前提

为了使第 \(l\) 层能够独立 Recompute，必须满足：

\[
\boxed{
H_{l-1}^{prefix}
\text{ 在决策时可获得}
}
\]

其中：

\[
H_{l-1}^{prefix}
\]

表示 Prefix Token 经过前 \(l-1\) 层之后的 Hidden State。

对于标准 Attention：

\[
K_l^{prefix}
=
f_l^K(H_{l-1}^{prefix})
\]

\[
V_l^{prefix}
=
f_l^V(H_{l-1}^{prefix})
\]

因此，如果：

\[
H_{l-1}^{prefix}
\]

已经存在，则可以局部生成：

\[
KV_l^{prefix}
\]

而不需要重新计算 Layer \(1,\ldots,l-1\)。

这是整个 Local Recompute 模型能够成立的基本工程条件。

---

## 1.2 Layerwise Prefetch 假设

模型采用 one-layer-ahead prefetch：

\[
\boxed{
\text{Compute}_{l-1}
\parallel
\text{Load}(KV_l)
}
\]

第 \(l-1\) 层的计算时间构成第 \(l\) 层 SSD I/O 的 Overlap Window。

定义：

\[
\boxed{
C_{l-1}
}
\]

为第 \(l-1\) 层实际 GPU Compute Time。

---

## 1.3 SSD I/O 定义

定义：

\[
\boxed{
I_l
}
\]

为第 \(l\) 层完整 KV Cache 的 **Layer-Ready Latency**。

其定义不是单次 NVMe Read 的时延，而是：

\[
\boxed{
\text{从发起 Layer KV Load 到全部 KV 可被 GPU 使用的总时间}
}
\]

因此：

- 多次物理 I/O；
- Chunk 数量；
- Queue Depth；
- DMA；
- GDS；
- Layout Conversion；
- Synchronization；

等底层因素都统一吸收到：

\[
I_l
\]

中。

这样可以避免显式建模 SSD 内部每一次 I/O。

---

## 1.4 KV Cache 数据规模

定义：

\[
\boxed{
D_l
}
\]

为第 \(l\) 层本次需要从 SSD 读取的 KV Cache 数据量。

一般有：

\[
D_l=D_l(H)
\]

其中：

\[
H
\]

为 Prefix Cache 命中长度。

对于固定模型、固定 KV Layout 和固定 Prefix Length 的场景，\(D_l\) 可以认为是固定量；当考虑不同 Prefix Length 时，需要显式保留 \(D_l\) 或 \(H\)。

---

## 1.5 SSD 压力状态

定义 SSD 当前状态为：

\[
\boxed{
x
}
\]

最简单情况下，可以人为构造一个标量：

\[
x\in[0,1]
\]

表示 SSD Pressure。

更一般地：

\[
\boxed{
x=
(
QD,
BW_{\mathrm{recent}},
IOPS,
Latency_{\mathrm{recent}},
Read/Write\ Ratio,
\ldots
)
}
\]

即 \(x\) 可以是一个状态向量。

模型并不要求必须将 SSD 状态压缩成单一 Pressure Score。

---

## 1.6 SSD Latency Prediction Model

由于真实 SSD latency 存在随机性：

\[
I_l
\]

应看作条件随机变量：

\[
\boxed{
I_l
\sim
F_I(t\mid x,D_l)
}
\]

如果系统关注 Tail Latency，可预测条件分位数：

\[
\boxed{
\hat I_{l,q}
=
Q_q(I_l\mid x,D_l)
}
\]

例如：

\[
q=0.95
\]

或：

\[
q=0.99
\]

工程实现中，可以使用 XGBoost Quantile Regression：

\[
\boxed{
\hat I_{l,q}
=
F_{\mathrm{XGB},q}(x,D_l)
}
\]

需要强调：

\[
\boxed{
XGBoost 只负责预测 SSD Layer-Ready Latency
}
\]

而不是直接输出 LOAD / RECOMPUTE。

最终决策仍然由解析数学模型完成。

---

## 1.7 Local Recompute Cost

定义：

\[
\boxed{
R_l
}
\]

为在已有：

\[
H_{l-1}^{prefix}
\]

的条件下，重新生成第 \(l\) 层 Prefix Cache State 所需的 GPU 时间：

\[
\boxed{
R_l
=
T_{\mathrm{rebuild}}
(
KV_l^{prefix}
\mid
H_{l-1}^{prefix}
)
}
\]

对于标准 Attention，它主要对应：

\[
H_{l-1}^{prefix}
\rightarrow
K_l^{prefix},V_l^{prefix}
\]

以及可能需要的：

- Projection；
- RoPE；
- KV Layout Transform；
- Quantization；

等操作。

对于 MLA、GQA 等不同结构，则直接 Profile 实际 Cache Rebuild Cost。

因此模型不需要显式依赖某一种 Transformer 架构。

---

## 1.8 最终模型输入与输出

最终模型输入可以表示为：

\[
\boxed{
z_l=
(x,D_l,C_{l-1},R_l)
}
\]

其中：

| 变量 | 含义 | 来源 |
|---|---|---|
| \(x\) | SSD 当前压力/状态 | 在线采集 |
| \(D_l\) | 当前层 KV 数据量 | Cache Metadata |
| \(C_{l-1}\) | 上一层 GPU Compute Window | Profile / Online Measurement |
| \(R_l\) | 本层 Local Recompute Cost | GPU Profiling |

SSD Predictor 输出：

\[
\hat I_l
\]

最终 Decision Model 输出：

\[
\boxed{
\pi_l
\in
\{\mathrm{LOAD},\mathrm{RECOMPUTE}\}
}
\]

整体关系：

```text
SSD State x
     +
KV Size D_l
     │
     ▼
SSD Latency Predictor
     │
     ▼
Predicted Layer-Ready Latency Î_l
     │
     │           C_{l-1}, R_l
     │                 │
     └────────┬────────┘
              ▼
       Analytical Model
              │
              ▼
      LOAD / RECOMPUTE
```

---

# 2. 模型抽象与数学推导

## 2.1 从 Layerwise Pipeline 开始

对于第 \(l\) 层，其 KV Cache 在第 \(l-1\) 层计算开始时启动 Prefetch：

```text
time →

Compute Layer l-1:
████████████████████

Load KV_l:
██████████████████████████
```

定义：

\[
C_{l-1}
=
\text{Layer }l-1\text{ GPU Compute Time}
\]

\[
I_l
=
\text{Layer }l\text{ SSD Layer-Ready Latency}
\]

---

## 2.2 Fully Hidden 情况

如果：

\[
I_l\le C_{l-1}
\]

那么 SSD Load 在上一层计算结束之前已经完成：

```text
Load KV_l:
██████████

Compute l-1:
████████████████████
```

SSD 不进入 GPU Critical Path。

因此额外等待时间为：

\[
\boxed{
G_l=0
}
\]

---

## 2.3 SSD Load 产生 Bubble 的情况

如果：

\[
I_l>C_{l-1}
\]

则在上一层 Compute 完成后仍然需要继续等待 SSD。

例如：

\[
C_{l-1}=3ms
\]

\[
I_l=7ms
\]

则：

```text
0               3                       7 ms
|---------------|-----------------------|

Compute:
████████████████

Load KV:
██████████████████████████████████████

                |<------ 4 ms -------->|
                       Bubble
```

因此：

\[
G_l=I_l-C_{l-1}
\]

将两种情况统一：

\[
\boxed{
G_l=
[I_l-C_{l-1}]^+
}
\]

其中：

\[
[x]^+=\max(x,0)
\]

这是模型的第一个核心公式。

---

## 2.4 LOAD 路径

定义：

\[
C_l
\]

为 KV Ready 之后，第 \(l\) 层本身正常执行所需时间。

选择 LOAD 时：

\[
T_l^{LOAD}
=
G_l+C_l
\]

即：

\[
\boxed{
T_l^{LOAD}
=
[I_l-C_{l-1}]^+
+
C_l
}
\]

---

## 2.5 RECOMPUTE 路径

如果在第 \(l\) 层放弃继续等待 SSD，而选择利用：

\[
H_{l-1}^{prefix}
\]

局部重建：

\[
KV_l^{prefix}
\]

需要额外：

\[
R_l
\]

时间。

之后第 \(l\) 层仍然需要执行正常的：

\[
C_l
\]

所以：

\[
\boxed{
T_l^{RECOMP}
=
R_l+C_l
}
\]

---

## 2.6 LOAD 与 RECOMPUTE 比较

LOAD 更优要求：

\[
T_l^{LOAD}
<
T_l^{RECOMP}
\]

代入：

\[
G_l+C_l
<
R_l+C_l
\]

两边消去共同的：

\[
C_l
\]

得到：

\[
\boxed{
G_l<R_l
}
\]

再代入：

\[
G_l=
[I_l-C_{l-1}]^+
\]

得到：

\[
\boxed{
[I_l-C_{l-1}]^+
<
R_l
}
\]

由于：

\[
R_l>0
\]

可以进一步写成：

\[
\boxed{
I_l<C_{l-1}+R_l
}
\]

这就是整个 Load / Recompute 模型的核心判定式。

---

## 2.7 最终确定性决策模型

因此：

\[
\boxed{
\pi_l=
\begin{cases}
LOAD,
&
I_l<C_{l-1}+R_l
\\[5pt]
RECOMPUTE,
&
I_l\ge C_{l-1}+R_l
\end{cases}
}
\]

---

## 2.8 引入 SSD Latency Prediction

实际在线运行时，在决策发生之前并不知道未来真正的：

\[
I_l
\]

因此使用预测值：

\[
\hat I_l
\]

替代真实 \(I_l\)。

如果采用 Quantile Prediction：

\[
\boxed{
\hat I_l
=
Q_q(I_l\mid x,D_l)
}
\]

或者：

\[
\boxed{
\hat I_l
=
F_{\mathrm{XGB},q}(x,D_l)
}
\]

于是最终在线模型：

\[
\boxed{
\pi_l=
\begin{cases}
LOAD,
&
F_{\mathrm{XGB},q}(x,D_l)
<
C_{l-1}+R_l
\\[6pt]
RECOMPUTE,
&
F_{\mathrm{XGB},q}(x,D_l)
\ge
C_{l-1}+R_l
\end{cases}
}
\]

---

## 2.9 Decision Score 表示

进一步可以定义：

\[
\boxed{
S_l
=
C_{l-1}+R_l-\hat I_l
}
\]

其物理意义为：

> LOAD 相对于 Local Recompute 还剩多少时间裕量。

所以：

\[
\boxed{
S_l>0
\Rightarrow LOAD
}
\]

\[
\boxed{
S_l\le0
\Rightarrow RECOMPUTE
}
\]

该形式适合后续加入 Prediction Margin：

\[
m
\]

或者 Hysteresis。

---

# 3. 边界推导与 Phase Diagram 分析

## 3.1 模型天然产生三个区域

核心模型：

\[
G_l=
[I_l-C_{l-1}]^+
\]

以及：

\[
G_l
\overset{?}{<}
R_l
\]

天然形成两个临界点：

\[
\boxed{
I_l=C_{l-1}
}
\]

以及：

\[
\boxed{
I_l=C_{l-1}+R_l
}
\]

因此存在三个性能区域。

---

## 3.2 Fully Hidden Boundary

当：

\[
I_l=C_{l-1}
\]

SSD 恰好在上一层 Compute 结束时完成加载。

定义：

\[
\boxed{
\mathcal B_{\mathrm{hide}}:
I_l=C_{l-1}
}
\]

如果：

\[
I_l<C_{l-1}
\]

则：

\[
G_l=0
\]

属于：

\[
\boxed{
Fully\ Hidden
}
\]

此时：

\[
\boxed{LOAD}
\]

没有 SSD Bubble。

---

## 3.3 Cache but Stall 区域

如果：

\[
C_{l-1}<I_l<C_{l-1}+R_l
\]

则存在：

\[
G_l=I_l-C_{l-1}>0
\]

但是：

\[
G_l<R_l
\]

因此虽然 SSD Load 已经进入 Critical Path，但继续 LOAD 仍然比 Local Recompute 更快。

该区域定义为：

\[
\boxed{
Cache\ but\ Stall
}
\]

其决策仍然是：

\[
\boxed{
LOAD
}
\]

---

## 3.4 Recompute Boundary

当：

\[
G_l=R_l
\]

即：

\[
I_l-C_{l-1}=R_l
\]

得到：

\[
\boxed{
I_l=C_{l-1}+R_l
}
\]

定义：

\[
\boxed{
\mathcal B_{\mathrm{recomp}}:
I_l=C_{l-1}+R_l
}
\]

如果：

\[
I_l\ge C_{l-1}+R_l
\]

则：

\[
G_l\ge R_l
\]

继续等待 SSD 已经不如本地重新生成 KV Cache。

因此进入：

\[
\boxed{
Recompute
}
\]

区域。

---

## 3.5 三个区域的统一表达

最终：

\[
\boxed{
\text{State}_l=
\begin{cases}
Fully\ Hidden,
&
I_l\le C_{l-1}
\\[5pt]
Cache\ but\ Stall,
&
C_{l-1}<I_l<C_{l-1}+R_l
\\[5pt]
Recompute,
&
I_l\ge C_{l-1}+R_l
\end{cases}
}
\]

示意：

```text
SSD Layer-Ready Latency I_l →

0               C_{l-1}                 C_{l-1}+R_l
|------------------|--------------------------|-------->
        │                       │                    │
 Fully Hidden           Cache but Stall         Recompute
        │                       │                    │
      G=0                  0<G<R                 G>=R
        │                       │                    │
      LOAD                    LOAD               RECOMPUTE
```

特别需要强调：

\[
\boxed{
I_l>C_{l-1}
}
\]

并不意味着应该立即 Recompute。

从：

\[
C_{l-1}
\]

到：

\[
C_{l-1}+R_l
\]

之间存在一个重要的：

\[
\boxed{
Cache\ but\ Stall
}
\]

区域。

---

## 3.6 归一化模型

为了消除不同模型、不同 GPU 和绝对时间尺度的影响，定义：

\[
\boxed{
r_l=
\frac{I_l}{C_{l-1}}
}
\]

以及：

\[
\boxed{
\rho_l=
\frac{R_l}{C_{l-1}}
}
\]

其中：

- \(r_l\)：SSD Load Time / Compute Window；
- \(\rho_l\)：Local Recompute Cost / Compute Window。

将：

\[
I_l<C_{l-1}+R_l
\]

两边除以：

\[
C_{l-1}
\]

得到：

\[
\boxed{
r_l<1+\rho_l
}
\]

三个区域可以写成：

\[
\boxed{
\begin{cases}
r_l\le1
&
Fully\ Hidden
\\[5pt]
1<r_l<1+\rho_l
&
Cache\ but\ Stall
\\[5pt]
r_l\ge1+\rho_l
&
Recompute
\end{cases}
}
\]

因此理论 Phase Diagram 中仅存在两条边界：

\[
\boxed{
r=1
}
\]

和：

\[
\boxed{
r=1+\rho
}
\]

该归一化表达是整个模型最简洁的理论形式。

---

## 3.7 SSD Pressure × KV Size Phase Diagram

实际运行时：

\[
I_l
\]

由：

\[
\boxed{
I_l
=
f_{\mathrm{SSD}}(D_l,x)
}
\]

决定。

如果使用 XGBoost：

\[
\boxed{
\hat I_l
=
F_{\mathrm{XGB}}(D_l,x)
}
\]

则 Fully Hidden Boundary 可以写成：

\[
\boxed{
F_{\mathrm{XGB}}(D_l,x)
=
C_{l-1}
}
\]

Recompute Boundary：

\[
\boxed{
F_{\mathrm{XGB}}(D_l,x)
=
C_{l-1}+R_l
}
\]

因此在二维：

\[
(D_l,x)
\]

空间中，可以得到两条 Boundary Curve：

```text
SSD Pressure x
↑
│
│                      Recompute
│
│                  ----------------
│                /
│              /    B_recomp
│             /
│            /       Cache but Stall
│          /
│        / B_hide
│      /
│    /         Fully Hidden
│
└──────────────────────────────────→ KV Size D
```

任意实际请求可以映射成二维空间中的一个点：

\[
\boxed{
P_l=(D_l,x)
}
\]

根据该点所在区域直接决定：

\[
LOAD
\]

或：

\[
RECOMPUTE
\]

---

## 3.8 固定 KV Size 时的 SSD Pressure Threshold

如果实验阶段固定：

\[
D_l=D_0
\]

那么：

\[
I_l=f_{\mathrm{SSD}}(x)
\]

两个边界分别对应两个 Pressure Threshold。

Fully Hidden Threshold：

\[
\boxed{
f_{\mathrm{SSD}}(x_{\mathrm{hide}})
=
C_{l-1}
}
\]

Recompute Threshold：

\[
\boxed{
f_{\mathrm{SSD}}(x_{\mathrm{recomp}})
=
C_{l-1}+R_l
}
\]

于是：

\[
\boxed{
\begin{cases}
x<x_{\mathrm{hide}}
&
Fully\ Hidden
\\[5pt]
x_{\mathrm{hide}}
\le x
<
x_{\mathrm{recomp}}
&
Cache\ but\ Stall
\\[5pt]
x\ge x_{\mathrm{recomp}}
&
Recompute
\end{cases}
}
\]

示意：

```text
Predicted SSD Latency
↑
│                              /
│                          ___/
│                      ___/
│                  ___/
│              ___/
│_____________/
│
│----------------------------- C+R
│
│---------------- C
│
└──────────────────────────────────→ SSD Pressure
              ↑                ↑
          x_hide           x_recomp
```

因此对于固定 workload，可以将复杂决策进一步简化成两个动态 Pressure Threshold。

---

## 3.9 Prefix Length × SSD Pressure Phase Diagram

实际 workload 中 KV Size 通常由 Prefix Hit Length 决定：

\[
\boxed{
D_l=D_l(H)
}
\]

同时 Local Recompute Cost 也依赖 Prefix Length：

\[
\boxed{
R_l=R_l(H)
}
\]

上一层 Compute Time 也可能存在：

\[
C_{l-1}=C_{l-1}(H,U)
\]

于是 Fully Hidden Boundary：

\[
\boxed{
F_{\mathrm{XGB}}
(
D_l(H),x
)
=
C_{l-1}(H,U)
}
\]

Recompute Boundary：

\[
\boxed{
F_{\mathrm{XGB}}
(
D_l(H),x
)
=
C_{l-1}(H,U)+R_l(H)
}
\]

从而得到：

\[
\boxed{
(H,x)
}
\]

二维 workload Phase Diagram。

该图可以直接回答：

> 在某个 Prefix Hit Length 和某个 SSD Pressure 下，当前 Layer 应当处于 Fully Hidden、Cache but Stall 还是 Recompute。

---

## 3.10 Prefix Length 增长带来的双重效应

随着：

\[
H\uparrow
\]

通常：

\[
D_l(H)\uparrow
\]

导致 SSD Load Cost 增大：

\[
I_l\uparrow
\]

这会使系统更容易从：

\[
Fully\ Hidden
\]

进入：

\[
Cache\ but\ Stall
\]

甚至：

\[
Recompute
\]

区域。

但另一方面：

\[
R_l(H)\uparrow
\]

因为重建更多 Prefix KV 的 GPU 开销也在增加。

这意味着：

\[
\boxed{
H\uparrow
\Rightarrow
\begin{cases}
LOAD\ Cost\uparrow\\
RECOMPUTE\ Cost\uparrow
\end{cases}
}
\]

因此 Recompute Boundary 并不会简单随着 Prefix Length 单调移动，而取决于：

\[
I_l(H,x)
\]

与：

\[
R_l(H)
\]

两者增长速度的相对关系。

这是模型后续实验中非常值得关注的现象。

---

## 3.11 两条边界的物理意义总结

最终整个模型可以压缩为两个 Boundary：

### Boundary 1：Overlap Boundary

\[
\boxed{
I_l=C_{l-1}
}
\]

区分：

\[
Fully\ Hidden
\]

和：

\[
Cache\ but\ Stall
\]

---

### Boundary 2：Decision Boundary

\[
\boxed{
I_l=C_{l-1}+R_l
}
\]

区分：

\[
LOAD
\]

和：

\[
RECOMPUTE
\]

因此：

\[
\boxed{
C_{l-1}
}
\]

决定 SSD 有多少时间可以免费隐藏；

而：

\[
\boxed{
R_l
}
\]

决定系统在产生 Stall 后，还愿意额外容忍 SSD 多慢。

两条边界之间的距离：

\[
(C_{l-1}+R_l)-C_{l-1}
\]

恰好为：

\[
\boxed{
R_l
}
\]

即：

\[
\boxed{
Cache\ but\ Stall\ 区间的宽度 = Local\ Recompute\ Cost
}
\]

---

# 总结

本文针对 SSD-backed Layerwise KV Cache 场景，建立了一个基于 SSD Pressure 的单层 Local Load / Recompute 决策模型。

模型首先通过：

\[
\boxed{
\hat I_l
=
F_{\mathrm{XGB},q}(x,D_l)
}
\]

预测当前 SSD 状态下的 Layer-Ready Latency。

上一层 GPU Compute 提供：

\[
\boxed{
C_{l-1}
}
\]

的 I/O Overlap Window。

因此实际暴露到关键路径上的 SSD Stall 为：

\[
\boxed{
G_l=
[\hat I_l-C_{l-1}]^+
}
\]

而 Local Recompute Cost 为：

\[
\boxed{
R_l
}
\]

最终只需要比较：

\[
\boxed{
G_l
\overset{?}{<}
R_l
}
\]

等价于：

\[
\boxed{
\hat I_l
\overset{?}{<}
C_{l-1}+R_l
}
\]

由此得到三个清晰的运行区域：

\[
\boxed{
\begin{cases}
\hat I_l\le C_{l-1}
&
Fully\ Hidden
\\[5pt]
C_{l-1}<\hat I_l<C_{l-1}+R_l
&
Cache\ but\ Stall
\\[5pt]
\hat I_l\ge C_{l-1}+R_l
&
Recompute
\end{cases}
}
\]

整个系统最终可以理解为：

```text
SSD State + KV Size
        │
        ▼
   XGBoost Predictor
        │
        ▼
Predicted I/O Latency Î
        │
        ▼
┌────────────────────────────┐
│ Î <= C                     │ → Fully Hidden → LOAD
│ C < Î < C + R              │ → Cache but Stall → LOAD
│ Î >= C + R                 │ → Local RECOMPUTE
└────────────────────────────┘
```

其最核心的理论结果可以概括为：

\[
\boxed{
\mathcal B_{\mathrm{hide}}:
I=C
}
\]

\[
\boxed{
\mathcal B_{\mathrm{recomp}}:
I=C+R
}
\]

所有具体的 SSD Pressure、KV Size、Prefix Length Phase Diagram，本质上都是将：

\[
I=f_{\mathrm{SSD}}(D,x)
\]

映射到这两条基本边界之后得到的不同状态空间投影。