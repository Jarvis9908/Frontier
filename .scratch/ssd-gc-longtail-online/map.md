# SSD GC 长尾时延对在线长上下文推理服务的影响：实验设计方案

> Effort: `ssd-gc-longtail-online`（Local Markdown tracker）
> Status: complete（8/8 票已解决，地图完成）

## Destination

产出一份可执行、可复现的实验设计方案（参数矩阵、在线工作负载、缓存层级、指标、分析路径、报告结构），并用 Frontier 仿真回答两个问题：

1. 频繁 SSD GC 长尾时延是否会使整体在线推理服务从“个别请求劣化”演变为“整体不可用”；
2. 降低极端时延幅度（100→10 ms）、降低极端概率（5e-4→1e-4）、两者同时优化，分别带来多少收益；若 GC 已优化到不可再优化，等待/重算决策能否补回剩余损失。

方案范围：DeepSeek-V4-Pro（64 NPU）与 Kimi-K3（128 NPU）昇腾 950PR 配平集群、在线模式、prompt 长度 32K–1M、Prefix Cache、RPS 远端池化存储 + layerwise 异步 load、CPU(DRAM) 对照组；输出定性 + 定量报告、数据表、图，以及可定位仿真过程的 trace 调试产物。

## Notes

- 域：LLM 推理离散事件仿真 + 存储 GC 长尾时延研究。
- 每次会话应查阅：`docs/roadmap/ssd-gc-long-tail-latency-design.md`、`docs/roadmap/rps-multi-level-cache-design.md`、`docs/roadmap/layerwise-kv-load-design.md`、`docs/roadmap/deepseek-v4-kimi-k3-simulation-design.md`、`docs/experiments/ssd_gc_comparison.md`、`docs/roadmap/trace-debug-visibility-plan.md`。
- 所有 `gc_*` 参数均为 theory-only（未标定真实 SSD）；结论标注“机制与趋势级”，获得实测数据后可替换参数升级为标定级。
- 对照实验采用同 seed / 同 trace 的配对设计；随机 GC 需多 seed 取分布。
- 调试产物沿用 `python -m frontier.trace` 的 check / export(perfetto) / query / diff。
- 本地 tracker 约定：地图为 `map.md`，票为 `issues/NN-<slug>.md`；未解决的票不写入地图正文。

## Decisions so far

- [目标与成功判据](issues/01-目标和成功判据.md) —— TTFT SLO 按长度分档（32K≤2s / 128K≤4s / 512K≤8s / 1M≤12s）；整体不可用 = p99 违规率>10%（或 p95>5%）或吞吐<无 GC 基线 70%；阈值留灵敏度确认。
- [在线工作负载设计](issues/02-在线工作负载设计.md) —— 长度四档离散+混合校验；命中率 0/50/80/95% 按介质裁剪；4K 系统提示词+文档前缀+独有后缀+Zipf 热度；Poisson+Gamma 敏感性，利用率 50/75/90%，QPS 标定后配对复用；主矩阵 periodic 固定 GC 频率+write_volume 真实对照；block_size=128 trace 生成器。
- [缓存层级与命中介质矩阵](issues/03-缓存层级与命中介质矩阵.md) —— 三臂对照定稿（RPS-GC / RPS-noGC / CPU-local）；每域 CPU 1TB（V4×8、K3×16）；CPU 带宽 V4=256、K3 按验收校准；rdma 主 + staged 对照；GPU 命中独立臂 + 全层级 run 都要。
- [GC场景参数化](issues/04-GC场景参数化.md) —— 新增 mixture stall 模式（`gc_extreme_stall_ms` + `gc_extreme_probability`）；极端概率=单次 I/O 口径，M=总 stall；四档映射 100/5e-4、10/5e-4、100/1e-4、10/1e-4；periodic 每 run 10/30/100 次 + write_volume 1/5/20/100 GB 对照；主配置 1 服务器 + 4 服务器相位敏感性。
- [指标与GPU气泡量化](issues/05-指标与GPU气泡量化.md) —— bubble 定义 = 逐层 compute wait（exposed_load = Σ max(0,L_i−T_i)）；聚合请求级→场景级分位→bubble_rate（replica-/NPU-seconds）；GC 归因 = 直接 + 配对差值；v1 不做 store 传导；新增 per-server GC 热力图与请求级时间线缩略图。
- [等待/重算决策策略](issues/06-等待重算决策策略.md) —— 重算规则 = 预测 load 时间 > 重算共享前缀 compute 时放弃加载；v1 全量重算 + KV 写回；版本 v0 wait-only → v1 oracle（上界）→ v2 observable（gc_free_at）→ v3 layer-abort 敏感性；恢复比例 = (wait−policy)/(wait−noGC) + SLO + bubble + 吞吐；主评估整体优化档 + baseline 敏感性。
- [实验矩阵与预算](issues/07-实验矩阵与预算.md) —— 四阶段约 410 runs（Phase 0 ~10 / Q1 宽扫描 ~200 + 聚焦 ~60 / Q2 ~66 / 策略 ~78）；宽 1 seed + 聚焦 3 seeds；红线 48 CPU·小时、4 worker；请求量 500/500/200/50–100；全量 trace 仅关键 run；driver + 分析脚本执行编排。
- [报告与交付物结构](issues/08-报告与交付物结构.md) —— 报告 9 节 + 3 附录、纯中文、落点 docs/experiments/；图表清单确认；每个场景抽样典型 run 导出 Perfetto；完整设计方案文档已产出。

## Not yet specified

（无。地图已走完；真实 SSD 硬件标定属于 out-of-scope 的独立后续 effort。）

## Out of scope

- `pd-disaggregation` / `pd-af-disaggregation`、`sglang`、`collective_sim` 后端、真实 GPU profiling。
- 真实 SSD 硬件标定与外部 FTL 仿真器接入（留作后续标定 effort）。
- 非昇腾设备、以 offline 模式为主的研究（offline 仅用于机制验证）、多副本集群扩缩容、KV 驱逐策略算法对比。
