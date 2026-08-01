# Phase 1 详细设计与实施方案 —— 标准格式导出

> 状态：已完成（2026-08-01 验收通过）  
> 日期：2026-08-01  
> 上级计划：[trace-debug-visibility-plan.md](./trace-debug-visibility-plan.md)  
> 前置：Phase 0 已交付统一 `frontier_trace.jsonl`（span 树 + 事件因果 + 请求生命周期）。

## 0. 验收结果（2026-08-01）

### 自动化

```text
tests/unit/test_trace_export.py + tests/unit/test_trace_structured_run.py
8 passed in 1.52s
```

### 真实 trace 验收（74MB / 102,212 记录，structured_trace_phase0）

```text
python -m frontier.trace export <run_dir> --format all
导出耗时：5.6s（要求 < 60s）✅
```

| 产物 | 大小 | 校验 |
|------|------|------|
| `export/perfetto_trace.json` | 74.0 MB | traceEvents = 102,247（= 4 元事件 + 69,903 X + 64 request b/e + 32,276 瞬时事件），负 dur 0，进程名 4 条（DES Events / Requests / replica0 / replica1）✅ |
| `export/speedscope_trace.json` | 7.4 MB | 2 条 profile（每 replica 一条），O==C==69,903，事件时间有序，14 个 frame；热点 mlp_up_proj(6.0s) > attn_pre_proj(4.1s) > mlp_down_proj(3.6s)，与 ledger/系统指标一致 ✅ |
| `export/spans.csv` | 50.2 MB | 69,935 行 == span 数 ✅ |
| `export/events.csv` | 6.6 MB | 32,276 行 == event 数 ✅ |

手工项：Perfetto 打开 `perfetto_trace.json`（replica/stage 分轨、可按算子搜索）；
Speedscope 打开 `speedscope_trace.json`（火焰图）——结构校验已通过，浏览器渲染待用户目检。

## 1. 目标与范围

### 1.1 目标

把统一结构化 trace 导出为业界标准格式，一行命令即可在浏览器中查看：

1. **Chrome Trace Format v2（Perfetto）**：完整层级时间线（request / stage / op），可搜索、可缩放；
2. **Speedscope**：火焰图，一眼定位热点算子；
3. **CSV**：span 明细 + 事件明细，便于 Excel/脚本继续分析；
4. CLI：`python -m frontier.trace export <run_dir|trace_file> [--format ...] [--output ...]`。

### 1.2 范围（做）

- `frontier/trace/export/` 三个 exporter + 一个 run 级导出编排函数；
- `frontier/trace/__main__.py` CLI（本次只实现 `export` 子命令，为后续 report/query/check/diff 留出框架）；
- 输入解析：自动识别 run 目录下的 `frontier_trace.jsonl`，也支持直接给 trace 文件路径；
- 单元测试 + 真实大 trace 验收（74MB / 10 万记录）。

### 1.3 非目标（本阶段不做）

- HTML 报告与交互回放（Phase 2）；
- SQLite 查询 / 不变量 check / diff（Phase 3）；
- 旧格式（`op_traces.jsonl` / `event_trace.json` / ledger）的直接导入导出（统一 trace 是唯一输入源）；
- PDD 多集群 pid 布局优化（导出参数已含 cluster，暂按 replica 分轨，PDD 验证放到 PDD 相关阶段）。

## 2. 格式映射设计

### 2.1 Chrome Trace Format v2（Perfetto）

顶层结构：`{"traceEvents": [...], "displayTimeUnit": "ms"}`。

时间换算：仿真秒 → 微秒（`ts = s * 1e6`）；毫秒 → 微秒（`dur = ms * 1e3`）。

| trace 记录 | Chrome trace 事件 | pid / tid | 说明 |
|-----------|-----------------|-----------|------|
| STAGE / OP / COMM span | `ph:"X"` 完整事件 | pid = replica_id，tid = stage_id（per-layer 时 tid = layer_id） | `cat` = span kind 小写；`name` = span name；`args` 带 `span_id`、`parent_span_id`、`batch_id`、`request_ids`、`cluster` 及 span attrs |
| REQUEST span | `ph:"b"` + `ph:"e"` 异步事件 | id = `req:<id>`（异步轨道） | `cat:"request"`，`args` 带请求生命周期数据 |
| EVENT record | `ph:"i"` 瞬时事件 | pid = `-1`（DES 事件轨道），tid = 0 | `name` = event_type，`args` 带 event_id / producer / produced / attrs |
| 轨道命名 | `ph:"M"` 元事件 | pid 对应 | `name:"process_name"` / `"thread_name"`，Perfetto 中显示轨道名 |

输出前按 `(ts, pid, tid)` 排序，保证 Perfetto 渲染稳定。

### 2.2 Speedscope

Evented profile，单位毫秒：

```json
{
  "shared": {"frames": [{"name": "..."}, ...]},
  "profiles": [
    {"type": "evented", "name": "replica:<id>", "unit": "milliseconds",
     "startValue": 0, "endValue": <max_ts_ms>,
     "events": [{"type": "O", "at": ts_ms, "frame": idx}, ...]}
  ]
}
```

- 每个 (cluster, replica) 一条 profile（火焰图一根线程轨道）；
- 只导出 STAGE / OP / COMM span，按 `ts` 排序后开/关嵌套（span 在同一 replica 上不重叠，天然合法）；
- frame name = `span.name`，帧去重；`at` = `ts * 1000`（秒 → 毫秒），关闭事件 `at` = `(ts + dur/1000) * 1000`；
- REQUEST / EVENT 不进入火焰图。

### 2.3 CSV

- `spans.csv`：`span_id, parent_span_id, kind, name, ts_s, dur_ms, cluster, replica_id, stage_id, layer_id, batch_id, request_ids, target_cluster, status, attrs_json`；
- `events.csv`：`event_id, time_s, event_type, producer_event_id, produced_event_ids, handle_duration_ms, attrs_json`；
- `request_ids` / `produced_event_ids` 用 `|` 连接，`attrs_json` 为紧凑 JSON 字符串。

## 3. CLI 设计

```text
python -m frontier.trace export <run_dir | trace_file>
                                [--format perfetto|speedscope|csv|all]  (默认 all)
                                [--output <dir>]                        (默认输入旁 export/)
```

- 位置参数是 run 目录（含 `frontier_trace.jsonl`）或 trace 文件路径；
- 输出文件：`perfetto_trace.json`、`speedscope_trace.json`、`spans.csv`、`events.csv`（按 format 子集）；
- 退出码：成功 0；输入缺失/格式非法 2（与 `frontier.main` 的 release guard 风格一致）；
- 实现为 `frontier/trace/__main__.py` 的 `main(argv=None)`，便于测试直接调用。

## 4. 文件改动清单

### 新增

| 文件 | 内容 |
|------|------|
| `frontier/trace/__main__.py` | argparse：`export` 子命令（预留 report/query/check/diff） |
| `frontier/trace/export/__init__.py` | `export_run(run_dir_or_trace, formats, output_dir)` 编排函数 |
| `frontier/trace/export/perfetto.py` | `to_perfetto(records) -> dict` |
| `frontier/trace/export/speedscope.py` | `to_speedscope(records) -> dict` |
| `frontier/trace/export/csv.py` | `write_spans_csv(records, path)` / `write_events_csv(records, path)` |
| `tests/unit/test_trace_export.py` | 合成 fixture 的格式断言 |

### 修改

| 文件 | 改动 |
|------|------|
| `frontier/trace/io.py` | 增加 `resolve_trace_path(run_dir_or_trace)` 辅助函数 |
| `tests/unit/test_trace_structured_run.py` | 追加：dummy 运行后调用 `export_run`，校验产物存在且计数正确 |

## 5. 实施步骤

| # | 任务 | 完成标志 |
|---|------|---------|
| 1 | `resolve_trace_path` + 输入校验 | 目录/文件两种输入都能解析，缺失时报错清晰 |
| 2 | perfetto exporter | 合成 fixture 断言：X 事件 ts/dur/pid/tid/cat/args 正确、request 异步 b/e 成对、event 瞬时事件、进程名元事件 |
| 3 | speedscope exporter | 断言：profile 数量、事件开/关平衡、按时间排序、帧去重 |
| 4 | csv exporter | 断言：列名、行数、列表字段 `|` 连接 |
| 5 | `export_run` 编排 + CLI | `--format` 子集生效；输出目录自动创建；非法输入 exit 2 |
| 6 | 测试补全 | 单元 + 集成测试全绿 |
| 7 | 真实验收（第 6 节） | 验收清单全过 |

## 6. 验收流程

### 6.1 自动化

```bash
python -m pytest tests/unit/test_trace_export.py tests/unit/test_trace_structured_run.py -q
```

### 6.2 真实 trace 验收（74MB / 102,212 记录）

```bash
python -m frontier.trace export outputs/examples/co-location/online-prod/llama2_7b_dense_example/online_serving/structured_trace_phase0
```

验收项：

1. 导出总耗时 < 60s；
2. `perfetto_trace.json`：`traceEvents` 数量 = span 数（X+b/e 按 1 计）+ event 数 + 元事件数；JSON 结构合法、无负 dur；
3. `speedscope_trace.json`：每个 replica 一条 profile，开/关事件数相等且时间单调；
4. `spans.csv` / `events.csv`：行数 = span / event 数；
5. 手工：Perfetto 打开后能看到按 replica/stage 分轨的时间线并可搜索算子；Speedscope 打开后火焰图热点与 `summary_op_family_share` 一致（mlp_up_proj 等）。

## 7. 风险与回滚

| 风险 | 缓解 |
|------|------|
| 74MB trace 导出内存/耗时 | 单次遍历 + 排序仅在 perfetto 内做；若超时再分块 |
| pid 冲突（多集群） | 本阶段 args 保留 cluster；PDD 时改 pid = cluster_index*1000+replica |
| Speedscope 嵌套非法 | span 按 replica 分轨，同一 replica 的 stage/op 时间不重叠（cursor 语义） |

回滚：删除 `frontier/trace/export/`、`__main__.py` 及测试即可，不影响 Phase 0 产物。
