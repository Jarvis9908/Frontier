# Phase 3：query / check / diff CLI — 详细设计与实施方案

> 状态：已实施完成（2026-08-01 验收通过）
> 日期：2026-08-01
> 上游依赖：Phase 0（统一 trace 数据模型）、Phase 1（标准格式导出）
> 定位：把 trace 从“肉眼看”变成“自动问、自动验、自动对比”

## 1. 阶段目标

在 `frontier.trace` 下新增三个子命令，全部读取现有的 `frontier_trace.jsonl`，
不新增采集成本：

```bash
python -m frontier.trace query <run_dir|trace_file> "<SQL>" [options]
python -m frontier.trace check <run_dir|trace_file> [options]
python -m frontier.trace diff <runA> <runB> [options]
```

1. **query**：trace 灌入 SQLite，用 SQL 按任意维度查询（请求/stage/算子/事件），
   输出文本表格 / JSON / CSV，可脚本化、可复现。
2. **check**：自动校验 trace 不变量（父子链、因果闭合、时间单调、指标一致性），
   违规时输出规则 ID 与具体记录，人为破坏或逻辑回归时直接报错。
3. **diff**：对比两次运行的算子聚合、事件序列、请求延迟分布，指出行为变化点。

## 2. 目标验证效果（本阶段验收）

| # | 验收动作 | 预期结果 |
|---|---------|---------|
| V1 | 对现有 16 个验收 trace 跑 `check` | 全部 PASS（error 级规则）；人为改坏 trace 时按规则 ID 报错 |
| V2 | `query` 典型 SQL（请求 stage、算子热点、事件因果） | 结果与 JSONL 手算一致；74MB trace 查询 ≤ 5s |
| V3 | `diff` 同 trace 对比 | 零差异；删除/篡改事件后精确指出首个分叉点 |
| V4 | 多模型/多模式 | dense/MoE/PDD/online/offline、空 trace 均不崩溃、结果合理 |
| V5 | CLI 错误处理 | 坏 SQL、缺文件、非 SELECT 语句均 exit 2 并给出可读错误 |
| V6 | 性能 | 74MB trace 建库 ≤ 60s（有缓存后 ≤ 5s）；check ≤ 30s；diff ≤ 60s |

## 3. 数据模型（SQLite schema）

### 3.1 库与缓存

- 默认库路径：`<trace_dir>/export/frontier_trace.sqlite3`。
- 缓存策略：库文件存在且 `mtime >= trace 文件 mtime` 时直接复用；
  `--rebuild` 强制重建。
- 建库为纯 INSERT 批量事务，`PRAGMA journal_mode=OFF; synchronous=OFF` 提速。

### 3.2 表结构

```sql
CREATE TABLE meta (
  key TEXT PRIMARY KEY,           -- run_id / created_at / sys_arch /
  value TEXT                      -- simulation_mode / clusters(JSON)
);

CREATE TABLE spans (
  span_id        TEXT PRIMARY KEY,
  kind           TEXT NOT NULL,   -- REQUEST/STAGE/OP/COMM/TRANSFER
  name           TEXT NOT NULL,
  cluster        TEXT,
  replica_id     INTEGER,
  batch_id       INTEGER,
  stage_id       INTEGER,
  layer_id       INTEGER,
  ts_ms          REAL NOT NULL,   -- ts(秒)*1000
  dur_ms         REAL NOT NULL,
  end_ms         REAL NOT NULL,   -- ts_ms + dur_ms
  parent_span_id TEXT,            -- NULL 表示根
  target_cluster TEXT,            -- TRANSFER 使用
  request_ids    TEXT,            -- 以 | 连接（便捷查询）
  status         TEXT,
  attrs_json     TEXT             -- 原始 attrs（可用 json_extract 查询）
);

CREATE TABLE span_requests (      -- 归一化：span ↔ 请求 多对多
  span_id    TEXT NOT NULL,
  request_id TEXT NOT NULL,
  PRIMARY KEY (span_id, request_id)
);

CREATE TABLE events (
  event_id           INTEGER PRIMARY KEY,
  event_type         TEXT NOT NULL,
  ts_ms              REAL NOT NULL,
  producer_event_id  INTEGER,     -- NULL 表示无
  produced_ids_json  TEXT,        -- JSON 数组
  handle_duration_ms REAL,
  attrs_json         TEXT
);

CREATE TABLE event_edges (        -- 归一化：因果边
  producer_event_id INTEGER NOT NULL,
  produced_event_id INTEGER NOT NULL,
  PRIMARY KEY (producer_event_id, produced_event_id)
);

CREATE INDEX idx_spans_kind      ON spans(kind);
CREATE INDEX idx_spans_name      ON spans(name);
CREATE INDEX idx_spans_cluster   ON spans(cluster, replica_id);
CREATE INDEX idx_spans_ts        ON spans(ts_ms);
CREATE INDEX idx_spans_parent    ON spans(parent_span_id);
CREATE INDEX idx_events_type     ON events(event_type);
CREATE INDEX idx_events_ts       ON events(ts_ms);
CREATE INDEX idx_edges_produced  ON event_edges(produced_event_id);
```

时间统一存毫秒（与 HTML 报告编码一致）；`attrs_json` 保留原始 JSON，SQLite 内置
`json_extract` 可直接查（如 `json_extract(attrs_json,'$.num_tokens')`）。

## 4. 命令参数

### 4.1 query

```bash
python -m frontier.trace query <run_dir|trace_file> "<SQL>" \
    [--db PATH] [--rebuild] [--format table|json|csv] [--limit N]
```

- 只允许 `SELECT` 开头（大小写不敏感、允许注释/换行）；其他语句 exit 2。
- `--format table` 自动列宽文本表；`json` 输出 `{columns, rows}`；
  `csv` 输出标准 CSV（stdout）。
- `--limit` 默认 200，超出提示“结果截断，使用 --limit 0 查看全部”。

示例（基于真实字段）：

```sql
-- 某请求的 stage 耗时
SELECT name, ts_ms, dur_ms FROM spans
WHERE kind='STAGE' AND request_ids LIKE '%5%' ORDER BY ts_ms;

-- 算子热点
SELECT name, COUNT(*) AS n, ROUND(SUM(dur_ms),2) AS total_ms
FROM spans WHERE kind IN ('OP','COMM') GROUP BY name ORDER BY total_ms DESC LIMIT 10;

-- 事件因果链：谁产生了 GlobalScheduleEvent
SELECT e.event_id, p.event_type AS producer
FROM events e LEFT JOIN events p ON p.event_id = e.producer_event_id
WHERE e.event_type='GlobalScheduleEvent';

-- attrs JSON 查询：所有 num_tokens>512 的 stage
SELECT span_id, json_extract(attrs_json,'$.num_tokens') AS tokens
FROM spans WHERE kind='STAGE' AND json_extract(attrs_json,'$.num_tokens') > 512;
```

### 4.2 check

```bash
python -m frontier.trace check <run_dir|trace_file> \
    [--db PATH] [--rebuild] [--rules r1,r2,...] [--skip-rules r3,...]
    [--strict] [--show N] [--json]
```

- 规则 ID 见 §5；`--strict` 把 warn 级规则升级为失败。
- 退出码：0 = 全部通过；1 = 存在失败；2 = 用法/加载错误。
- 输出每条规则一行 `PASS [rX] 名称` 或
  `FAIL [rX] 名称: 说明 (N 处违规)`，违规明细默认前 5 条（`--show` 调整）。

### 4.3 diff

```bash
python -m frontier.trace diff <runA> <runB> \
    [--db-a PATH] [--db-b PATH] [--rebuild] [--top N] [--json]
```

输出五个小节（§6），`--top` 控制算子差异条数（默认 20）。
退出码：0 = 正常完成；1 = 加载/比较出错；2 = 用法错误。

## 5. check 规则清单

| ID | 级别 | 规则 | 说明 |
|---|------|------|------|
| r1 | error | meta_present | trace 首行为合法 meta |
| r2 | error | span_id_unique | span_id 无重复 |
| r3 | error | parent_exists | OP/COMM 的 parent_span_id 指向存在的 span |
| r4 | error | parent_is_stage | OP/COMM 的父 span kind 为 STAGE |
| r5 | warn | child_within_parent | op/comm 时间包含在父 stage 时间范围内（容忍 1e-6 ms 量化误差） |
| r6 | error | event_id_unique | event_id 无重复 |
| r7 | error | producer_exists | producer_event_id 指向存在的事件 |
| r8 | error | produced_exists | produced_event_ids 全部存在 |
| r9 | error | causality_closure | event_edges 与 produced_ids_json 双向一致（条数+端点） |
| r10 | error | event_time_non_decreasing | 按文件顺序事件 ts 单调不减（仿真按时间序处理） |
| r11 | warn | produced_time_ge_producer | 被产生事件时间 ≥ 产生者时间 |
| r12 | error | request_span_present | span 中出现的每个请求 ID 都有 REQUEST span |
| r13 | warn | request_attrs_complete | REQUEST span 含 ttft_ms/tpot_ms/completed_at |
| r14 | warn | dur_non_negative | 所有 span dur_ms ≥ 0 |
| r15 | warn | metrics_consistency | trace 统计（请求数、TTFT p50）与 system_metrics.json 一致（存在时，±2% 容忍） |

空 trace 的“无违规”判定：计数类规则自然通过（无数据即无违规），
meta_present 仍必须通过。

## 6. diff 输出设计

```
== 概览 ==
runA: <路径>  spans=69935 events=32276 requests=32 range=510.03~13714.91ms
runB: <路径>  spans=69935 events=32276 requests=32 range=510.03~13714.91ms

== span 计数（按 kind）==
kind      A      B    Δ
REQUEST   32     32    0
STAGE   5358   5358    0
OP     53829  53829    0

== 算子聚合差异（按 |Δtotal_ms| 排序，top 20）==
name                    countA countB totalA_ms totalB_ms  Δ%
attn_pre_proj            5358   5358   4110.9    3720.1  -9.5%

== 事件序列 ==
类型计数: RequestArrivalEvent 32 -> 32 ...
首个分叉: 第 1523 个事件
  ... ReplicaScheduleEvent #1521
  ... BatchStageArrivalEvent #1522
  A: GlobalScheduleEvent   #1523  t=...
  B: ClusterScheduleEvent  #1523  t=...

== 请求延迟 ==
metric     A(p50)   B(p50)   Δ
TTFT ms    178.4    203.1   +13.9%
TPOT ms      3.6      3.6     0.0%
E2E  ms    790.8    812.2    +2.7%
```

- 算子差异按 `|Δtotal_ms|` 排序；`Δ%` 分母为 0 时显示 `new/removed`。
- 事件首分叉按 `(ts_ms, event_id)` 双序列同步扫描。
- `--json` 输出同结构的机器可读对象。

## 7. 实施计划与子阶段验收

| 子阶段 | 内容 | 验收 |
|-------|------|------|
| 3.1 | SQLite loader + 缓存（schema、索引、mtime 失效、--rebuild） | 74MB trace 建库 ≤ 60s；二次加载 ≤ 5s；表计数与 JSONL 一致 |
| 3.2 | query 子命令（SELECT 校验、三种输出、--limit） | 典型 SQL 与手算一致；坏 SQL/非 SELECT exit 2 |
| 3.3 | check 规则引擎（规则注册、级别、过滤、--strict、--json） | 16 个 trace 全 PASS；3 个人为损坏用例按预期规则失败 |
| 3.4 | diff 子命令（五小节输出、首分叉、--json） | 同 trace 零差异；篡改用例精确报出差异 |
| 3.5 | CLI 接线 + 文档 + 单测 | `frontier.trace` 三个子命令可用；单测全绿 |
| 3.6 | 验收矩阵（§8） | V1–V6 全部通过 |

## 8. 验收矩阵（多模型/多模式）

| 场景 | 数据 | 预期 |
|------|------|------|
| co-location dense offline | 4 个新验收 trace | query/check/diff 正常 |
| co-location dense online（74MB prod-like） | 主场景 | 建库/查询性能达标（V6） |
| co-location MoE offline | trace_acc_moe | check 全 PASS，算子集合含 MoE 算子 |
| PDD dense / MoE offline | 双 cluster + TRANSFER | check 全 PASS，diff 可比较 |
| 11 模型矩阵（deepseek_v3/llama 系列/mixtral/qwen 系列/step2mini） | trace-phase0 | 全部 check PASS |
| 空 trace（仅 meta） | qwen3_a3b_30b_moe / step_moe_noquant_small | check PASS（r1 通过，其余自然通过） |
| 损坏用例 1：OP 引用缺失 parent | 手工构造 | r3 FAIL |
| 损坏用例 2：事件 producer 悬空 / produced 缺失 | 手工构造 | r7/r8 FAIL |
| 损坏用例 3：事件时间回退 / 删除中间事件 | 手工构造 | r10 FAIL；diff 首分叉精确 |

## 9. 风险与对策

| 风险 | 对策 |
|------|------|
| 建库耗时影响体验 | mtime+size 缓存、批量事务、默认缓存路径 |
| attrs 结构差异导致 JSON 查询报错 | attrs_json 原样存储，查询失败只影响该 SQL，给出 json 错误提示 |
| diff 阈值/分母为零 | Δ% 显示 new/removed；比较只做统计展示，不自动判对错 |
| check 误报（如并行算子超出父 stage） | 涉及时间包含的规则定为 warn，--strict 可选升级 |

## 10. 验收结果（2026-08-01）

| # | 验收动作 | 结果 |
|---|---------|------|
| V1 | 17 个验收 trace 全量 check | 全部 PASS（无 FAIL/WARN）；3 个人为损坏用例按预期规则失败（单测覆盖 r3/r7/r8/r10、strict 升级） |
| V2 | query 典型 SQL | 与 JSONL 手算一致；74MB 生产 trace 缓存后查询 0.1s（目标 ≤5s） |
| V3 | diff | 同 trace 零差异；篡改（删事件 30、改算子时长）精确指出首个分叉 index 29 与算子 +6.2% |
| V4 | 多模型/多模式 | dense/MoE co-location、PDD dense/MoE、11 模型矩阵、空 trace、74MB 生产 trace 全部通过 |
| V5 | CLI 错误处理 | 坏 SQL/非 SELECT/缺文件/未知规则均 exit 2 |
| V6 | 性能 | 74MB trace 建库 2.38s（目标 ≤60s）；缓存后秒开；check 全量 17 个 trace 约 5s |

### 实现中发现并修复的问题

- `event_id INTEGER PRIMARY KEY` 是 SQLite rowid 别名，`ORDER BY rowid`
  得到的是事件创建顺序而非处理顺序，导致 r10 误报。已在 events 表增加
  `seq` 插入序号列（schema v2），r10 按 `seq` 校验。
- 同一目录下多个 trace 文件共用默认缓存路径会导致 diff 复用错误缓存，
  默认库名已按 trace 文件名区分。

## 11. 测试 / CI 集成（2026-08-01）

把 check 接进现有流程，分两层：

1. **pytest 集成**：`test_trace_structured_run.py` 新增用例——跑小仿真后自动
   调用 `run_checks`，断言全部 PASS（含 r15 与 system_metrics.json 一致性）。
   以后 `pytest` 即覆盖“仿真 → trace 体检”闭环。
2. **仿真运行后自动 check**：新增两个 MetricsConfig 开关：
   - `enable_structured_trace_check`（默认 False）：仿真写完 trace 并完成
     metrics 输出后，自动运行全部规则，结果写到 `<run_dir>/trace_checks.json`；
   - `structured_trace_check_fail_on_error`（默认 False）：True 时若有 error
     级违规，仿真以非零退出（metrics 输出不受影响）。

用法：

```bash
python -m frontier.main ... --metrics_config_enable_structured_trace \
    --metrics_config_enable_structured_trace_check \
    --metrics_config_structured_trace_check_fail_on_error
```

CI 说明：仓库目前没有 CI 配置文件；pytest 层已接入，将来配置 GitHub Actions /
GitLab CI 时直接跑 `pytest tests/unit/test_trace_structured_run.py` 即可覆盖。
