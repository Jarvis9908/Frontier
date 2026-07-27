#!/usr/bin/env python3
"""GC 仿真追踪工具 — 详细记录 SSD GC 发生时推理仿真的每个事件和状态变化。

在 SSD GC 发生的仿真运行中，此脚本通过注入 tracing hooks 详细追踪：
- SSDTier 状态机（write_counter, busy/idle, IO queue, GC fire/release）
- KV-tier 传输事件（Load Start/End, Store Start/End）
- GC 事件（GCStartEvent, GCEndEvent）
- Request 生命周期（prefill 完成）

输出：
1. 控制台：带时间戳的彩色事件时间线
2. gc_trace_events.jsonl：结构化事件日志（每行一个 JSON）
3. request_metrics.csv：请求级别延迟分解（frontier 原生输出）

用法：
  cd E:\\code\\llm_simulator\\Frontier
  export PYTHONPATH=$PWD
  export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1

  # 基础 trace
  python scripts/trace_gc_simulation.py

  # 指定 seed 和输出目录
  python scripts/trace_gc_simulation.py --seed 42 --output outputs/my_trace

  # 调整 GC 参数（更频繁触发、更长尾）
  python scripts/trace_gc_simulation.py --gc-op-factor 0.01 --gc-sigma 3.0

  # 只分析已有的 trace 数据（不重新运行）
  python scripts/trace_gc_simulation.py --analyze-only outputs/gc_trace/gc_trace_s42
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
TRACE_FIXTURE = REPO / "examples" / "fixtures" / "multi_tier_gc_probe_trace.csv"
HOOKS_FILE = Path(__file__).resolve().parent / "_gc_trace_hooks.py"
PYTHON = sys.executable


# ── ANSI 颜色 ─────────────────────────────────────────────────────────────
class Color:
    GC = "\033[1;31m"       # 红色粗体
    STORE = "\033[1;33m"     # 黄色粗体
    LOAD = "\033[1;34m"      # 蓝色粗体
    REQ = "\033[1;32m"       # 绿色粗体
    SSD = "\033[1;35m"       # 紫色粗体
    EVENT = "\033[1;36m"     # 青色粗体
    WARN = "\033[1;91m"      # 亮红
    RESET = "\033[0m"
    DIM = "\033[2m"
    _disabled = False

    @classmethod
    def disable(cls):
        cls._disabled = True

    @classmethod
    def c(cls, color: str, text: str) -> str:
        if cls._disabled:
            return text
        return f"{getattr(cls, color, '')}{text}{cls.RESET}"


def _c(color: str, text: str) -> str:
    return Color.c(color, text)


# ── 时间线打印 ────────────────────────────────────────────────────────────
def _fmt_t(sim_time_s: float) -> str:
    """格式化模拟时间。"""
    if sim_time_s < 0:
        return f"T-{-sim_time_s * 1000:.3f}ms"
    return f"T+{sim_time_s * 1000:9.3f}ms"


def print_timeline(events: list[dict], max_lines: int = 300):
    """打印人类可读的彩色事件时间线。"""
    if not events:
        print(_c("WARN", "（无事件）"))
        return

    # 过滤掉高频的 SSD_PLAN_IO（太多噪音），但保留 enqueued 的
    interesting = [
        e for e in events
        if e.get("type") != "SSD_PLAN_IO" or e.get("enqueued")
    ]
    interesting.sort(key=lambda e: (e.get("sim_time_s", 0) or 0, e.get("wall_s", 0)))

    printed = 0
    last_sim_t = None

    for evt in interesting:
        if printed >= max_lines:
            remaining = len(interesting) - max_lines
            print(_c("DIM", f"  ... ({remaining} more events omitted)"))
            break

        t = evt.get("type", "?")
        sim_t = evt.get("sim_time_s", 0) or 0

        # 时间间隔标记
        ts_str = _fmt_t(sim_t)
        gap = ""
        if last_sim_t is not None and sim_t - last_sim_t > 0.005:
            gap = _c("DIM", f"  ↑ +{(sim_t - last_sim_t) * 1000:.1f}ms gap")
        last_sim_t = sim_t

        def _ids(evt, key="request_ids"):
            ids = evt.get(key, [])
            if not ids:
                rid = evt.get("request_id")
                return [rid] if rid is not None else []
            return ids

        if t == "GC_FIRE":
            print(_c("GC",
                f"{ts_str} 🔥 GC_FIRE  stall={evt.get('stall_ms', 0):.1f}ms  "
                f"counter={evt.get('write_counter', 0)}/"
                f"threshold={evt.get('threshold', 0)}  "
                f"io_queue={evt.get('io_queue_depth', 0)}  "
                f"stored={evt.get('num_stored_blocks', 0)}"
            ) + gap)
        elif t == "EVENT_GC_START":
            free_at = evt.get("gc_end_time", sim_t)
            print(_c("GC",
                f"{ts_str} 🟡 GC_START  opens, frees at {_fmt_t(free_at)}  "
                f"stall={evt.get('stall_s', 0) * 1000:.1f}ms"
            ) + gap)
        elif t == "EVENT_GC_END":
            print(_c("GC",
                f"{ts_str} 🟢 GC_END  closes  "
                f"queue_was={evt.get('io_queue_depth_before', 0)}  "
                f"counter={evt.get('write_counter', 0)}"
            ) + gap)
        elif t == "GC_ON_END_ENTER":
            delta = evt.get("delta_since_fire", 0)
            thresh = evt.get("threshold", 1)
            print(_c("GC",
                f"{ts_str} 🔓 GC_ON_END  draining queue_depth="
                f"{evt.get('io_queue_depth', 0)}  "
                f"delta={delta}/{thresh}"
                f"{' ≥THRESH→chained' if delta >= thresh else ''}"
            ) + gap)
        elif t == "GC_ON_END_EXIT":
            print(_c("GC",
                f"{ts_str} 🔓 GC_ON_END done  "
                f"released={evt.get('released_ios', 0)} IOs  "
                f"chained={evt.get('chained_gc', False)}  "
                f"busy={evt.get('is_busy', False)}"
            ) + gap)
        elif t == "SSD_RECORD_WRITE":
            print(_c("SSD",
                f"{ts_str} 💾 SSD_WRITE  +{evt.get('write_bytes', 0)}B  "
                f"counter={evt.get('write_counter', 0)}/"
                f"thresh={evt.get('threshold', 0)}  "
                f"gc_fired={'YES' if evt.get('gc_fired') else 'no'}  "
                f"busy={evt.get('is_busy', False)}"
            ) + gap)
        elif t == "SSD_STORE_BLOCKS":
            print(_c("SSD",
                f"{ts_str} 💾 SSD_BLOCKS  +{evt.get('newly_inserted', 0)}"
                f"/-{evt.get('evicted', 0)}  "
                f"stored={evt.get('num_stored', 0)}/"
                f"cap={evt.get('capacity', 0)}"
            ) + gap)
        elif t == "KV_STORE_START":
            rids = _ids(evt)
            print(_c("STORE",
                f"{ts_str} 📤 STORE_START  reqs={rids}  "
                f"bytes={evt.get('total_bytes', 0)}  "
                f"bw_lat={evt.get('latency_s', 0) * 1e6:.1f}us  "
                f"deferred={evt.get('deferred', False)}"
            ) + gap)
        elif t == "KV_STORE_END":
            rids = _ids(evt)
            dur_us = evt.get("duration_s", 0) * 1e6
            print(_c("STORE",
                f"{ts_str} 📥 STORE_END  reqs={rids}  "
                f"duration={dur_us:.1f}us  "
                f"deferred={evt.get('deferred', False)}"
            ) + gap)
        elif t == "KV_LOAD_START":
            print(_c("LOAD",
                f"{ts_str} 📤 LOAD_START  req={evt.get('request_id', '?')}  "
                f"hashes={evt.get('num_hashes', 0)}  "
                f"bw_lat={evt.get('latency_s', 0) * 1e6:.1f}us  "
                f"bg={evt.get('background', False)}"
            ) + gap)
        elif t == "KV_LOAD_END":
            dur_us = evt.get("duration_s", 0) * 1e6
            print(_c("LOAD",
                f"{ts_str} 📥 LOAD_END  req={evt.get('request_id', '?')}  "
                f"duration={dur_us:.1f}us  "
                f"bg={evt.get('background', False)}"
            ) + gap)
        elif t == "REQUEST_PREFILL_COMPLETE":
            print(_c("REQ",
                f"{ts_str} ✅ PREFILL_DONE  req={evt.get('request_id', '?')}  "
                f"tokens={evt.get('num_prefill_tokens', 0)}"
            ) + gap)
        elif t == "SSD_PLAN_IO" and evt.get("enqueued"):
            print(_c("SSD",
                f"{ts_str} ⏳ IO_ENQUEUED  busy=yes  "
                f"queue_depth={evt.get('queue_depth', 0)}"
            ) + gap)
        elif t == "SSD_FINAL_STATE":
            print(_c("SSD",
                f"{ts_str} 🏁 SSD_FINAL  counter={evt.get('write_counter', 0)}  "
                f"stored={evt.get('num_stored_blocks', 0)}/"
                f"cap={evt.get('capacity_blocks', 0)}  "
                f"busy={evt.get('is_busy', False)}"
            ) + gap)
        elif t == "SIM_START":
            print(_c("EVENT", f"{ts_str} 🚀 SIM_START"))
        elif t == "SIM_END":
            print(_c("EVENT", f"{ts_str} 🏁 SIM_END"))

        printed += 1


# ── 摘要分析 ──────────────────────────────────────────────────────────────
def analyze_trace(events: list[dict], metrics_dir: Path) -> dict:
    """解析 trace events 和 request_metrics.csv 生成摘要。"""
    result = {
        "total_events": len(events),
        "gc_fires": [],
        "store_events": [],
        "load_events": [],
        "type_counts": {},
    }

    for evt in events:
        t = evt.get("type", "?")
        result["type_counts"][t] = result["type_counts"].get(t, 0) + 1
        if t == "GC_FIRE":
            result["gc_fires"].append(evt)
        elif t in ("KV_STORE_START", "KV_STORE_END"):
            result["store_events"].append(evt)
        elif t in ("KV_LOAD_START", "KV_LOAD_END"):
            result["load_events"].append(evt)

    # 读取 request_metrics.csv
    csvs = list(metrics_dir.rglob("request_metrics.csv"))
    if csvs:
        import pandas as pd
        result["request_metrics"] = pd.read_csv(csvs[0])

    return result


def print_summary(analysis: dict):
    """打印摘要报告。"""
    print()
    print(_c("EVENT", "═══ Trace 摘要 ═══"))
    print(f"  总事件数: {analysis.get('total_events', 0)}")

    type_counts = analysis.get("type_counts", {})
    if type_counts:
        print("  事件类型分布:")
        for t, c in sorted(type_counts.items()):
            print(f"    {t}: {c}")

    gc_fires = analysis.get("gc_fires", [])
    if gc_fires:
        print(f"\n  🔥 GC 触发 {len(gc_fires)} 次:")
        for i, gf in enumerate(gc_fires):
            print(f"    #{i + 1}: {_fmt_t(gf.get('sim_time_s', 0))}  "
                  f"stall={gf.get('stall_ms', 0):.1f}ms  "
                  f"counter={gf.get('write_counter', 0)}/"
                  f"{gf.get('threshold', 0)}")
    else:
        print(_c("WARN", "\n  ⚠ 未检测到 GC 触发！"))

    store_starts = [e for e in analysis.get("store_events", [])
                    if e.get("type") == "KV_STORE_START"]
    load_starts = [e for e in analysis.get("load_events", [])
                   if e.get("type") == "KV_LOAD_START"]
    print(f"\n  KV Store 次数: {len(store_starts)}")
    print(f"  KV Load 次数:  {len(load_starts)}")

    req_metrics = analysis.get("request_metrics")
    if req_metrics is not None:
        print(f"\n  请求数: {len(req_metrics)}")
        cols = [c for c in ["ttft", "tpot", "e2e_latency",
                             "ttft_kv_tier_load", "tpot_kv_tier_store"]
                if c in req_metrics.columns]
        if cols:
            print(req_metrics[cols].describe().to_string())


# ── 模拟执行 ──────────────────────────────────────────────────────────────
def _build_flags(
    seed: int,
    out_dir: Path,
    run_id: str,
    gc_op_factor: float = 0.05,
    gc_sigma: float = 2.0,
    gc_mu: float | None = None,
) -> list[str]:
    """构建 frontier.main CLI flags。"""
    if gc_mu is None:
        gc_mu = math.log(5.0)

    return [
        "--simulation_mode", "offline",
        "--sys_arch", "co-location",
        "--cc_backend_config_type", "analytical",
        "--cluster_config_num_replicas", "1",
        "--cluster_scheduler_config_type", "sticky_round_robin",
        "--replica_config_model_name", "Llama-3.2-1B-Instruct",
        "--replica_config_attn_tensor_parallel_size", "1",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_scheduler_config_type", "vllm_v1",
        "--vllm_v1_scheduler_config_block_size", "16",
        "--vllm_v1_scheduler_config_num_blocks", "12",
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--vllm_v1_scheduler_config_max_tokens_in_batch", "128",
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", str(TRACE_FIXTURE),
        "--trace_request_generator_config_max_tokens", "128",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms", "1.0",
        "--no-metrics_config_store_plots",
        "--metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--metrics_config_store_request_metrics",
        # Multi-tier: SSD-noGDS baseline (frequent GC)
        "--multi_tier_storage_config_topology", "hbm_ssd",
        "--multi_tier_storage_config_blocks_per_chunk", "1",
        "--multi_tier_storage_config_dram_capacity_gb", "0.0",
        "--multi_tier_storage_config_ssd_capacity_gb", "0.0007",
        "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", "4.0",
        "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", "5.0",
        "--multi_tier_storage_config_host_link_bandwidth_gbps_override", "10.0",
        "--multi_tier_storage_config_ssd_direct_bandwidth_gbps", "20.0",
        "--multi_tier_storage_config_offload_prompt_only",
        "--multi_tier_storage_config_enable_gc",
        "--multi_tier_storage_config_gc_lognormal_mu", str(gc_mu),
        "--multi_tier_storage_config_gc_op_factor", str(gc_op_factor),
        "--multi_tier_storage_config_gc_lognormal_sigma", str(gc_sigma),
        "--multi_tier_storage_config_gc_service_policy_type", "full_block",
        "--no-multi_tier_storage_config_gds_enabled",
        "--multi_tier_storage_config_gc_random_seed", str(seed),
        "--metrics_config_output_dir", str(out_dir),
        "--metrics_config_run_id", run_id,
    ]


def run_trace(
    seed: int = 42,
    out_dir: Optional[Path] = None,
    gc_op_factor: float = 0.05,
    gc_sigma: float = 2.0,
    gc_mu: Optional[float] = None,
    extra_flags: Optional[list[str]] = None,
) -> tuple[Path, str, str]:
    """运行带 trace hooks 的模拟。"""
    if out_dir is None:
        out_dir = REPO / "outputs" / "gc_trace"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"gc_trace_s{seed}"
    trace_out = out_dir / run_id
    trace_out.mkdir(parents=True, exist_ok=True)

    flags = _build_flags(seed, out_dir, run_id, gc_op_factor, gc_sigma, gc_mu)
    if extra_flags:
        flags.extend(extra_flags)

    # 构建 wrapper 脚本：先加载 hooks，再调用 main
    # 使用 PYTHONPATH 让 hooks 能 import frontier
    wrapper_lines = [
        "import sys, os, io",
        "# 强制 UTF-8 输出（Windows GBK 兼容）",
        "sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')",
        "sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')",
        f"sys.path.insert(0, r'{REPO.as_posix()}')",
        # 通过环境变量传递 trace 输出目录（不污染 sys.argv）
        f"os.environ['_GC_TRACE_OUT'] = r'{trace_out.as_posix()}'",
        f"exec(open(r'{HOOKS_FILE.as_posix()}', encoding='utf-8').read())",
        "",
        "# 配置 cluster logging 以显示 GC 日志",
        "from frontier.logger import configure_cluster_logging, set_log_level",
        "set_log_level('debug')",
        "configure_cluster_logging(",
        "    cluster_filter='MONOLITHIC',",
        "    enable_cluster_prefix=True,",
        "    use_short_timestamp=True,",
        "    cluster_event_log_level='ALL',",
        ")",
        "",
        "# 将 CLI flags 注入 sys.argv 供 frontier.main 解析",
        f"sys.argv = ['frontier.main', {', '.join(repr(f) for f in flags)}]",
        "",
        "# 运行模拟",
        "from frontier.main import main",
        "main()",
    ]
    wrapper_code = "\n".join(wrapper_lines)

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "WANDB_DISABLED": "true",
        "VIDUR_DISABLE_WANDB": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    }

    print(_c("EVENT", "═══ GC Trace Simulation ═══"))
    print(f"  Seed:       {seed}")
    print(f"  gc_op_factor:  {gc_op_factor}")
    print(f"  gc_sigma:      {gc_sigma}")
    print(f"  Trace output:  {trace_out}")
    print(f"  Metrics dir:   {out_dir}")
    print(f"  Trace fixture: {TRACE_FIXTURE}")
    print()

    t0 = time.time()
    r = subprocess.run(
        [PYTHON, "-c", wrapper_code],
        cwd=str(REPO),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    elapsed = time.time() - t0

    stdout = r.stdout
    stderr = r.stderr

    if r.returncode != 0:
        print(_c("WARN", f"模拟进程退出码: {r.returncode}"))
        print(_c("WARN", "=== Stderr ===\n" + stderr[-4000:]))
    else:
        print(_c("REQ", f"模拟完成 ({elapsed:.1f}s)"))

    return trace_out, stdout, stderr


# ── 主入口 ─────────────────────────────────────────────────────────────────
def main():
    # Windows: 强制 UTF-8 输出
    if sys.platform == "win32":
        import io as _io
        if hasattr(sys.stdout, "buffer"):
            sys.stdout = _io.TextIOWrapper(
                sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
            )

    ap = argparse.ArgumentParser(
        description="GC 仿真追踪 — 详细追踪 SSD GC 发生时推理仿真的每个细节",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/trace_gc_simulation.py
  python scripts/trace_gc_simulation.py --seed 123
  python scripts/trace_gc_simulation.py --gc-op-factor 0.01 --gc-sigma 3.0
  python scripts/trace_gc_simulation.py --analyze-only outputs/gc_trace/gc_trace_s42
        """,
    )
    ap.add_argument("--seed", type=int, default=42, help="GC RNG seed (默认 42)")
    ap.add_argument("--output", type=str, default=None,
                    help="输出目录 (默认 outputs/gc_trace)")
    ap.add_argument("--gc-op-factor", type=float, default=0.05,
                    help="GC 触发阈值因子 (默认 0.05)")
    ap.add_argument("--gc-sigma", type=float, default=2.0,
                    help="GC stall lognormal sigma (默认 2.0)")
    ap.add_argument("--gc-mu", type=float, default=None,
                    help="GC stall lognormal mu (默认 ln(5)≈1.609)")
    ap.add_argument("--max-timeline", type=int, default=300,
                    help="时间线最大行数 (默认 300)")
    ap.add_argument("--analyze-only", type=str, default=None,
                    help="只分析已有的 trace 目录，不重新运行")
    ap.add_argument("--no-color", action="store_true",
                    help="禁用 ANSI 颜色")
    ap.add_argument("--show-logs", action="store_true",
                    help="显示模拟器的完整 stdout/stderr 日志")
    ap.add_argument("extra_flags", nargs="*",
                    help="传递给 frontier.main 的额外参数 (放在 -- 之后)")

    args = ap.parse_args()

    if args.no_color:
        Color.disable()

    # ── 只分析模式 ────────────────────────────────────────────────────
    if args.analyze_only:
        trace_dir = Path(args.analyze_only)
        events_file = trace_dir / "gc_trace_events.jsonl"
        if not events_file.exists():
            print(_c("WARN", f"未找到 events 文件: {events_file}"))
            sys.exit(1)
        events = []
        with open(events_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        print(_c("EVENT", f"═══ 分析已有 Trace: {trace_dir} ═══"))
        print_timeline(events, args.max_timeline)
        analysis = analyze_trace(events, trace_dir.parent)
        print_summary(analysis)
        return

    # ── 运行 trace ────────────────────────────────────────────────────
    out_dir = Path(args.output) if args.output else REPO / "outputs" / "gc_trace"

    trace_dir, stdout, stderr = run_trace(
        seed=args.seed,
        out_dir=out_dir,
        gc_op_factor=args.gc_op_factor,
        gc_sigma=args.gc_sigma,
        gc_mu=args.gc_mu,
        extra_flags=args.extra_flags if args.extra_flags else None,
    )

    # ── 显示模拟器 GC 相关日志 ────────────────────────────────────────
    if args.show_logs:
        print()
        print(_c("EVENT", "─── 模拟器 GC 相关日志 ───"))
        all_lines = (stdout + "\n" + stderr).split("\n")
        gc_keywords = ("GC", "gc", "KV_TIER", "kv_tier", "below_hit",
                       "SSD", "kv_cache", "TRACE_HOOKS", "ERROR", "Error",
                       "tier_load", "tier_store")
        relevant = [l for l in all_lines
                    if any(kw in l for kw in gc_keywords)]
        for line in relevant[:200]:
            if "GC-START" in line or "GC-END" in line:
                print(_c("GC", line))
            elif "STORE" in line:
                print(_c("STORE", line))
            elif "LOAD" in line:
                print(_c("LOAD", line))
            elif "ERROR" in line or "Error" in line:
                print(_c("WARN", line))
            elif "TRACE_HOOKS_LOADED" in line:
                print(_c("EVENT", "✓ Trace hooks 已加载"))
            else:
                print(_c("DIM", line))
        if len(relevant) > 200:
            print(_c("DIM", f"  ... ({len(relevant) - 200} more lines)"))

    # ── 解析并显示时间线 ──────────────────────────────────────────────
    events = []
    events_file = trace_dir / "gc_trace_events.jsonl"
    if events_file.exists():
        with open(events_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    if events:
        print()
        print(_c("EVENT", f"─── GC 事件时间线 ({len(events)} 个结构化事件) ───"))
        print_timeline(events, args.max_timeline)

        analysis = analyze_trace(events, out_dir)
        print_summary(analysis)
    else:
        print(_c("WARN", "⚠ 未生成 trace events — hooks 可能未加载"))

    # ── 生成 HTML 可视化报告 ──────────────────────────────────────────
    print()
    print(_c("EVENT", "─── 生成可视化报告 ───"))
    try:
        import subprocess as _sp
        vis_script = REPO / "scripts" / "visualize_gc_trace.py"
        _sp.run([PYTHON, str(vis_script), str(trace_dir)],
                cwd=str(REPO), env={**os.environ, "PYTHONPATH": str(REPO)},
                stdout=_sp.PIPE, stderr=_sp.PIPE, timeout=30)
        html_path = trace_dir / "gc_timeline.html"
        if html_path.exists():
            print(_c("EVENT", f"  HTML 报告:     {html_path}"))
        else:
            print(_c("WARN", "  HTML 报告生成失败"))
    except Exception as e:
        print(_c("WARN", f"  (HTML 报告生成跳过: {e})"))

    # ── 输出文件位置 ──────────────────────────────────────────────────
    print()
    print(_c("EVENT", "═══ 输出文件 ═══"))
    print(f"  Trace events:  {events_file}")
    print(f"  HTML 报告:     {trace_dir / 'gc_timeline.html'}")
    csvs = list(out_dir.rglob("request_metrics.csv"))
    if csvs:
        print(f"  Req metrics:   {csvs[0]}")
    chrome_files = list(out_dir.rglob("chrome_trace.json"))
    if chrome_files:
        print(f"  Chrome trace:  {chrome_files[0]}")
        print(f"  在浏览器中打开 chrome://tracing 并加载上述文件即可查看")
    configs = list(out_dir.rglob("config.json"))
    if configs:
        print(f"  Config:        {configs[0]}")


if __name__ == "__main__":
    main()
