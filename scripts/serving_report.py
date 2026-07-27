#!/usr/bin/env python3
"""真实服务场景仿真 + 可视化报告。

用法:
  python scripts/serving_report.py [--seed 42] [--output outputs/serving_report]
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

REPO = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _pp(arr):
    return [str(x) for x in arr]


def run_simulation(
    trace_file: str,
    out_dir: Path,
    run_id: str,
    seed: int = 42,
    extra_flags: list[str] | None = None,
) -> Path:
    """运行仿真, 返回 metrics 目录。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # HBM 容量: 需容纳一个最大 batch 的 KV
    # Prefill max=2048 tokens → 2048/16=128 blocks 最少
    # 使用 256 blocks 留余量
    flags = [
        "--simulation_mode", "online",
        "--sys_arch", "co-location",
        "--cc_backend_config_type", "analytical",
        "--cluster_config_num_replicas", "1",
        "--cluster_scheduler_config_type", "sticky_round_robin",
        "--replica_config_model_name", "Llama-3.2-1B-Instruct",
        "--replica_config_attn_tensor_parallel_size", "1",
        "--replica_config_num_pipeline_stages", "1",
        "--replica_scheduler_config_type", "vllm_v1",
        "--vllm_v1_scheduler_config_block_size", "16",
        "--vllm_v1_scheduler_config_num_blocks", "200",
        "--vllm_v1_scheduler_config_enable_prefix_caching",
        "--vllm_v1_scheduler_config_max_tokens_in_batch", "4096",
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", trace_file,
        "--trace_request_generator_config_max_tokens", "4096",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms", "0.5",
        "--no-metrics_config_store_plots",
        "--metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--metrics_config_store_request_metrics",
        # Multi-tier: SSD-noGDS (frequent GC)
        "--multi_tier_storage_config_topology", "hbm_ssd",
        "--multi_tier_storage_config_blocks_per_chunk", "1",
        "--multi_tier_storage_config_dram_capacity_gb", "0.0",
        "--multi_tier_storage_config_ssd_capacity_gb", "0.05",   # 50MB ≈ 1600 blocks
        "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", "4.0",
        "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", "5.0",
        "--multi_tier_storage_config_host_link_bandwidth_gbps_override", "10.0",
        "--multi_tier_storage_config_ssd_direct_bandwidth_gbps", "20.0",
        "--multi_tier_storage_config_offload_prompt_only",
        "--multi_tier_storage_config_enable_gc",
        "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
        "--multi_tier_storage_config_gc_op_factor", "0.10",
        "--multi_tier_storage_config_gc_lognormal_sigma", "2.0",
        "--multi_tier_storage_config_gc_service_policy_type", "full_block",
        "--no-multi_tier_storage_config_gds_enabled",
        "--multi_tier_storage_config_gc_random_seed", str(seed),
        "--metrics_config_output_dir", str(out_dir),
        "--metrics_config_run_id", run_id,
    ]
    if extra_flags:
        flags.extend(extra_flags)

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "WANDB_DISABLED": "true",
        "VIDUR_DISABLE_WANDB": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    }

    print(f"Running simulation: {run_id}")
    t0 = time.time()
    r = subprocess.run(
        [PYTHON, "-m", "frontier.main", *flags],
        cwd=str(REPO), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
        timeout=600,
    )
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s (rc={r.returncode})")

    if r.returncode != 0:
        print(f"  STDERR: {r.stderr[-2000:]}")
        raise RuntimeError(f"Simulation failed: rc={r.returncode}")

    metrics_dir = out_dir / "llama_3_2_1b_instruct" / "online_serving" / run_id
    return metrics_dir


# ── 可视化报告 ──────────────────────────────────────────────────────────
HTML_REPORT = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Frontier 推理服务仿真报告</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Segoe UI,system-ui,sans-serif;background:#0d1117;color:#c9d1d9;padding:24px;max-width:1400px;margin:0 auto}
h1{color:#58a6ff;font-size:22px;margin-bottom:4px}
h2{color:#58a6ff;font-size:16px;margin:24px 0 12px;border-bottom:1px solid #21262d;padding-bottom:8px}
.sub{color:#8b949e;font-size:13px;margin-bottom:20px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px}
.card .v{font-size:26px;font-weight:700;color:#58a6ff}
.card .l{font-size:11px;color:#8b949e;margin-top:3px}
.card .u{font-size:11px;color:#484f58}
table{width:100%;border-collapse:collapse;font-size:12px;margin:8px 0}
th{background:#161b22;color:#8b949e;text-align:left;padding:6px 10px;border-bottom:1px solid #30363d;font-weight:600}
td{padding:5px 10px;border-bottom:1px solid #0d1117}
tr:nth-child(even) td{background:#161b22}
.flex{display:flex;gap:16px;flex-wrap:wrap}
.chart{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}
.chart canvas{width:100%}
.timeline-row{display:flex;align-items:center;height:22px;margin:1px 0;position:relative}
.timeline-label{width:80px;font-size:10px;color:#8b949e;text-align:right;padding-right:8px;flex-shrink:0}
.timeline-bar-wrap{flex:1;height:16px;background:#0d1117;border-radius:3px;position:relative;overflow:hidden}
.timeline-bar{position:absolute;height:100%;border-radius:3px;min-width:2px}
.timeline-bar.prefill{background:#7ee787;opacity:0.8}
.timeline-bar.decode{background:#a371f7;opacity:0.8}
.timeline-bar.gc{background:#ff7b72;border:1px solid #ff7b72;opacity:0.9}
.timeline-bar.store{background:#d29922;opacity:0.7}
.timeline-bar.load{background:#79c0ff;opacity:0.7}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:11px;margin-bottom:8px}
.legend-i{display:flex;align-items:center;gap:5px}
.legend-s{width:12px;height:12px;border-radius:2px;flex-shrink:0}
</style>
</head>
<body>
<h1>Frontier 推理服务仿真报告</h1>
<div class="sub">$subtitle</div>

<h2>1. 仿真场景</h2>
<div class="grid4">
  <div class="card"><div class="v">$n_requests</div><div class="l">总请求数</div></div>
  <div class="card"><div class="v">$completed</div><div class="l">完成请求</div><div class="u">$completion_rate%</div></div>
  <div class="card"><div class="v">$duration_ss</div><div class="l">仿真时长</div></div>
  <div class="card"><div class="v">$rps</div><div class="l">请求吞吐 (req/s)</div></div>
</div>
<div class="grid4" style="margin-top:12px">
  <div class="card"><div class="v">$total_tokens</div><div class="l">总处理 Token</div></div>
  <div class="card"><div class="v">$prefill_min-$prefill_max</div><div class="l">Prefill 范围 (tokens)</div></div>
  <div class="card"><div class="v">$decode_min-$decode_max</div><div class="l">Decode 范围 (tokens)</div></div>
  <div class="card"><div class="v">$tps</div><div class="l">Token 吞吐 (tok/s)</div></div>
</div>

<h2>2. 延迟分布</h2>
<table>
  <tr><th>指标</th><th>Mean</th><th>P50</th><th>P90</th><th>P99</th><th>Max</th><th>Unit</th></tr>
  <tr><td>TTFT</td><td>$ttft_mean</td><td>$ttft_p50</td><td>$ttft_p90</td><td>$ttft_p99</td><td>$ttft_max</td><td>ms</td></tr>
  <tr><td>TPOT</td><td>$tpot_mean</td><td>$tpot_p50</td><td>$tpot_p90</td><td>$tpot_p99</td><td>$tpot_max</td><td>ms</td></tr>
  <tr><td>E2E</td><td>$e2e_mean</td><td>$e2e_p50</td><td>$e2e_p90</td><td>$e2e_p99</td><td>$e2e_max</td><td>ms</td></tr>
  <tr><td>KV Store</td><td>$store_mean</td><td>$store_p50</td><td>$store_p90</td><td>$store_p99</td><td>$store_max</td><td>ms</td></tr>
  <tr><td>KV Load</td><td>$load_mean</td><td>$load_p50</td><td>$load_p90</td><td>$load_p99</td><td>$load_max</td><td>ms</td></tr>
</table>

<h2>3. SSD GC 行为</h2>
<div class="grid4">
  <div class="card"><div class="v">$gc_count</div><div class="l">GC 触发次数</div></div>
  <div class="card"><div class="v">$gc_total_stallms</div><div class="l">总 GC Stall</div></div>
  <div class="card"><div class="v">$gc_max_stallms</div><div class="l">最大单次 Stall</div></div>
  <div class="card"><div class="v">$gc_avg_stallms</div><div class="l">平均 Stall</div></div>
</div>
<div class="grid4" style="margin-top:12px">
  <div class="card"><div class="v">$store_ops</div><div class="l">KV Store 操作</div></div>
  <div class="card"><div class="v">$load_ops</div><div class="l">KV Below-hit Load</div></div>
  <div class="card"><div class="v">$ssd_blocks_used/$ssd_blocks_cap</div><div class="l">SSD Block 占用</div></div>
  <div class="card"><div class="v">$store_affected_reqs</div><div class="l">受 GC 影响请求</div></div>
</div>

<div class="chart" style="margin-top:16px">
  <div class="legend">
    $gc_legend
  </div>
  <div id="gc-timeline"></div>
</div>

<h2>4. 请求时间线 (前 25 个请求)</h2>
<div class="chart" style="overflow-x:auto">
  <div class="legend">
    <div class="legend-i"><div class="legend-s" style="background:#7ee787"></div>Prefill</div>
    <div class="legend-i"><div class="legend-s" style="background:#a371f7"></div>Decode</div>
    <div class="legend-i"><div class="legend-s" style="background:#ff7b72"></div>GC</div>
    <div class="legend-i"><div class="legend-s" style="background:#d29922"></div>KV Store</div>
    <div class="legend-i"><div class="legend-s" style="background:#79c0ff"></div>KV Load</div>
  </div>
  <div id="request-timeline" style="min-width:1200px"></div>
</div>

<h2>5. KV Cache 统计</h2>
<div class="grid4">
  <div class="card"><div class="v">$kv_alloc</div><div class="l">Block 分配次数</div></div>
  <div class="card"><div class="v">$kv_free</div><div class="l">Block 释放次数</div></div>
  <div class="card"><div class="v">$below_hit_probes</div><div class="l">Below-hit 探针</div></div>
  <div class="card"><div class="v">$prefix_hits</div><div class="l">Prefix Cache Hits</div></div>
</div>

<script>
// GC timeline
(function(){
var gcData = $gc_data_json;
var container = document.getElementById('gc-timeline');
if(gcData.length===0){container.innerHTML='<span style="color:#8b949e">无 GC 事件</span>';return;}
var maxT=0;
gcData.forEach(function(g){if(g.sim_time_s>maxT)maxT=g.sim_time_s;});
var w=container.clientWidth-100;
container.style.position='relative';
container.style.height=(gcData.length*24+30)+'px';
gcData.forEach(function(g,i){
  var left=(g.sim_time_s/maxT*w);
  var dur=Math.max(1,g.stall_ms/maxT/1000*w);
  var bar=document.createElement('div');
  bar.style.cssText='position:absolute;left:'+(100+left)+'px;top:'+(8+i*24)+'px;width:'+Math.max(dur,3)+'px;height:18px;background:#ff7b72;border-radius:3px;border:1px solid #ff7b72;opacity:0.8';
  bar.title='GC #'+(i+1)+': T+'+(g.sim_time_s*1000).toFixed(0)+'ms stall='+(g.stall_ms).toFixed(1)+'ms counter='+g.write_counter;
  container.appendChild(bar);
  var lbl=document.createElement('div');
  lbl.style.cssText='position:absolute;left:0;top:'+(5+i*24)+'px;width:95px;text-align:right;font-size:10px;color:#8b949e';
  lbl.textContent='#'+(i+1)+' '+(g.stall_ms).toFixed(1)+'ms';
  container.appendChild(lbl);
});
var axis=document.createElement('div');
axis.style.cssText='position:absolute;left:100px;bottom:0;right:0;height:14px;font-size:9px;color:#484f58';
axis.textContent='0s → '+(maxT).toFixed(1)+'s';
container.appendChild(axis);
})();

// Request timeline
(function(){
var reqData = $req_data_json;
var gcData = $gc_data_json;
var container = document.getElementById('request-timeline');
var display = reqData.slice(0,25);
if(display.length===0)return;
var maxT=0;
display.forEach(function(r){if(r.e2e_end>maxT)maxT=r.e2e_end;});
gcData.forEach(function(g){if(g.sim_time_s>maxT)maxT=g.sim_time_s;});
var w=container.clientWidth-80;
container.style.minHeight=(display.length*24+20)+'px';
display.forEach(function(r,i){
  var left=(r.e2e_start/maxT*w);
  var durP=Math.max((r.prefill_end-r.e2e_start)/maxT*w,1);
  var durD=Math.max((r.e2e_end-r.prefill_end)/maxT*w,1);
  // Prefill bar
  var pb=document.createElement('div');
  pb.style.cssText='position:absolute;left:'+(80+left)+'px;top:'+(4+i*24)+'px;width:'+Math.max(durP,1)+'px;height:10px;background:#7ee787;border-radius:2px;opacity:0.7';
  pb.title='Req#'+r.id+' prefill '+(r.prefill_ms).toFixed(0)+'ms';
  container.appendChild(pb);
  // Decode bar
  var db=document.createElement('div');
  db.style.cssText='position:absolute;left:'+(80+left+durP)+'px;top:'+(4+i*24)+'px;width:'+Math.max(durD,1)+'px;height:10px;background:#a371f7;border-radius:2px;opacity:0.7';
  db.title='Req#'+r.id+' e2e '+(r.e2e_ms).toFixed(0)+'ms';
  container.appendChild(db);
  // Label
  var lbl=document.createElement('div');
  lbl.style.cssText='position:absolute;left:0;top:'+(1+i*24)+'px;width:75px;text-align:right;font-size:10px;color:#8b949e;overflow:hidden';
  lbl.textContent='Req#'+r.id;
  container.appendChild(lbl);
});
// GC bars on same timeline
gcData.forEach(function(g,i){
  var left=(g.sim_time_s/maxT*w);
  var gb=document.createElement('div');
  gb.style.cssText='position:absolute;left:'+(80+left)+'px;top:'+(display.length*24+4)+'px;width:2px;height:12px;background:#ff7b72';
  gb.title='GC #'+(i+1)+' @ T+'+(g.sim_time_s*1000).toFixed(0)+'ms';
  container.appendChild(gb);
});
container.style.position='relative';
container.style.minHeight=(display.length*24+30)+'px';
})();
</script>
</body>
</html>"""


def build_report(metrics_dir: Path, trace_name: str, seed: int) -> Path:
    import pandas as pd

    csv_path = metrics_dir / "request_metrics.csv"
    df = pd.read_csv(csv_path)

    # System metrics
    sys_path = metrics_dir / "system_metrics.json"
    sys_m = {}
    if sys_path.exists():
        with open(sys_path) as f:
            sys_m = json.load(f)

    # GC events from JSONL
    jsonl_path = None
    for p in metrics_dir.parent.parent.rglob("gc_trace_events.jsonl"):
        jsonl_path = p
        break
    gc_events = []
    req_events = []
    kv_events = {}
    if jsonl_path and jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                e = json.loads(line.strip())
                if e.get("type") == "GC_FIRE":
                    gc_events.append(e)
                elif e.get("type") == "REQUEST_CREATED":
                    req_events.append(e)
                elif e.get("type") in ("REQUEST_PREFILL_COMPLETE", "REQUEST_COMPLETED"):
                    rid = e.get("request_id")
                    if rid not in kv_events:
                        kv_events[rid] = {}
                    kv_events[rid][e["type"]] = e
                elif e.get("type") in ("KV_ALLOCATE", "KV_FREE", "BELOW_HIT_PROBE"):
                    kv_events[e.get("type")] = kv_events.get(e.get("type"), 0) + 1

    # Extract metrics
    n_requests = len(df)
    completed = int(sys_m.get("simulation_metadata", {}).get("completed_requests", df["ttft"].count()))
    completion_rate = completed / n_requests * 100 if n_requests > 0 else 0

    duration_s = float(sys_m.get("throughput_metrics", {}).get("total_duration_ms", 0)) / 1000
    rps = float(sys_m.get("throughput_metrics", {}).get("requests_per_second", 0))
    total_tokens = int(sys_m.get("throughput_metrics", {}).get("total_tokens_processed", 0))
    tps = float(sys_m.get("throughput_metrics", {}).get("tokens_per_second", 0))

    # Latency stats
    def _pct(s, q):
        return float(s.quantile(q)) if len(s) > 0 else 0

    ttft = df["ttft"].dropna()
    tpot = df["tpot"].dropna()
    e2e_col = "e2e_latency" if "e2e_latency" in df.columns else None
    store = df["tpot_kv_tier_store"].dropna() if "tpot_kv_tier_store" in df.columns else pd.Series()
    load = df["ttft_kv_tier_load"].dropna() if "ttft_kv_tier_load" in df.columns else pd.Series()

    # GC stats
    gc_count = len(gc_events)
    gc_stalls = [e.get("stall_ms", 0) for e in gc_events]
    gc_total_stall = sum(gc_stalls)
    gc_max_stall = max(gc_stalls) if gc_stalls else 0
    gc_avg_stall = gc_total_stall / gc_count if gc_count > 0 else 0

    store_ops = kv_events.get("KV_STORE_START", 0)
    load_ops = kv_events.get("KV_LOAD_START", 0)
    store_affected = int((store > 0).sum()) if len(store) > 0 else 0
    ssd_blocks_used = 0
    ssd_blocks_cap = 0
    for e in gc_events:
        if "num_stored_blocks" in e:
            ssd_blocks_used = max(ssd_blocks_used, e["num_stored_blocks"])
    ssd_blocks_cap = int(0.05 * 1e9 / 32768)  # 50MB SSD, 32KB blocks

    # Request timeline data
    req_timeline = []
    for _, row in df.iterrows():
        ttft_val = row.get("ttft", 0)
        tpot_val = row.get("tpot", 0)
        if pd.isna(ttft_val):
            continue
        req_id = int(row.name)
        e2e_start = row.get("arrived_at", 0) if "arrived_at" in df.columns else 0
        e2e_start_s = e2e_start if not pd.isna(e2e_start) else 0
        prefill_end_s = e2e_start_s + ttft_val / 1000
        num_decode = 4  # default
        e2e_end_s = prefill_end_s + num_decode * tpot_val / 1000
        req_timeline.append({
            "id": req_id,
            "e2e_start": e2e_start_s,
            "prefill_end": prefill_end_s,
            "e2e_end": e2e_end_s,
            "prefill_ms": ttft_val,
            "e2e_ms": e2e_end_s * 1000 - e2e_start_s * 1000,
        })

    # Prefill/decode token ranges
    prefill_tokens = [e.get("num_prefill_tokens", 0) for e in req_events]
    decode_tokens = [e.get("num_decode_tokens", 0) for e in req_events]

    # Build HTML
    gc_legend_items = []
    for i, g in enumerate(gc_events):
        gc_legend_items.append(
            f'<div class="legend-i"><div class="legend-s" style="background:#ff7b72"></div>'
            f'GC #{i+1} @ T+{g["sim_time_s"]*1000:.0f}ms stall={g["stall_ms"]:.1f}ms</div>'
        )

    # Below-hit and prefix hits
    below_hit_probes = kv_events.get("BELOW_HIT_PROBE", 0)
    prefix_hits = 0  # not directly tracked, use proxy
    kv_alloc = kv_events.get("KV_ALLOCATE", 0)
    kv_free = kv_events.get("KV_FREE", 0)

    # Build replacements using $key syntax to avoid CSS brace conflicts
    def _fmt(v, precision=1):
        if isinstance(v, float):
            return f"{v:.{precision}f}"
        return str(v)

    reps = {
        "$subtitle": f"50 请求在线服务 | Llama-3.2-1B | HBM+SSD FullBlock GC σ=2.0 | Seed={seed}",
        "$n_requests": str(n_requests), "$completed": str(completed),
        "$completion_rate": _fmt(completion_rate, 0), "$duration_s": _fmt(duration_s),
        "$rps": _fmt(rps, 2), "$total_tokens": str(total_tokens),
        "$prefill_min": str(min(prefill_tokens)) if prefill_tokens else "N/A",
        "$prefill_max": str(max(prefill_tokens)) if prefill_tokens else "N/A",
        "$decode_min": str(min(decode_tokens)) if decode_tokens else "N/A",
        "$decode_max": str(max(decode_tokens)) if decode_tokens else "N/A",
        "$tps": _fmt(tps, 0),
        "$ttft_mean": _fmt(ttft.mean()), "$ttft_p50": _fmt(_pct(ttft,.5)),
        "$ttft_p90": _fmt(_pct(ttft,.9)), "$ttft_p99": _fmt(_pct(ttft,.99)),
        "$ttft_max": _fmt(ttft.max() if len(ttft)>0 else 0),
        "$tpot_mean": _fmt(tpot.mean()), "$tpot_p50": _fmt(_pct(tpot,.5)),
        "$tpot_p90": _fmt(_pct(tpot,.9)), "$tpot_p99": _fmt(_pct(tpot,.99)),
        "$tpot_max": _fmt(tpot.max() if len(tpot)>0 else 0),
        "$e2e_mean": _fmt(df[e2e_col].mean() if e2e_col else 0, 0),
        "$e2e_p50": _fmt(_pct(df[e2e_col],.5) if e2e_col else 0, 0),
        "$e2e_p90": _fmt(_pct(df[e2e_col],.9) if e2e_col else 0, 0),
        "$e2e_p99": _fmt(_pct(df[e2e_col],.99) if e2e_col else 0, 0),
        "$e2e_max": _fmt(df[e2e_col].max() if e2e_col and len(df[e2e_col])>0 else 0, 0),
        "$store_mean": _fmt(store.mean() if len(store)>0 else 0),
        "$store_p50": _fmt(_pct(store,.5)), "$store_p90": _fmt(_pct(store,.9)),
        "$store_p99": _fmt(_pct(store,.99)),
        "$store_max": _fmt(store.max() if len(store)>0 else 0),
        "$load_mean": _fmt(load.mean() if len(load)>0 else 0, 2),
        "$load_p50": _fmt(_pct(load,.5), 2), "$load_p90": _fmt(_pct(load,.9), 2),
        "$load_p99": _fmt(_pct(load,.99), 2),
        "$load_max": _fmt(load.max() if len(load)>0 else 0, 2),
        "$gc_count": str(gc_count), "$gc_total_stall": _fmt(gc_total_stall),
        "$gc_max_stall": _fmt(gc_max_stall), "$gc_avg_stall": _fmt(gc_avg_stall),
        "$store_ops": str(store_ops), "$load_ops": str(load_ops),
        "$ssd_blocks_used": str(ssd_blocks_used), "$ssd_blocks_cap": str(ssd_blocks_cap),
        "$store_affected_reqs": str(store_affected),
        "$gc_legend": "\n".join(gc_legend_items),
        "$kv_alloc": str(kv_alloc), "$kv_free": str(kv_free),
        "$below_hit_probes": str(below_hit_probes), "$prefix_hits": str(prefix_hits),
        "$gc_data_json": json.dumps(gc_events, ensure_ascii=False),
        "$req_data_json": json.dumps(req_timeline, ensure_ascii=False),
    }
    html = HTML_REPORT
    for key, val in reps.items():
        html = html.replace(key, val)

    out_path = metrics_dir.parent.parent / "serving_report.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Serving simulation + visual report")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=str, default="outputs/serving_report")
    ap.add_argument("--requests", type=int, default=50)
    ap.add_argument("--duration", type=float, default=30.0)
    args = ap.parse_args()

    # 1. Generate trace
    trace_file = REPO / "scripts" / f"serving_trace_s{args.seed}.csv"
    subprocess.run(
        [PYTHON, str(REPO / "scripts" / "gen_serving_trace.py"),
         "-n", str(args.requests), "-d", str(args.duration),
         "-s", str(args.seed), "-o", str(trace_file)],
        cwd=str(REPO), env={**os.environ, "PYTHONPATH": str(REPO)},
    )

    # 2. Load GC trace hooks and run simulation
    from scripts._gc_trace_hooks import _install_hooks, _CHROME_EVENTS
    # Set trace output
    out_dir = Path(args.output)
    trace_out = out_dir / f"serving_s{args.seed}"
    trace_out.mkdir(parents=True, exist_ok=True)
    os.environ["_GC_TRACE_OUT"] = str(trace_out)

    # Run with hooks via subprocess
    wrapper = [
        "import sys, os, io",
        "sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')",
        "sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')",
        f"sys.path.insert(0, r'{REPO.as_posix()}')",
        f"os.environ['_GC_TRACE_OUT'] = r'{trace_out.as_posix()}'",
        f"exec(open(r'{REPO / 'scripts' / '_gc_trace_hooks.py'}', encoding='utf-8').read())",
        "from frontier.main import main",
        f"sys.argv = ['frontier.main', '--simulation_mode', 'online', '--sys_arch', 'co-location', "
        f"'--cc_backend_config_type', 'analytical', '--cluster_config_num_replicas', '1', "
        f"'--cluster_scheduler_config_type', 'sticky_round_robin', "
        f"'--replica_config_model_name', 'Llama-3.2-1B-Instruct', "
        f"'--replica_config_attn_tensor_parallel_size', '1', "
        f"'--replica_config_num_pipeline_stages', '1', "
        f"'--replica_scheduler_config_type', 'vllm_v1', "
        f"'--vllm_v1_scheduler_config_block_size', '16', "
        f"'--vllm_v1_scheduler_config_num_blocks', '200', "
        f"'--vllm_v1_scheduler_config_enable_prefix_caching', "
        f"'--vllm_v1_scheduler_config_max_tokens_in_batch', '4096', "
        f"'--request_generator_config_type', 'trace_replay', "
        f"'--trace_request_generator_config_trace_file', r'{trace_file.as_posix()}', "
        f"'--trace_request_generator_config_max_tokens', '4096', "
        f"'--random_forrest_execution_time_predictor_config_enable_dummy_mode', "
        f"'--random_forrest_execution_time_predictor_config_dummy_execution_time_ms', '0.5', "
        f"'--no-metrics_config_store_plots', "
        f"'--metrics_config_enable_chrome_trace', '--no-metrics_config_write_json_trace', "
        f"'--metrics_config_store_request_metrics', "
        f"'--multi_tier_storage_config_topology', 'hbm_ssd', "
        f"'--multi_tier_storage_config_ssd_capacity_gb', '0.05', "
        f"'--multi_tier_storage_config_dram_capacity_gb', '0.0', "
        f"'--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps', '4.0', "
        f"'--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps', '5.0', "
        f"'--multi_tier_storage_config_host_link_bandwidth_gbps_override', '10.0', "
        f"'--multi_tier_storage_config_ssd_direct_bandwidth_gbps', '20.0', "
        f"'--multi_tier_storage_config_offload_prompt_only', "
        f"'--multi_tier_storage_config_enable_gc', "
        f"'--multi_tier_storage_config_gc_lognormal_mu', str({math.log(5.0)}), "
        f"'--multi_tier_storage_config_gc_op_factor', '0.10', "
        f"'--multi_tier_storage_config_gc_lognormal_sigma', '2.0', "
        f"'--multi_tier_storage_config_gc_service_policy_type', 'full_block', "
        f"'--no-multi_tier_storage_config_gds_enabled', "
        f"'--multi_tier_storage_config_gc_random_seed', str({args.seed}), "
        f"'--metrics_config_output_dir', r'{out_dir.as_posix()}', "
        f"'--metrics_config_run_id', 'serving_s{args.seed}']",
        "main()",
    ]
    wrapper_code = "\n".join(wrapper)

    print(f"Running simulation with {args.requests} requests over {args.duration}s...")
    t0 = time.time()
    r = subprocess.run(
        [PYTHON, "-c", wrapper_code],
        cwd=str(REPO),
        env={**os.environ, "PYTHONPATH": str(REPO), "WANDB_DISABLED": "true",
             "VIDUR_DISABLE_WANDB": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", timeout=600,
    )
    elapsed = time.time() - t0
    if r.returncode != 0:
        print(f"Simulation failed (rc={r.returncode})")
        print(r.stderr[-3000:])
        sys.exit(1)
    print(f"Simulation complete in {elapsed:.1f}s")

    # 3. Find metrics dir
    metrics_dir = out_dir / "llama_3_2_1b_instruct" / "online_serving" / f"serving_s{args.seed}"
    if not metrics_dir.exists():
        # Search
        for p in out_dir.rglob("request_metrics.csv"):
            metrics_dir = p.parent
            break
    print(f"Metrics dir: {metrics_dir}")

    # 4. Build report
    report_path = build_report(metrics_dir, trace_file.name, args.seed)
    print(f"\nReport: file:///{report_path.as_posix()}")


if __name__ == "__main__":
    main()
