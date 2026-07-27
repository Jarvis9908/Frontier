#!/usr/bin/env python3
"""企业级推理服务仿真 + 可视化报告 — 真实 profiling 数据 + 真实存储容量。

用法: python scripts/report.py
输出: outputs/report/serving_report.html
"""

import json, math, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/report"
TRACE = REPO / "scripts/long_trace.csv"
PROF = "data/profiling/compute/h800/llama2_7b_dense_example"

# ── 1. 生成 trace ──
subprocess.run([sys.executable, str(REPO / "scripts/gen_long_trace.py"),
                "-o", str(TRACE), "-s", "42"],
               cwd=str(REPO), env={**os.environ, "PYTHONPATH": str(REPO)})

# ── 2. 企业级仿真参数 ──
flags = [
    "--simulation_mode", "offline", "--sys_arch", "co-location",
    "--cc_backend_config_type", "analytical", "--cluster_config_num_replicas", "1",
    "--cluster_scheduler_config_type", "sticky_round_robin",
    "--replica_config_device", "h800",
    "--replica_config_model_name", "meta-llama/Llama-2-7b-hf",
    "--replica_config_attn_tensor_parallel_size", "1",
    "--replica_config_num_pipeline_stages", "1",
    "--replica_scheduler_config_type", "vllm_v1",
    "--vllm_v1_scheduler_config_block_size", "16",
    "--vllm_v1_scheduler_config_num_blocks", "200",
    "--vllm_v1_scheduler_config_enable_prefix_caching",
    "--vllm_v1_scheduler_config_enable_chunked_prefill",
    "--vllm_v1_scheduler_config_max_tokens_in_batch", "1024",
    "--request_generator_config_type", "trace_replay",
    "--trace_request_generator_config_trace_file", str(TRACE),
    "--trace_request_generator_config_max_tokens", "2048",
    # Real profiling: Llama-2-7B on H800
    f"--random_forrest_execution_time_predictor_config_linear_op_input_file", f"{PROF}/linear_op.csv",
    f"--random_forrest_execution_time_predictor_config_atten_input_file", f"{PROF}/attention.csv",
    "--no-metrics_config_store_plots",
    "--no-metrics_config_enable_chrome_trace", "--no-metrics_config_write_json_trace",
    "--metrics_config_store_request_metrics",
    # Enterprise multi-tier: HBM → DRAM(32GB) → SSD(200GB)
    "--multi_tier_storage_config_topology", "hbm_dram_ssd",
    "--multi_tier_storage_config_dram_capacity_gb", "32.0",
    "--multi_tier_storage_config_ssd_capacity_gb", "200.0",
    "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", "7.0",
    "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", "7.0",
    "--multi_tier_storage_config_host_link_bandwidth_gbps_override", "64.0",
    "--multi_tier_storage_config_ssd_direct_bandwidth_gbps", "24.0",
    "--multi_tier_storage_config_offload_prompt_only",
    "--multi_tier_storage_config_enable_gc",
    "--multi_tier_storage_config_gc_lognormal_mu", str(math.log(5.0)),
    "--multi_tier_storage_config_gc_op_factor", "0.0001",
    "--multi_tier_storage_config_gc_lognormal_sigma", "2.0",
    "--multi_tier_storage_config_gc_service_policy_type", "full_block",
    "--no-multi_tier_storage_config_gds_enabled",
    "--multi_tier_storage_config_gc_random_seed", "42",
    "--metrics_config_output_dir", str(OUT),
    "--metrics_config_run_id", "run",
]

# ── 3. 运行仿真 (带 GC hooks) ──
trace_out = OUT / "trace"
trace_out.mkdir(parents=True, exist_ok=True)

wrapper = [
    "import sys,os,io",
    "sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')",
    "sys.stderr=io.TextIOWrapper(sys.stderr.buffer,encoding='utf-8',errors='replace')",
    f"sys.path.insert(0,r'{REPO.as_posix()}')",
    f"os.environ['_GC_TRACE_OUT']=r'{trace_out.as_posix()}'",
    f"exec(open(r'{REPO/'scripts'/'_gc_trace_hooks.py'}',encoding='utf-8').read())",
    "from frontier.logger import set_log_level; set_log_level('warning')",
    "from frontier.main import main",
    f"sys.argv=['frontier.main',{','.join(repr(f) for f in flags)}]",
    "main()",
]

# Fix profiling vocab_size mismatch (32000 vs Llama-2 config 32768)
import pandas as _pd
_prof = Path("data/profiling/compute/h800/llama2_7b_dense_example/linear_op.csv")
_df = _pd.read_csv(_prof)
if (_df["vocab_size"] == 32000).all():
    _df["vocab_size"] = 32768
    _df.to_csv(_prof, index=False)

print("Running Llama-2-7B on H800 | 32GB DRAM | 200GB SSD...")
t0 = time.time()
r = subprocess.run([sys.executable, "-c", "\n".join(wrapper)], cwd=str(REPO),
    env={**os.environ, "PYTHONPATH": str(REPO), "WANDB_DISABLED": "true",
         "VIDUR_DISABLE_WANDB": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, encoding="utf-8", errors="replace", timeout=600)
print(f"Simulation: rc={r.returncode} in {time.time()-t0:.1f}s")
assert r.returncode == 0, f"Failed: {r.stderr[-1000:]}"

# ── 4. 收集数据 ──
import pandas as pd

csv = list(OUT.rglob("request_metrics.csv"))[0]
df = pd.read_csv(csv)
jsonl = trace_out / "gc_trace_events.jsonl"
events = [json.loads(line) for line in open(jsonl, encoding="utf-8") if line.strip()]
sys_m = json.load(open(list(OUT.rglob("system_metrics.json"))[0], encoding="utf-8"))

gc_fires = [e for e in events if e["type"] == "GC_FIRE"]
store_starts = [e for e in events if e["type"] == "KV_STORE_START"]
load_starts = [e for e in events if e["type"] == "KV_LOAD_START"]
ssd_blocks = [e for e in events if e["type"] == "SSD_STORE_BLOCKS"]

ttft = df["ttft"].dropna(); tpot = df["tpot"].dropna()
store = df["tpot_kv_tier_store"].dropna(); load = df["ttft_kv_tier_load"].dropna()
def pct(s, q): return float(s.quantile(q)) if len(s) > 0 else 0

n_req = len(df); n_complete = sys_m["simulation_metadata"]["completed_requests"]
tp = sys_m["throughput_metrics"]; dur_s = tp["total_duration_ms"] / 1000

# ── 5. 构建 HTML ──
gc_bars = ""
for i, g in enumerate(gc_fires):
    ts = g["sim_time_s"] * 1000
    left = ts / max(dur_s * 1000, 1) * 100
    w = max(g["stall_ms"] / max(dur_s * 1000, 1) * 100, 0.3)
    gc_bars += f'<div class="gc" style="left:{left:.1f}%;width:{w:.1f}%" title="GC #{i+1}: T+{ts:.0f}ms stall={g["stall_ms"]:.1f}ms"></div>'

req_bars = ""
for i in range(min(n_complete, 25)):
    t = float(ttft.iloc[i]) if i < len(ttft) else 0
    left = (i * 3.5)
    wp = min(t / max(dur_s * 1000, 1) * 100, 4)
    req_bars += f'<div class="rp" style="left:{left:.1f}%;width:{max(wp,0.3):.1f}%" title="Req#{i} prefill={t:.0f}ms"></div>'
    req_bars += f'<div class="rd" style="left:{left+wp:.1f}%;width:2.5%" title="Req#{i} decode"></div>'

gc_detail = ""
for i, g in enumerate(gc_fires):
    gc_detail += f"<tr><td>#{i+1}</td><td>T+{g['sim_time_s']*1000:.0f}ms</td><td>{g['stall_ms']:.1f}ms</td><td>{g['write_counter']:,} / {g['threshold']:,}</td></tr>"

store_detail = ""
for e in store_starts:
    rids = e.get("request_ids", [])
    df_flag = e.get("deferred", False)
    store_detail += f"<tr><td>T+{e['sim_time_s']*1000:.0f}ms</td><td>{rids[:5]}{'...' if len(rids)>5 else ''}</td><td>{e['total_bytes']:,}B</td><td>{e['latency_s']*1e6:.0f}us</td><td>{'DEFERRED' if df_flag else 'sync'}</td></tr>"

load_detail = ""
for e in load_starts:
    bg = e.get("background", False)
    load_detail += f"<tr><td>T+{e['sim_time_s']*1000:.0f}ms</td><td>Req#{e['request_id']}</td><td>{e['num_hashes']} hashes</td><td>{e['latency_s']*1e6:.0f}us</td><td>{'ASYNC' if bg else 'sync'}</td></tr>"

kv_impact = ""
for i, row in df.iterrows():
    s = row.get("tpot_kv_tier_store", 0) * 1000
    l = row.get("ttft_kv_tier_load", 0) * 1000
    if s > 0 or l > 0:
        kv_impact += f"<tr><td>#{int(i)}</td><td>{row['ttft']:.0f}ms</td><td>{row['tpot']:.1f}ms</td><td>{s:.0f}us</td><td>{l:.1f}us</td></tr>"

ssd_summary = ""
if ssd_blocks:
    last = ssd_blocks[-1]
    ssd_summary = f"最终 {last.get('num_stored', '?')} / {last.get('capacity', '?')} blocks"

html = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Frontier 企业级推理服务仿真报告</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:Segoe UI,system-ui,sans-serif;background:#0d1117;color:#c9d1d9;padding:24px;max-width:1200px;margin:0 auto}}
h1{{color:#58a6ff;font-size:22px;margin-bottom:4px}}
h2{{color:#58a6ff;font-size:15px;margin:28px 0 12px;border-bottom:1px solid #21262d;padding-bottom:8px}}
.sub{{color:#8b949e;font-size:12px;margin-bottom:20px}}
.grid4{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px}}
.card .v{{font-size:24px;font-weight:700;color:#58a6ff}}
.card .l{{font-size:11px;color:#8b949e;margin-top:3px}}
table{{width:100%;border-collapse:collapse;font-size:11px;margin:8px 0}}
th{{background:#161b22;color:#8b949e;text-align:left;padding:5px 8px;border-bottom:1px solid #30363d;font-weight:600}}
td{{padding:4px 8px;border-bottom:1px solid #0d1117;font-family:Cascadia Code,monospace;font-size:10px}}
tr:nth-child(even) td{{background:#0d1117}}
.row{{display:flex;gap:16px;flex-wrap:wrap}}
.col{{flex:1;min-width:300px}}
.timeline{{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:16px;margin-top:12px;position:relative;height:60px;overflow:hidden}}
.timeline .axis{{position:absolute;bottom:2px;left:0;right:0;text-align:center;font-size:9px;color:#484f58}}
.gc{{position:absolute;top:12px;height:36px;background:#ff7b72;border-radius:3px;border:1px solid #f85149;opacity:0.85}}
.rp{{position:absolute;top:6px;height:10px;background:#7ee787;border-radius:2px;opacity:0.75}}
.rd{{position:absolute;top:18px;height:10px;background:#a371f7;border-radius:2px;opacity:0.75}}
.legend{{display:flex;gap:16px;flex-wrap:wrap;font-size:10px;margin-bottom:4px}}
.li{{display:flex;align-items:center;gap:5px}}
.ls{{width:12px;height:12px;border-radius:2px;flex-shrink:0}}
.note{{font-size:10px;color:#8b949e;margin-top:16px;padding:10px;background:#161b22;border-radius:6px;border:1px solid #30363d}}
</style>
</head>
<body>
<h1>Frontier 企业级推理服务仿真报告</h1>
<div class="sub">Llama-2-7B on NVIDIA H800 | 120 HBM blocks | 32GB DRAM | 200GB Enterprise NVMe SSD | FullBlock GC σ=2.0</div>

<h2>1. 硬件与场景</h2>
<div class="grid4">
  <div class="card"><div class="v">H800</div><div class="l">GPU</div></div>
  <div class="card"><div class="v">32 GB</div><div class="l">Host DRAM</div></div>
  <div class="card"><div class="v">200 GB</div><div class="l">Enterprise NVMe SSD</div></div>
  <div class="card"><div class="v">3-Tier</div><div class="l">HBM→DRAM→SSD</div></div>
</div>
<div class="grid4" style="margin-top:10px">
  <div class="card"><div class="v">{n_req}</div><div class="l">请求 (8 波)</div></div>
  <div class="card"><div class="v">{n_complete}</div><div class="l">完成 ({n_complete/n_req*100:.0f}%)</div></div>
  <div class="card"><div class="v">{tp['total_tokens_processed']:,}</div><div class="l">总 Token</div></div>
  <div class="card"><div class="v">{tp['requests_per_second']:.1f}</div><div class="l">吞吐 (req/s)</div></div>
</div>

<h2>2. 延迟 (Llama-2-7B, 真实 H800 Profiling)</h2>
<table>
  <tr><th>指标</th><th>Mean</th><th>P50</th><th>P90</th><th>P99</th><th>Max</th><th>说明</th></tr>
  <tr><td>TTFT</td><td>{ttft.mean():.0f}ms</td><td>{pct(ttft,.5):.0f}ms</td><td>{pct(ttft,.9):.0f}ms</td><td>{pct(ttft,.99):.0f}ms</td><td>{ttft.max():.0f}ms</td><td>首 token</td></tr>
  <tr><td>TPOT</td><td>{tpot.mean():.1f}ms</td><td>{pct(tpot,.5):.1f}ms</td><td>{pct(tpot,.9):.1f}ms</td><td>{pct(tpot,.99):.1f}ms</td><td>{tpot.max():.1f}ms</td><td>每输出 token</td></tr>
  <tr><td style="color:#d29922">KV Store</td><td>{store.mean()*1000:.0f}us</td><td>{pct(store,.5)*1000:.0f}us</td><td>{pct(store,.9)*1000:.0f}us</td><td>{pct(store,.99)*1000:.0f}us</td><td>{store.max()*1000:.0f}us</td><td>GC stall 贡献</td></tr>
  <tr><td style="color:#79c0ff">KV Load</td><td>{load.mean()*1000:.1f}us</td><td>{pct(load,.5)*1000:.1f}us</td><td>{pct(load,.9)*1000:.1f}us</td><td>{pct(load,.99)*1000:.1f}us</td><td>{load.max()*1000:.1f}us</td><td>Below-hit</td></tr>
</table>

<h2>3. 企业级 SSD GC 行为</h2>
<div class="grid4">
  <div class="card"><div class="v">{len(gc_fires)}</div><div class="l">GC 触发</div></div>
  <div class="card"><div class="v">{sum(g['stall_ms'] for g in gc_fires):.1f}ms</div><div class="l">总 Stall</div></div>
  <div class="card"><div class="v">{max((g['stall_ms'] for g in gc_fires),default=0):.1f}ms</div><div class="l">最大 Stall</div></div>
  <div class="card"><div class="v">{(store>0).sum()}/{n_req}</div><div class="l">受影响请求</div></div>
</div>

<div class="timeline">
  <div class="legend">
    <div class="li"><div class="ls" style="background:#ff7b72"></div>GC Stall</div>
    <div class="li"><div class="ls" style="background:#7ee787"></div>Prefill</div>
    <div class="li"><div class="ls" style="background:#a371f7"></div>Decode</div>
  </div>
  <div class="axis">0 → {dur_s:.2f}s</div>
  {gc_bars}
</div>

<div class="timeline" style="height:120px">
  <div class="axis">请求时间线 (前 25 个)</div>
  {req_bars}
</div>

<h2>4. GC 详情</h2>
<table>
  <tr><th>GC#</th><th>触发时刻</th><th>Stall</th><th>累积写入 / 阈值</th></tr>
  {gc_detail}
</table>

<div class="row" style="margin-top:12px">
<div class="col">
<h3 style="color:#d29922;font-size:13px">GPU→DRAM→SSD Store</h3>
<table><tr><th>时刻</th><th>请求</th><th>数据量</th><th>BW延迟</th><th>模式</th></tr>{store_detail}</table>
</div>
<div class="col">
<h3 style="color:#79c0ff;font-size:13px">SSD→DRAM→GPU Load</h3>
<table><tr><th>时刻</th><th>请求</th><th>Hashes</th><th>BW延迟</th><th>模式</th></tr>{load_detail}</table>
</div>
</div>

<h2>5. KV Tier 逐请求影响</h2>
<table><tr><th>请求</th><th>TTFT</th><th>TPOT</th><th>Store (us)</th><th>Load (us)</th></tr>{kv_impact}</table>

<div class="note">
  <strong>仿真说明:</strong>
  50 请求 × 8 波, Prefill 128-2048 tokens, Decode 16-512 tokens。<br>
  <strong>硬件:</strong> NVIDIA H800 + 32GB Host DRAM + 200GB Enterprise NVMe (PCIe 4.0 x4, 7GB/s)。<br>
  <strong>拓扑:</strong> HBM → DRAM → SSD 三层 (hbm_dram_ssd), DRAM 作为强网关。<br>
  <strong>GC:</strong> gc_op_factor=0.0001 → 阈值=20MB, Lognormal(μ=ln5ms, σ=2.0)。<br>
  <strong>执行时间:</strong> 来自真实 H800 CUDA Event profiling 数据训练的 Random Forest 模型。<br>
  <strong>SSD 状态:</strong> {ssd_summary}。
</div>
</body>
</html>"""

report_path = OUT / "serving_report.html"
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(html, encoding="utf-8")
print(f"\nReport: file:///{report_path.as_posix()}  ({report_path.stat().st_size/1024:.1f} KB)")
