#!/usr/bin/env python3
"""GC 仿真可视化 v4 — 纯 HTML/CSS 时间线，零 Canvas 依赖。

使用绝对定位的 DIV 渲染甘特图，兼容所有浏览器，渲染可靠。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

TRACKS = [
    {"pid": 0, "name": "Compute",     "color": "#58a6ff", "h": 44},
    {"pid": 1, "name": "SSD GC",      "color": "#ff7b72", "h": 32},
    {"pid": 2, "name": "KV Store",    "color": "#d29922", "h": 28},
    {"pid": 3, "name": "KV Load",     "color": "#79c0ff", "h": 28},
    {"pid": 4, "name": "Requests",    "color": "#7ee787", "h": 24},
    {"pid": 5, "name": "KV Cache",    "color": "#a371f7", "h": 20},
    {"pid": 6, "name": "Scheduler",   "color": "#f778ba", "h": 20},
]

# Self-contained HTML with inline data, pure div-based rendering
HTML_HEAD = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Frontier GC Simulation Trace</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Segoe UI,system-ui,sans-serif;background:#0d1117;color:#c9d1d9;padding:16px}
h1{color:#58a6ff;margin-bottom:4px;font-size:18px}
.sub{color:#8b949e;font-size:12px;margin-bottom:12px}
.legend{display:flex;gap:12px;margin-bottom:10px;flex-wrap:wrap;font-size:11px}
.leg-i{display:flex;align-items:center;gap:5px}
.leg-s{width:12px;height:12px;border-radius:2px;flex-shrink:0}
.controls{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:10px;font-size:11px}
.controls button{background:#21262d;border:1px solid #30363d;color:#c9d1d9;padding:3px 10px;border-radius:4px;cursor:pointer}
.controls button:hover{background:#30363d}
.controls button.on{background:#1f6feb;border-color:#1f6feb}
.timeline-wrap{overflow-x:auto;border:1px solid #30363d;border-radius:6px;background:#161b22;position:relative}
.timeline-inner{position:relative;min-width:100%}
.track-row{position:relative;border-bottom:1px solid #21262d}
.track-label{position:absolute;left:4px;top:50%;transform:translateY(-50%);font-size:10px;color:#8b949e;z-index:2;white-space:nowrap;pointer-events:none}
.track-label.group{color:#c9d1d9;font-weight:600;font-size:11px}
.span-bar{position:absolute;border-radius:3px;z-index:1;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.span-bar .inner-text{font-size:9px;color:#fff;padding:0 4px;line-height:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.span-bar.gc{border:1px solid #ff7b72}
.instant-diamond{position:absolute;z-index:3;width:7px;height:7px;transform:translate(-50%,-50%) rotate(45deg);border-radius:1px}
.time-axis{position:relative;height:18px;border-bottom:1px solid #30363d}
.time-tick{position:absolute;font-size:9px;color:#484f58;font-family:Cascadia Code,monospace;transform:translateX(-50%);top:2px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px;margin-top:14px}
.stat{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:10px 14px}
.stat .v{font-size:20px;font-weight:700;color:#58a6ff}
.stat .l{font-size:11px;color:#8b949e;margin-top:2px}
.tooltip{position:fixed;background:#1c2128;border:1px solid #58a6ff;border-radius:8px;padding:10px 14px;font-size:12px;pointer-events:none;z-index:100;display:none;max-width:380px}
.tooltip .tt{color:#58a6ff;font-weight:600;margin-bottom:4px}
.tooltip .kv{display:grid;grid-template-columns:auto 1fr;gap:1px 8px}
.tooltip .key{color:#8b949e;font-size:11px}
.tooltip .val{color:#c9d1d9;font-family:Cascadia Code,monospace;font-size:11px}
#error-msg{color:#ff7b72;background:#1c2128;border:1px solid #ff7b72;border-radius:6px;padding:12px;margin-bottom:12px;display:none;font-family:Cascadia Code,monospace;font-size:12px;white-space:pre-wrap}
</style>
</head>
<body>
<h1>Frontier GC Simulation Trace</h1>
<div class="sub" id="sub"></div>
<div id="error-msg"></div>
<div class="legend" id="leg"></div>
<div class="controls">
  <button id="bzo" title="Zoom out">-</button>
  <button id="bzi" title="Zoom in">+</button>
  <button id="bfit" class="on" title="Fit all">Fit</button>
  <span id="range" style="color:#8b949e;font-family:Cascadia Code,monospace;font-size:11px;margin:0 8px"></span>
  <button id="bgc" style="margin-left:auto">GC Zoom</button>
</div>
<div class="timeline-wrap" id="wrap">
  <div class="timeline-inner" id="timeline"></div>
</div>
<div class="tooltip" id="tt"></div>
<div class="stats" id="stats"></div>
<script>
try {
"""

HTML_FOOT = """
} catch(e) {
  document.getElementById('error-msg').textContent = 'JS Error: ' + e.message + '\\n' + (e.stack||'');
  document.getElementById('error-msg').style.display = 'block';
}
</script>
</body>
</html>"""


def build_html(all_events: list[dict]) -> str:
    # Build the JS data section
    js_lines = [f"var EVENTS = {json.dumps(all_events)};",
                f"var TRACKS = {json.dumps(TRACKS)};", "", HEAD_JS]
    return HTML_HEAD + "\n".join(js_lines) + "\n" + HTML_FOOT


HEAD_JS = r"""
// ── Build spans from B/E/X events ──
var spans=[], instants=[], open={};
EVENTS.sort(function(a,b){return a.ts-b.ts});
for(var i=0;i<EVENTS.length;i++){
  var e=EVENTS[i];
  if(e.ph==='B'){
    var k=e.pid+'-'+e.tid+'-'+e.name;
    if(!open[k])open[k]=[];
    open[k].push(e);
  }else if(e.ph==='E'){
    var k=e.pid+'-'+e.tid+'-'+e.name;
    if(open[k]&&open[k].length>0){
      var b=open[k].shift();
      spans.push({name:e.name,pid:e.pid,tid:e.tid||0,cat:e.cat||'',
                   start:b.ts,end:e.ts,args:Object.assign({},b.args||{},e.args||{})});
    }
  }else if(e.ph==='X'){
    spans.push({name:e.name,pid:e.pid,tid:e.tid||0,cat:e.cat||'',
                 start:e.ts,end:e.ts+(e.dur||0),args:e.args||{}});
  }else if(e.ph==='i'){
    instants.push(e);
  }
}
for(var k in open){
  for(var j=0;j<open[k].length;j++){
    var b=open[k][j];
    spans.push({name:b.name,pid:b.pid,tid:b.tid||0,cat:b.cat||'',start:b.ts,end:b.ts+10,args:b.args||{}});
  }
}

// Time range
var tMin=Infinity,tMax=-Infinity;
for(var i=0;i<spans.length;i++){
  if(spans[i].start<tMin)tMin=spans[i].start;
  if(spans[i].end>tMax)tMax=spans[i].end;
}
for(var i=0;i<instants.length;i++){
  if(instants[i].ts<tMin)tMin=instants[i].ts;
  if(instants[i].ts>tMax)tMax=instants[i].ts;
}
if(!isFinite(tMin)){tMin=0;tMax=1000000;}
tMin=Math.max(0,tMin);
var TOTAL_US=tMax-tMin;
var PX_PER_US=1200/TOTAL_US; // base scale: 1200px for total time
var LABEL_W=140;

// ── Render ──
var tl=document.getElementById('timeline');
var ttEl=document.getElementById('tt');
var H_GAP=2;

function render(){
  tl.innerHTML='';
  var totalW=LABEL_W + TOTAL_US*PX_PER_US + 40;

  // Time axis
  var ta=document.createElement('div');
  ta.className='time-axis';
  ta.style.paddingLeft=LABEL_W+'px';
  ta.style.width=totalW+'px';
  var step=Math.pow(10,Math.floor(Math.log10(TOTAL_US)))/2;
  if(step<1)step=1;
  for(var t=Math.floor(tMin/step)*step;t<=tMax;t+=step){
    var tick=document.createElement('div');
    tick.className='time-tick';
    tick.style.left=(LABEL_W+(t-tMin)*PX_PER_US)+'px';
    tick.textContent=t>=1000?(t/1000).toFixed(t>=100000?0:1)+'ms':t.toFixed(0)+'us';
    ta.appendChild(tick);
  }
  tl.appendChild(ta);

  // Track rows
  var lastPid=-1, groupY=0;
  for(var i=0;i<TRACKS.length;i++){
    var tdef=TRACKS[i];
    if(tdef.pid!==lastPid){
      // Group separator
      if(lastPid>=0)groupY+=6;
      lastPid=tdef.pid;
    }
    var row=document.createElement('div');
    row.className='track-row';
    row.style.height=tdef.h+'px';
    row.style.marginBottom=H_GAP+'px';
    row.style.marginTop=(tdef.pid!==(TRACKS[Math.max(0,i-1)].pid||-1)&&i>0?6:0)+'px';
    row.style.width=totalW+'px';
    row.style.paddingLeft=LABEL_W+'px';

    // Label
    var lbl=document.createElement('div');
    lbl.className='track-label';
    if(i===0||TRACKS[i-1].pid!==tdef.pid)lbl.className+=' group';
    lbl.style.left='4px';
    lbl.style.top='50%';
    lbl.style.width=(LABEL_W-12)+'px';
    lbl.textContent=tdef.name;
    row.appendChild(lbl);

    // Spans for this pid
    for(var j=0;j<spans.length;j++){
      var s=spans[j];
      if(s.pid!==tdef.pid)continue;
      var left=(s.start-tMin)*PX_PER_US;
      var w=Math.max((s.end-s.start)*PX_PER_US, 1.5);
      var bar=document.createElement('div');
      bar.className='span-bar'+(s.cat==='gc'?' gc':'');
      bar.style.left=left+'px';
      bar.style.top='3px';
      bar.style.width=w+'px';
      bar.style.height=(tdef.h-6)+'px';
      bar.style.backgroundColor=tdef.color+'99';
      bar.title=s.name;
      if(w>30){
        var txt=document.createElement('span');
        txt.className='inner-text';
        txt.textContent=s.name.length>20?s.name.slice(0,18)+'..':s.name;
        txt.style.lineHeight=(tdef.h-6)+'px';
        bar.appendChild(txt);
      }
      bar._spanData=s;
      bar.addEventListener('mouseenter',function(e){
        var sd=this._spanData;
        var dur=sd.end-sd.start;
        var durStr=dur<1?'instant':(dur<1000?dur.toFixed(1)+'us':(dur/1000).toFixed(1)+'ms');
        var h='<div class="tt">'+sd.name+'</div><div class="kv">';
        h+='<span class="key">Duration</span><span class="val">'+durStr+'</span>';
        h+='<span class="key">Start</span><span class="val">'+(sd.start/1000).toFixed(3)+'ms</span>';
        h+='<span class="key">End</span><span class="val">'+(sd.end/1000).toFixed(3)+'ms</span>';
        h+='<span class="key">Category</span><span class="val">'+(sd.cat||'?')+'</span>';
        var args=sd.args||{};
        for(var k in args){
          var v=args[k];
          h+='<span class="key">'+k+'</span><span class="val">'+(typeof v==='number'?(v<1?v.toFixed(3):v.toLocaleString()):v)+'</span>';
        }
        h+='</div>';
        ttEl.innerHTML=h;
        ttEl.style.left=(e.clientX+14)+'px';ttEl.style.top=(e.clientY+14)+'px';
        ttEl.style.display='block';
      });
      bar.addEventListener('mouseleave',function(){ttEl.style.display='none';});
      row.appendChild(bar);
    }

    // Instants for this pid
    for(var j=0;j<instants.length;j++){
      var inst=instants[j];
      if(inst.pid!==tdef.pid)continue;
      var cx=(inst.ts-tMin)*PX_PER_US;
      var diam=document.createElement('div');
      diam.className='instant-diamond';
      diam.style.left=cx+'px';
      diam.style.top=(tdef.h/2)+'px';
      diam.style.backgroundColor=tdef.color;
      diam._instData=inst;
      diam.addEventListener('mouseenter',function(e){
        var id=this._instData;
        var h='<div class="tt">'+id.name+'</div><div class="kv">';
        h+='<span class="key">Time</span><span class="val">'+(id.ts/1000).toFixed(3)+'ms</span>';
        var args=id.args||{};
        for(var k in args){
          var v=args[k];
          h+='<span class="key">'+k+'</span><span class="val">'+(typeof v==='number'?(v<1?v.toFixed(3):v.toLocaleString()):v)+'</span>';
        }
        h+='</div>';
        ttEl.innerHTML=h;
        ttEl.style.left=(e.clientX+14)+'px';ttEl.style.top=(e.clientY+14)+'px';
        ttEl.style.display='block';
      });
      diam.addEventListener('mouseleave',function(){ttEl.style.display='none';});
      row.appendChild(diam);
    }

    tl.appendChild(row);
    groupY+=tdef.h+H_GAP;
  }

  document.getElementById('range').textContent=
    (tMin/1000).toFixed(1)+' - '+(tMax/1000).toFixed(1)+' ms';
}

// Zoom buttons
document.getElementById('bzi').onclick=function(){
  PX_PER_US*=2;render();
};
document.getElementById('bzo').onclick=function(){
  PX_PER_US=Math.max(PX_PER_US/2, 1200/TOTAL_US);
  render();
};
document.getElementById('bfit').onclick=function(){
  PX_PER_US=1200/TOTAL_US;render();
};
document.getElementById('bgc').onclick=function(){
  var gcSpans=[];
  for(var i=0;i<spans.length;i++){if(spans[i].cat==='gc')gcSpans.push(spans[i]);}
  if(gcSpans.length>0){
    var gcMin=gcSpans[0].start,gcMax=gcSpans[gcSpans.length-1].end;
    var m=100000;
    tMin=Math.max(0,gcMin-m);tMax=gcMax+m;
    PX_PER_US=1200/(tMax-tMin);
    render();
  }
};
document.getElementById('wrap').addEventListener('wheel',function(e){
  e.preventDefault();
  var zoom=e.deltaY<0?1.4:0.7;
  PX_PER_US*=zoom;
  PX_PER_US=Math.max(PX_PER_US, 1200/TOTAL_US/100);
  render();
},{passive:false});

// Legend
var leg=document.getElementById('leg');
for(var i=0;i<TRACKS.length;i++){
  leg.innerHTML+='<div class="leg-i"><div class="leg-s" style="background:'+TRACKS[i].color+'"></div>'+TRACKS[i].name+'</div>';
}

// Stats
var gcCount=0,totalStall=0,storeCount=0,loadCount=0,asyncLoad=0,deferredStore=0;
for(var i=0;i<spans.length;i++){
  var s=spans[i];
  if(s.cat==='gc'&&s.name==='SSD_GC'){gcCount++;totalStall+=s.end-s.start;}
  if(s.cat==='kv_store')storeCount++;
  if(s.cat==='kv_load')loadCount++;
  if(s.name&&s.name.indexOf('ASYNC')>=0)asyncLoad++;
  if(s.name&&s.name.indexOf('DEFER')>=0)deferredStore++;
}
gcCount=Math.floor(gcCount/2);storeCount=Math.floor(storeCount/2);loadCount=Math.floor(loadCount/2);
asyncLoad=Math.floor(asyncLoad/2);deferredStore=Math.floor(deferredStore/2);

document.getElementById('stats').innerHTML=
  '<div class="stat"><div class="v">'+gcCount+'</div><div class="l">GC Passes</div></div>'+
  '<div class="stat"><div class="v">'+(totalStall/1000).toFixed(1)+'ms</div><div class="l">Total GC Stall</div></div>'+
  '<div class="stat"><div class="v">'+storeCount+'</div><div class="l">KV Store Ops</div></div>'+
  '<div class="stat"><div class="v">'+loadCount+'</div><div class="l">KV Load Ops</div></div>'+
  '<div class="stat"><div class="v">'+asyncLoad+'</div><div class="l">Async Loads</div></div>'+
  '<div class="stat"><div class="v">'+deferredStore+'</div><div class="l">Deferred Stores</div></div>'+
  '<div class="stat"><div class="v">'+spans.length+'</div><div class="l">Span Events</div></div>'+
  '<div class="stat"><div class="v">'+instants.length+'</div><div class="l">Instant Events</div></div>'+
  '<div class="stat"><div class="v">'+(TOTAL_US/1000).toFixed(0)+'ms</div><div class="l">Total Sim Time</div></div>';

document.getElementById('sub').textContent=
  'Events:'+EVENTS.length+' | GC:'+gcCount+' passes | Store:'+storeCount+
  ' | Load:'+loadCount+' | Async:'+asyncLoad+' | Deferred:'+deferredStore+
  ' | Time:'+(TOTAL_US/1000).toFixed(0)+'ms';

// Initial render
render();
"""


def merge_events(*sources: list[dict]) -> list[dict]:
    seen = set()
    merged = []
    for events in sources:
        for e in events:
            key = (e.get("ph"), e.get("name"), e.get("ts"), e.get("pid"), e.get("tid"))
            if key not in seen:
                seen.add(key)
                merged.append(e)
    merged.sort(key=lambda e: (e.get("ts", 0) or 0,))
    return merged


def main():
    trace_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        REPO / "outputs" / "gc_trace" / "gc_trace_s42"
    )
    trace_dir = Path(trace_dir)

    # Load simulator chrome trace
    sim_events = []
    for f in trace_dir.parent.rglob("chrome_trace.json"):
        with open(f, encoding="utf-8") as fh:
            sim_events = json.load(fh).get("traceEvents", [])
        print(f"Simulator: {len(sim_events)} events")
        break

    # Load hooks chrome trace
    hook_file = trace_dir / "gc_trace_chrome.json"
    hook_events = []
    if hook_file.exists():
        with open(hook_file, encoding="utf-8") as f:
            hook_events = json.load(f).get("traceEvents", [])
        print(f"Hooks: {len(hook_events)} events")

    all_events = merge_events(sim_events, hook_events)
    print(f"Merged: {len(all_events)} events")

    # Verify data integrity
    ph_count = {}
    for e in all_events:
        ph_count[e.get("ph", "?")] = ph_count.get(e.get("ph", "?"), 0) + 1
    print(f"Phases: {ph_count}")

    html = build_html(all_events)
    out = trace_dir / "gc_timeline.html"
    out.write_text(html, encoding="utf-8")
    print(f"HTML: {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
