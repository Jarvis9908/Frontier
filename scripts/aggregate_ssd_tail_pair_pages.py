#!/usr/bin/env python3
"""Aggregate all G2 pair charts for each model into one readable page."""

from __future__ import annotations

import argparse
import html
import os
from pathlib import Path


MODELS = {
    "v4": {
        "name": "DeepSeek-V4-Pro",
        "parallelism": "TP8 × DP8 × EP64",
        "page_name": "deepseek-v4-pro",
    },
    "k3": {
        "name": "Kimi-K3",
        "parallelism": "TP8 × DP16 × EP128",
        "page_name": "kimi-k3",
    },
}
ARMS = (
    ("avg", "avg", "0.065 ms/chunk normal latency; p_gc=0"),
    ("p999", "p999", "8 ms/chunk tail; p_gc=1"),
    ("p9999", "p9999", "16 ms/chunk tail; p_gc=1"),
    ("p99999", "p99999", "32 ms/chunk tail; p_gc=1"),
)
PHASES = (
    ("controlled", "Controlled"),
    ("online_stress", "Online stress"),
)


def _conditions_html() -> str:
    arm_rows = "".join(
        f"<tr><td>{html.escape(label)}</td><td>{html.escape(condition)}</td></tr>"
        for _, label, condition in ARMS
    )
    return f"""
<section class="conditions" aria-labelledby="g2-conditions-title">
  <h2 id="g2-conditions-title">G2 条件：transition_tail</h2>
  <table class="conditions-table">
    <thead><tr><th>实验因素</th><th>设置</th></tr></thead>
    <tbody>
      <tr><td>Tail 方式</td><td>forced scalar latency；不按模型分层，只按 I/O tail 从小到大分档</td></tr>
      <tr><td>Tail 注入粒度</td><td>每个注册的 RDMA chunk 注入一次；chunk/buffer = 256 MiB</td></tr>
      <tr><td>模型并行</td><td>本页模型配置见标题；V4: TP8 × DP8 × EP64，K3: TP8 × DP16 × EP128</td></tr>
      <tr><td>KV 来源</td><td>RPS-only、forced RPS prefix source；CPU/本地 SSD 容量为 0</td></tr>
      <tr><td>加载策略</td><td>layerwise analytic LOAD/RECOMPUTE，one-layer-ahead，load pipeline depth = 1</td></tr>
      <tr><td>预测失败</td><td>predictor recall = 0.68；失败时不进入 LOAD/RECOMPUTE 判断，强制 wait-only LOAD；实际 tail 仍计入物理加载时延</td></tr>
      <tr><td>输入长度</td><td>32K、64K、128K、256K、512K、1M</td></tr>
      <tr><td>实验阶段</td><td>Controlled（2 请求）与 online stress（31 请求）均保留</td></tr>
    </tbody>
  </table>
  <table class="arm-table">
    <thead><tr><th>Tail 档位</th><th>G2 设置</th></tr></thead>
    <tbody>{arm_rows}</tbody>
  </table>
  <p class="ratio-note">每张 pair 图：实线 = analytic TTFT；点划线 = 同档位 wait-only（总是 LOAD）；虚线 = analytic / wait-only × 100%。100% 表示无变化，低于 100% 表示 analytic 更快。</p>
</section>
"""


def _page(model: str, pair_root: Path, page_root: Path) -> str:
    model_info = MODELS[model]
    sections: list[str] = []
    for phase, phase_label in PHASES:
        charts: list[str] = []
        for arm, arm_label, condition in ARMS:
            chart = Path(phase) / f"{model}_{arm}.html"
            chart_abs = pair_root / chart
            if not chart_abs.exists():
                raise FileNotFoundError(chart_abs)
            chart_src = Path(os.path.relpath(chart_abs, page_root)).as_posix()
            charts.append(
                f"""
<article class="pair" aria-labelledby="{phase}-{model}-{arm}-title">
  <h3 id="{phase}-{model}-{arm}-title">{html.escape(arm_label)} · {html.escape(condition)}</h3>
  <iframe src="{chart_src}" title="{html.escape(model_info['name'])} {html.escape(arm_label)} {html.escape(phase_label)} pair chart" loading="lazy"></iframe>
</article>
"""
            )
        sections.append(
            f"<section class=\"phase\" aria-labelledby=\"{phase}-title\">\n"
            f"<h2 id=\"{phase}-title\">{html.escape(phase_label)}</h2>\n"
            + "\n".join(charts)
            + "\n</section>"
        )

    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>G2 · {html.escape(model_info['name'])} · pair comparisons</title>
<style>
  :root {{ color-scheme: light; font-family: Arial, sans-serif; color: #1f2937; background: #ffffff; }}
  body {{ margin: 24px auto; max-width: 1120px; line-height: 1.45; }}
  h1 {{ margin: 0 0 4px; font-size: 25px; }}
  h2 {{ margin: 24px 0 10px; font-size: 20px; border-bottom: 1px solid #d1d5db; padding-bottom: 5px; }}
  h3 {{ margin: 18px 0 4px; font-size: 16px; font-weight: 600; }}
  .subtitle, .ratio-note {{ color: #4b5563; font-size: 13px; }}
  .conditions-table, .arm-table {{ border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #d1d5db; padding: 6px 8px; vertical-align: top; text-align: left; }}
  th {{ font-weight: 600; }}
  .conditions-table th:first-child, .conditions-table td:first-child {{ width: 150px; }}
  .arm-table th:first-child, .arm-table td:first-child {{ width: 150px; }}
  .phase {{ margin-top: 22px; }}
  .pair {{ margin: 0 0 22px; }}
  iframe {{ display: block; width: 100%; height: 760px; border: 0; overflow: hidden; }}
  @media (max-width: 700px) {{
    body {{ margin: 14px; }}
    h1 {{ font-size: 21px; }}
    iframe {{ height: 820px; }}
  }}
</style>
<body>
<h1>G2 · {html.escape(model_info['name'])} · wait-only / analytic pair comparisons</h1>
<p class="subtitle">模型并行：{html.escape(model_info['parallelism'])} · 每个 tail 档位一组 wait-only 与 analytic 对比</p>
{_conditions_html()}
{''.join(sections)}
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair-root",
        type=Path,
        default=Path("outputs/experiments/ssd_tail_latency_groups_chunk_tail_g2_rerun/pair_comparisons"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/experiments/ssd_tail_latency_groups_chunk_tail_g2_rerun/model_pages"),
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for model, model_info in MODELS.items():
        path = args.output_root / f"{model_info['page_name']}-g2-pairs.html"
        path.write_text(_page(model, args.pair_root, args.output_root), encoding="utf-8")
        print(path)
    index_lines = [
        "# G2 model pages",
        "",
        "每页汇总一个模型的 4 个 tail 档位 × controlled/online stress pair 图，并附 G2 条件。",
        "",
    ]
    for model_info in MODELS.values():
        filename = f"{model_info['page_name']}-g2-pairs.html"
        index_lines.append(f"- [{model_info['name']}]({filename})")
    (args.output_root / "index.md").write_text("\n".join(index_lines), encoding="utf-8")
    print(args.output_root / "index.md")


if __name__ == "__main__":
    main()
