#!/usr/bin/env python3
"""Aggregate all G3 paired charts into one standalone page per model.

The per-pair chart generator is intentionally reused so the aggregate pages
have the same positive ratio semantics and the same wait-only/analytic
rendering as the individual charts.  A page contains both experiment phases
and all four G3 tail arms for one model.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from pathlib import Path
from typing import Any

import plot_ssd_tail_pair_comparisons as pair


GROUP = "g3"
PHASES = ("controlled", "online_stress")
PHASE_LABELS = {
    "controlled": "Controlled",
    "online_stress": "Online stress",
}
MODEL_PAGE_NAMES = {
    "v4": "g3-v4-all-pairs.html",
    "k3": "g3-k3-all-pairs.html",
}


def _unique_svg(svg: str, key: str) -> str:
    """Avoid duplicate SVG accessibility IDs when charts share one document."""

    safe_key = re.sub(r"[^a-zA-Z0-9_-]+", "-", key)
    svg = svg.replace(
        'aria-labelledby="title desc"',
        f'aria-labelledby="title-{safe_key} desc-{safe_key}"',
        1,
    )
    svg = svg.replace(
        '<title id="title">',
        f'<title id="title-{safe_key}">',
        1,
    )
    svg = svg.replace(
        '<desc id="desc">',
        f'<desc id="desc-{safe_key}">',
        1,
    )
    return svg


def _load_experiment_metadata(input_path: Path) -> dict[str, Any]:
    root = input_path.parent
    metadata: dict[str, Any] = {}
    summary_path = root / "summary.json"
    if summary_path.exists():
        metadata["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))

    manifest_path = root / "manifest.csv"
    phase_values: dict[str, dict[str, set[str]]] = {}
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row.get("tail_group") != GROUP or row.get("status") != "ok":
                    continue
                phase = row.get("phase", "")
                if phase not in PHASES:
                    continue
                values = phase_values.setdefault(
                    phase,
                    {"num_requests": set(), "target_utilization": set()},
                )
                if row.get("num_requests"):
                    values["num_requests"].add(row["num_requests"])
                if row.get("target_utilization"):
                    values["target_utilization"].add(row["target_utilization"])
    metadata["phase_values"] = phase_values
    audit_path = root / GROUP / "audit.json"
    if audit_path.exists():
        metadata["audit"] = json.loads(audit_path.read_text(encoding="utf-8"))
    return metadata


def _phase_condition_text(metadata: dict[str, Any], phase: str) -> str:
    values = metadata.get("phase_values", {}).get(phase, {})
    requests = ", ".join(sorted(values.get("num_requests", set()))) or "n/a"
    utilization = ", ".join(sorted(values.get("target_utilization", set())))
    if utilization:
        return f"{PHASE_LABELS[phase]}: {requests} requests, target utilization {utilization}"
    return f"{PHASE_LABELS[phase]}: {requests} requests"


def _summary_rows(
    pairs_by_phase: dict[str, dict[tuple[str, str], list[dict[str, Any]]]],
    model: str,
) -> str:
    rows: list[str] = []
    for phase in PHASES:
        for arm in pair.ARMS:
            records = pairs_by_phase[phase][(model, arm)]
            ratios = [float(record["ratio_pct"]) for record in records]
            improved = sum(ratio < 100.0 for ratio in ratios)
            rows.append(
                "<tr>"
                f"<td>{html.escape(PHASE_LABELS[phase])}</td>"
                f"<td>{html.escape(pair._arm_label(GROUP, arm))}</td>"
                f"<td>{sum(ratios) / len(ratios):.2f}%</td>"
                f"<td>{min(ratios):.2f}%</td>"
                f"<td>{max(ratios):.2f}%</td>"
                f"<td>{improved}/{len(ratios)}</td>"
                "</tr>"
            )
    return "".join(rows)


def _chart_cards(
    pairs_by_phase: dict[str, dict[tuple[str, str], list[dict[str, Any]]]],
    model: str,
    pair_root: Path,
) -> str:
    cards: list[str] = []
    for arm in pair.ARMS:
        chart_blocks: list[str] = []
        for phase in PHASES:
            records = pairs_by_phase[phase][(model, arm)]
            key = f"{model}-{arm}-{phase}"
            svg = _unique_svg(pair._svg(records, GROUP, model, arm, phase), key)
            source = pair_root / phase / f"{model}_{arm}.html"
            chart_blocks.append(
                "<div class=\"phase-chart\">"
                f"<h4>{html.escape(PHASE_LABELS[phase])}</h4>"
                f"{svg}"
                f"<p class=\"source\"><a href=\"../pair_comparisons/{phase}/{source.name}\">Open standalone pair chart</a></p>"
                "</div>"
            )
        cards.append(
            f"<section class=\"arm-card\" data-arm=\"{html.escape(arm)}\">"
            f"<h3>{html.escape(pair._arm_label(GROUP, arm))}</h3>"
            "<div class=\"phase-grid\">"
            + "".join(chart_blocks)
            + "</div></section>"
        )
    return "".join(cards)


def _document(
    model: str,
    pairs_by_phase: dict[str, dict[tuple[str, str], list[dict[str, Any]]]],
    metadata: dict[str, Any],
    pair_root: Path,
) -> str:
    model_name = pair.MODEL_NAMES[model]
    summary = metadata.get("summary", {})
    audit = metadata.get("audit", {})
    total_runs = summary.get("total_runs", "n/a")
    ok_runs = summary.get("ok_runs", "n/a")
    missing = audit.get("missing_load_start_count_total", "n/a")
    pair_table = pair_root / "g3_pair_comparisons_controlled.md"
    online_table = pair_root / "g3_pair_comparisons_online_stress.md"
    arm_css = "\n".join(
        f"  .arm-card[data-arm=\"{arm}\"] .analytic, .arm-card[data-arm=\"{arm}\"] .ratio {{ stroke: {color}; }}\n"
        f"  .arm-card[data-arm=\"{arm}\"] .analytic-point, .arm-card[data-arm=\"{arm}\"] .ratio-point {{ fill: {color}; }}"
        for arm, color in pair.ARM_COLORS.items()
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>G3 · {html.escape(model_name)} · all paired comparisons</title>
<style>
  :root {{ color-scheme: light; font-family: Inter, Segoe UI, Arial, sans-serif; color: #172033; background: #f6f8fb; }}
  body {{ margin: 0; padding: 28px; max-width: 1900px; margin-inline: auto; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; }}
  h2 {{ margin: 28px 0 12px; font-size: 21px; }}
  h3 {{ margin: 0 0 8px; font-size: 18px; color: #172033; }}
  h4 {{ margin: 0 0 4px; font-size: 14px; color: #4b5563; }}
  p {{ line-height: 1.45; }}
  .subtitle {{ margin: 0 0 18px; color: #526071; }}
  .conditions {{ background: #ffffff; border: 1px solid #dbe2ea; border-left: 5px solid #7c3aed; border-radius: 10px; padding: 16px 20px; box-shadow: 0 2px 8px rgba(15, 23, 42, .04); }}
  .conditions ul {{ margin: 8px 0 0; padding-left: 22px; }}
  .conditions li {{ margin: 5px 0; }}
  .formula {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; background: #f1f5f9; padding: 2px 5px; border-radius: 4px; }}
  .legend-note {{ margin: 14px 0 0; padding: 10px 14px; background: #eef2ff; border-radius: 8px; color: #334155; }}
  .arm-card {{ margin-top: 18px; background: #ffffff; border: 1px solid #dbe2ea; border-radius: 10px; padding: 14px; box-shadow: 0 2px 8px rgba(15, 23, 42, .04); }}
  .phase-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  .phase-chart {{ min-width: 0; border: 1px solid #e5e7eb; border-radius: 8px; padding: 8px; background: #fcfdff; }}
  svg.pair-chart {{ display: block; width: 100%; height: auto; overflow: visible; }}
  text {{ fill: #1f2937; font-size: 12px; }}
  .title {{ font-size: 19px; font-weight: 600; }}
  .axis-title {{ font-size: 12px; }}
  .grid {{ stroke: #d1d5db; stroke-opacity: .7; stroke-width: 1; }}
  .axis {{ stroke: #374151; stroke-width: 1; }}
  .reference {{ stroke: #6b7280; stroke-dasharray: 2 4; stroke-width: 1; opacity: .75; }}
  .reference-label {{ fill: #6b7280; font-size: 11px; }}
  .wait {{ fill: none; stroke: #6b7280; stroke-width: 2.4; stroke-dasharray: 3 4; }}
  .analytic {{ fill: none; stroke-width: 2.8; }}
  .ratio {{ fill: none; stroke-width: 2.5; stroke-dasharray: 8 5; }}
  .wait-point {{ fill: #6b7280; stroke: #ffffff; stroke-width: 1.5; }}
  .analytic-point, .ratio-point {{ stroke: #ffffff; stroke-width: 1.5; }}
  .legend {{ stroke-width: 2.5; }}
  .legend.wait {{ stroke-dasharray: 3 4; }}
  .legend.ratio {{ stroke-dasharray: 8 5; }}
  .legend-label {{ dominant-baseline: middle; }}
  .source {{ margin: 2px 4px 0; font-size: 12px; text-align: right; }}
  .source a, a {{ color: #2563eb; }}
  table {{ border-collapse: collapse; width: 100%; background: #ffffff; border: 1px solid #dbe2ea; font-variant-numeric: tabular-nums; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; padding: 8px 10px; text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ font-weight: 650; background: #f8fafc; }}
  .footnote {{ color: #64748b; font-size: 13px; }}
  @media (max-width: 1050px) {{ .phase-grid {{ grid-template-columns: 1fr; }} }}
{arm_css}
</style>
<body>
<h1>G3 · {html.escape(model_name)}</h1>
<p class="subtitle">按模型汇总的全部 wait-only / analytic paired charts：4 档 tail × controlled / online stress。</p>

<section class="conditions">
  <strong>G3 实验条件</strong>
  <ul>
    <li>tail 分组：<b>high_tail</b>，模式为 <b>forced_scalar_latency</b>；tail 按每个注册 RDMA chunk 注入，不是每层只注入一次。</li>
    <li>四档 tail：avg = <b>0.065 ms/chunk</b>；p999 = <b>32 ms/chunk</b>；p9999 = <b>64 ms/chunk</b>；p99999 = <b>128 ms/chunk</b>。</li>
    <li>RPS chunk/buffer = <b>256 MiB</b>；predictor recall = <b>0.68</b>。</li>
    <li>预测成功才进入 LOAD / RECOMPUTE 比较；预测失败强制走 LOAD，不进入比较，但实际产生的 tail 仍计入该请求时延。</li>
    <li>{html.escape(_phase_condition_text(metadata, "controlled"))}；{html.escape(_phase_condition_text(metadata, "online_stress"))}。</li>
    <li>实验完成度：<b>{html.escape(str(ok_runs))}/{html.escape(str(total_runs))}</b> runs 成功；missing load start = <b>{html.escape(str(missing))}</b>。</li>
  </ul>
  <p class="legend-note">图例：灰色点划线 = wait-only（总是 LOAD）；实线 = analytic；彩色虚线 = 正数比例 <span class="formula">analytic TTFT / wait-only TTFT × 100%</span>。比例 100% 表示不变，低于 100% 表示 analytic 更快，高于 100% 表示退化。</p>
</section>

<h2>四档 tail 对比图</h2>
{_chart_cards(pairs_by_phase, model, pair_root)}

<h2>该模型的汇总表</h2>
<table>
  <thead><tr><th>Phase</th><th>Tail arm</th><th>mean ratio</th><th>min ratio</th><th>max ratio</th><th>points &lt; 100%</th></tr></thead>
  <tbody>{_summary_rows(pairs_by_phase, model)}</tbody>
</table>
<p class="footnote">详细逐输入长度表：<a href="../pair_comparisons/g3_pair_comparisons_controlled.md">controlled Markdown</a> · <a href="../pair_comparisons/g3_pair_comparisons_online_stress.md">online stress Markdown</a>。这些页面只汇总已完成的 G3 数据，不改变实验或比值定义。</p>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "outputs/experiments/ssd_tail_latency_groups_chunk_tail_g3/summary_metrics.csv"
        ),
    )
    parser.add_argument(
        "--pair-root",
        type=Path,
        default=Path(
            "outputs/experiments/ssd_tail_latency_groups_chunk_tail_g3/pair_comparisons"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "outputs/experiments/ssd_tail_latency_groups_chunk_tail_g3/model_pages"
        ),
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    pairs_by_phase = {
        phase: pair._read_pairs(args.input, GROUP, phase) for phase in PHASES
    }
    metadata = _load_experiment_metadata(args.input)
    page_paths: dict[str, Path] = {}
    for model in pair.MODELS:
        output_path = args.output_root / MODEL_PAGE_NAMES[model]
        output_path.write_text(
            _document(model, pairs_by_phase, metadata, args.pair_root),
            encoding="utf-8",
        )
        page_paths[model] = output_path
        print(f"{model}: {output_path}")

    index_lines = [
        "# G3 model aggregate pages",
        "",
        "每页一个模型，包含 4 档 tail、controlled 和 online stress 的全部 paired charts。",
        "",
    ]
    for model in pair.MODELS:
        index_lines.append(
            f"- [{pair.MODEL_NAMES[model]}]({page_paths[model].name})"
        )
    index_lines += [
        "",
        "- [G3 pair charts and tables](../pair_comparisons/index.md)",
    ]
    (args.output_root / "index.md").write_text("\n".join(index_lines), encoding="utf-8")
    print(f"index: {args.output_root / 'index.md'}")


if __name__ == "__main__":
    main()
