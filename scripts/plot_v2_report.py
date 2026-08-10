#!/usr/bin/env python3
"""Generate figures for the v2 agent-GC formal report.

Reads summary_metrics_v2.csv / manifest.csv / run dirs under
outputs/experiments/ssd_gc_longtail_v2 and writes PNGs to
<root>/plots/.

Usage:
  python scripts/plot_v2_report.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "experiments" / "ssd_gc_longtail_v2"
PLOTS = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "experiments"
    / "figures"
)

COMBOS = [(1e-2, 100), (1e-2, 500), (1e-2, 1000), (1e-1, 1000)]
COMBOLABEL = {c: f"p={c[0]:g}\nM={int(c[1])}ms" for c in COMBOS}
LENGTHS = (32768, 65536, 131072, 262144, 524288, 1048576)
MODELS = ("v4", "k3")


def load_metrics_rows() -> list[dict]:
    with open(ROOT / "summary_metrics_v2.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_manifest() -> list[dict]:
    with open(ROOT / "manifest.csv", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def find_dir(run_id: str) -> Path | None:
    for md in ("deepseek_ai_deepseek_v4_pro", "moonshotai_kimi_k3"):
        base = ROOT / md / "online_serving"
        if not base.exists():
            continue
        for cand in {run_id, run_id.replace(".", "_"), run_id.lower().replace(".", "_")}:
            p = base / cand
            if p.is_dir():
                return p
    return None


def fnum(v: str | None) -> float | None:
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def util_of(run_dir: Path) -> float | None:
    req = run_dir / "request_metrics.csv"
    sysm = run_dir / "system_metrics.json"
    if not req.exists() or not sysm.exists():
        return None
    busy = 0.0
    with open(req, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                busy += float(r.get("prefill_execution_plus_preemption") or 0) + float(
                    r.get("decode_e2e_time") or 0
                )
            except ValueError:
                pass
    dur = (
        json.loads(sysm.read_text(encoding="utf-8")).get("throughput_metrics") or {}
    ).get("total_duration_seconds")
    return round(busy / 1000.0 / dur, 3) if dur else None


def warm_ttfts(run_dir: Path, length: int, hit: float) -> list[float]:
    req = run_dir / "request_metrics.csv"
    if not req.exists():
        return []
    threshold = 0.9 * length * hit
    out = []
    with open(req, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                cached = int(float(r.get("request_cached_prefill_tokens") or 0))
                ttft = float(r["ttft"])
            except (KeyError, ValueError):
                continue
            if cached >= threshold:
                out.append(ttft)
    return out


def _load_system_rows() -> list[dict]:
    with open(ROOT / "system_perf_v2.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _sys_pick(rows, model, L, p, M, phase="v2_gc_grid"):
    return next(
        (
            r
            for r in rows
            if r.get("phase") == phase
            and r.get("model") == model
            and int(r.get("length")) == L
            and abs(float(r.get("p_prob")) - p) < 1e-12
            and abs(float(r.get("m_ms")) - M) < 1e-9
        ),
        None,
    )


def fig_critical_curve() -> None:
    """Relative TTFT inflation (%) vs input length, linear scale."""
    rows = _load_system_rows()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    colors = ["#4C72B0", "#6BAED6", "#DD8452", "#C44E52"]
    for ax, model in zip(axes, MODELS):
        for combo, color in zip(COMBOS, colors):
            vals = [
                fnum(_sys_pick(rows, model, L, combo[0], combo[1]).get(
                    "relative_ttft_inflation_pct"
                ))
                or 0
                for L in LENGTHS
            ]
            ax.plot(
                range(len(LENGTHS)),
                vals,
                marker="o",
                color=color,
                label=COMBOLABEL[combo],
                lw=1.6,
            )
        opt_vals = [
            fnum(_sys_pick(rows, model, L, 1e-4, 10, "v2_opt_pairs").get(
                "relative_ttft_inflation_pct"
            ))
            or 0
            for L in LENGTHS
        ]
        ax.plot(
            range(len(LENGTHS)),
            opt_vals,
            marker="s",
            linestyle="--",
            color="#2CA02C",
            label="极限优化 (1e-4,10ms)",
            lw=1.6,
        )
        ax.set_xticks(range(len(LENGTHS)))
        ax.set_xticklabels(["32K", "64K", "128K", "256K", "512K", "1M"])
        ax.set_xlabel("输入长度")
        ax.set_ylim(0, 165)
        ax.set_title("DeepSeek-V4-Pro" if model == "v4" else "Kimi-K3")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("相对 TTFT 膨胀 (%)，vs 同负载 no-GC warm p50")
    fig.suptitle("GC 强度 × 上下文长度：相对膨胀（线性）——长度越长掩蔽越强")
    fig.tight_layout()
    fig.savefig(PLOTS / "fig1_critical_curve.png", dpi=140)
    plt.close(fig)


def fig_ratio_heatmap() -> None:
    rows = _load_system_rows()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, model in zip(axes, MODELS):
        mat = []
        for combo in COMBOS:
            line = []
            for L in LENGTHS:
                r = _sys_pick(rows, model, L, combo[0], combo[1])
                v = fnum(r.get("relative_ttft_inflation_pct")) if r else 0
                line.append(v or 0)
            mat.append(line)
        opt_line = [
            fnum(_sys_pick(rows, model, L, 1e-4, 10, "v2_opt_pairs").get(
                "relative_ttft_inflation_pct"
            ))
            or 0
            for L in LENGTHS
        ]
        mat.append(opt_line)
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=160)
        ax.set_xticks(range(len(LENGTHS)))
        ax.set_xticklabels(["32K", "64K", "128K", "256K", "512K", "1M"])
        ax.set_yticks(range(len(COMBOS) + 1))
        ax.set_yticklabels(
            [f"p={c[0]:g}, M={int(c[1])}ms" for c in COMBOS]
            + ["极限优化 (1e-4,10ms)"]
        )
        ax.set_title("DeepSeek-V4-Pro" if model == "v4" else "Kimi-K3")
        for i in range(len(COMBOS) + 1):
            for j in range(len(LENGTHS)):
                ax.text(j, i, f"{mat[i][j]:.0f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, label="相对 TTFT 膨胀 (%)")
    fig.suptitle("相对 TTFT 膨胀热力图（线性）——短长度 × 强 GC 最红")
    fig.tight_layout()
    fig.savefig(PLOTS / "fig2_p99_ratio_heatmap.png", dpi=140)
    plt.close(fig)


def fig_ecdf(manifest: list[dict]) -> None:
    cells = [
        ("v4", 32768, (1e-1, 1000)),
        ("v4", 131072, (1e-1, 1000)),
        ("v4", 1048576, (1e-1, 1000)),
        ("v4", 32768, (1e-2, 1000)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (model, L, combo) in zip(axes.flat, cells):
        gc = next(
            (
                x
                for x in manifest
                if x["phase"] == "v2_gc_grid"
                and x["model"] == model
                and int(x["length"]) == L
                and x["arm"] == "rps_gc"
                and abs(float(x["m_ms"]) - combo[1]) < 1e-9
                and abs(float(x["p_prob"]) - combo[0]) < 1e-12
            ),
            None,
        )
        ng = next(
            (
                x
                for x in manifest
                if x["phase"] == "v2_gc_grid"
                and x["model"] == model
                and int(x["length"]) == L
                and x["arm"] == "rps_nogc"
            ),
            None,
        )
        for row, label, color in ((ng, "no-GC", "#4C72B0"), (gc, "GC", "#C44E52")):
            if row is None:
                continue
            d = find_dir(row["run_id"])
            if d is None:
                continue
            vals = sorted(warm_ttfts(d, L, 0.95))
            if not vals:
                continue
            y = [i / len(vals) for i in range(1, len(vals) + 1)]
            ax.plot([v / 1000 for v in vals], y, label=label, color=color, lw=1.6)
        opt_row = next(
            (
                x
                for x in manifest
                if x["phase"] == "v2_opt_pairs"
                and x["model"] == model
                and int(x["length"]) == L
                and x["arm"] == "rps_gc"
            ),
            None,
        )
        if opt_row is not None:
            d = find_dir(opt_row["run_id"])
            if d is not None:
                vals = sorted(warm_ttfts(d, L, 0.95))
                if vals:
                    y = [i / len(vals) for i in range(1, len(vals) + 1)]
                    ax.plot(
                        [v / 1000 for v in vals],
                        y,
                        label="极限优化",
                        color="#2CA02C",
                        lw=1.4,
                        ls="--",
                    )
        ax.set_xlabel("TTFT (s)")
        ax.set_xlim(0, 80)
        ax.set_ylabel("ECDF")
        ax.set_title(f"{L // 1024}K, p={combo[0]:g}, M={int(combo[1])}ms")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        "V4 warm TTFT ECDF（线性轴）：强 GC 明显右移，弱 GC 几乎重合；"
        "1M 强 GC 位移最小（掩蔽）"
    )
    fig.tight_layout()
    fig.savefig(PLOTS / "fig3_ecdf.png", dpi=140)
    plt.close(fig)


def fig_exposure_goodput(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, model in zip(axes, MODELS):
        for L, offset, hatch in ((32768, -0.15, ""), (131072, 0.15, "//")):
            exp, gp = [], []
            for combo in COMBOS:
                r = next(
                    (
                        x
                        for x in rows
                        if x["phase"] == "v2_gc_grid"
                        and x["model"] == model
                        and int(x["length"]) == L
                        and abs(float(x["m_ms"]) - combo[1]) < 1e-9
                        and abs(float(x["p_prob"]) - combo[0]) < 1e-12
                    ),
                    None,
                )
                exp.append(fnum(r.get("warm_exposure_rate")) if r else 0)
                gp.append(fnum(r.get("goodput_warm_pct")) if r else 100)
            xs = [i + offset for i in range(len(COMBOS))]
            ax.bar(xs, exp, width=0.3, label=f"{L // 1024}K 暴露率", hatch=hatch)
            if L == 32768:
                opt_row = next(
                    (
                        x
                        for x in rows
                        if x["phase"] == "v2_opt_pairs"
                        and x["model"] == model
                        and int(x["length"]) == L
                    ),
                    None,
                )
                oe = fnum(opt_row.get("warm_exposure_rate")) if opt_row else 0
                ax.axhline(oe, color="#2CA02C", ls="--", lw=1.4,
                           label=f"极限优化暴露率={oe}")
            r_strong = next(
                (
                    x
                    for x in rows
                    if x["phase"] == "v2_gc_grid"
                    and x["model"] == model
                    and int(x["length"]) == L
                    and abs(float(x["m_ms"]) - 1000) < 1e-9
                    and abs(float(x["p_prob"]) - 1e-1) < 1e-12
                ),
                None,
            )
            gp = fnum(r_strong.get("goodput_warm_pct")) if r_strong else None
            if gp is not None and gp < 99.5:
                ax.annotate(
                    f"goodput {gp:.0f}%",
                    (3 + offset, exp[3]),
                    textcoords="offset points",
                    xytext=(0, 4),
                    ha="center",
                    fontsize=8,
                    color="#C44E52",
                )
        ax.set_xticks(range(len(COMBOS)))
        ax.set_xticklabels([COMBOLABEL[c] for c in COMBOS], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("暴露率")
        ax.set_title("DeepSeek-V4-Pro" if model == "v4" else "Kimi-K3")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    fig.suptitle("warm 暴露率（ΔTTFT ≥ max(10ms, 0.5M) 的占比）")
    fig.tight_layout()
    fig.savefig(PLOTS / "fig4_exposure.png", dpi=140)
    plt.close(fig)


def fig_calibration(manifest: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    entries = []
    for model in MODELS:
        for L in (32768, 131072):
            for target in (0.5, 0.75, 0.9):
                phases = (
                    ["v2_gc_grid_sens", "v2_u90_verify"]
                    if target in (0.5, 0.9)
                    else ["v2_gc_grid_sens"]
                )
                for ph in phases:
                    r = next(
                        (
                            x
                            for x in manifest
                            if x["phase"] == ph
                            and x["model"] == model
                            and int(x["length"]) == L
                            and x["arm"] == "rps_nogc"
                            and abs(float(x["util"]) - target) < 1e-9
                        ),
                        None,
                    )
                    if r is None:
                        continue
                    d = find_dir(r["run_id"])
                    u = util_of(d) if d else None
                    if u:
                        entries.append((f"{model.upper()} {L // 1024}K", target, u))
                        break
    labels = sorted({e[0] for e in entries})
    x = range(len(labels))
    width = 0.25
    for i, target in enumerate((0.5, 0.75, 0.9)):
        vals = [next((e[2] for e in entries if e[0] == lb and abs(e[1] - target) < 1e-9), None) for lb in labels]
        ax.bar([xi + (i - 1) * width for xi in x], [v * 100 if v else 0 for v in vals], width, label=f"目标 u{int(target * 100)}%")
        ax.axhline(target * 100, color=f"C{i}", ls=":", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("实测利用率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("QPS 二阶标定验证：目标 vs 实测利用率")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "fig5_calibration.png", dpi=140)
    plt.close(fig)


def fig_h85_h95(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = range(6)
    labels = []
    d85, d95 = [], []
    for model in MODELS:
        for L in (32768, 131072, 262144):
            r85 = next(
                (
                    x
                    for x in rows
                    if x["phase"] == "v2_gc_grid_sens"
                    and x["model"] == model
                    and int(x["length"]) == L
                    and abs(float(x["hit_ratio"]) - 0.85) < 1e-9
                    and x["arm"] == "rps_gc"
                ),
                None,
            )
            r95 = next(
                (
                    x
                    for x in rows
                    if x["phase"] == "v2_gc_grid"
                    and x["model"] == model
                    and int(x["length"]) == L
                    and abs(float(x["hit_ratio"]) - 0.95) < 1e-9
                    and x["arm"] == "rps_gc"
                    and abs(float(x["m_ms"]) - 1000) < 1e-9
                    and abs(float(x["p_prob"]) - 1e-2) < 1e-12
                ),
                None,
            )
            labels.append(f"{model.upper()} {L // 1024}K")
            d85.append(fnum(r85.get("delta_ttft_warm_p50_ms")) if r85 else 0)
            d95.append(fnum(r95.get("delta_ttft_warm_p50_ms")) if r95 else 0)
    ax.bar([i - 0.2 for i in x], [v / 1000 for v in d85], 0.4, label="h85")
    ax.bar([i + 0.2 for i in x], [v / 1000 for v in d95], 0.4, label="h95")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("warm ΔTTFT p50 (s)")
    ax.set_title("命中率敏感性：(1e-2, 1000ms) 下 h85 vs h95")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "fig6_h85_h95.png", dpi=140)
    plt.close(fig)


def fig_optimization_benefit(rows: list[dict]) -> None:
    """Q2: optimization path on the (p,M) parameter plane.

    Measured points are bubble-colored by warm ΔTTFT p50; arrows show the
    decomposition 整体优化 = 概率优化 + 幅度优化 along the path
    (1e-1,1000) -> (1e-2,1000) -> (1e-2,100).
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    combos = [(1e-2, 100), (1e-2, 500), (1e-2, 1000), (1e-1, 1000)]
    all_vals = []
    panels = [(m, L) for m in MODELS for L in (32768, 131072)]
    data = {}
    for model, L in panels:
        vals = {}
        for p, M in combos:
            r = next(
                (
                    x
                    for x in rows
                    if x["phase"] == "v2_gc_grid"
                    and x["model"] == model
                    and int(x["length"]) == L
                    and abs(float(x["p_prob"]) - p) < 1e-12
                    and abs(float(x["m_ms"]) - M) < 1e-9
                ),
                None,
            )
            v = fnum(r.get("delta_ttft_warm_p50_ms")) if r else 0
            vals[(p, M)] = (v or 0) / 1000.0
        data[(model, L)] = vals
        all_vals.extend(vals.values())

    vmin, vmax = 0.0, max(all_vals) * 1.05
    cmap = plt.cm.YlOrRd
    for ax, (model, L) in zip(axes.flat, panels):
        vals = data[(model, L)]
        xs = [M for _, M in combos]
        ys = [p for p, _ in combos]
        ss = [vals[c] for c in combos]
        ax.scatter(
            xs,
            ys,
            s=[60 + 260 * v / vmax for v in ss],
            c=ss,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            edgecolors="black",
            linewidths=0.8,
            zorder=3,
        )
        for (p, M), v in vals.items():
            ax.annotate(f"{v:.1f}s", (M, p), textcoords="offset points",
                        xytext=(6, 6), fontsize=9)
        # Optimization path: probability step then amplitude step.
        ax.annotate(
            "",
            xy=(1000, 1e-2),
            xytext=(1000, 1e-1),
            arrowprops=dict(arrowstyle="->", color="#C44E52", lw=2),
        )
        ax.annotate(
            f"概率优化\n省 {vals[(1e-1,1000)] - vals[(1e-2,1000)]:.1f}s",
            (1030, 0.045),
            fontsize=8,
            color="#C44E52",
        )
        ax.annotate(
            "",
            xy=(100, 1e-2),
            xytext=(1000, 1e-2),
            arrowprops=dict(arrowstyle="->", color="#DD8452", lw=2),
        )
        ax.annotate(
            f"幅度优化\n省 {vals[(1e-2,1000)] - vals[(1e-2,100)]:.1f}s",
            (300, 0.013),
            fontsize=8,
            color="#DD8452",
        )
        ax.annotate(
            "",
            xy=(100, 1e-2),
            xytext=(1000, 1e-1),
            arrowprops=dict(arrowstyle="-", linestyle="--", color="#888888", lw=1.2),
        )
        ax.annotate(
            f"整体 省 {vals[(1e-1,1000)] - vals[(1e-2,100)]:.1f}s",
            (330, 0.06),
            fontsize=9,
            color="#333333",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([100, 500, 1000])
        ax.set_xticklabels(["100ms", "500ms", "1000ms"])
        ax.set_yticks([1e-2, 1e-1])
        ax.set_yticklabels(["1e-2", "1e-1"])
        ax.set_xlabel("极端幅度 M")
        ax.set_ylabel("极端概率 p")
        ax.set_title(
            ("DeepSeek-V4-Pro" if model == "v4" else "Kimi-K3") + f" · {L // 1024}K"
        )
        ax.grid(alpha=0.25, which="both")
    fig.suptitle(
        "Q2：GC 优化路径（气泡 = warm ΔTTFT p50；实线箭头为概率→幅度分解）"
    )
    fig.tight_layout()
    fig.savefig(PLOTS / "fig7_optimization_path.png", dpi=140)
    plt.close(fig)


def fig_optimization_dumbbell(rows: list[dict]) -> None:
    """Q2 dumbbell chart with a unified y-scale (0-35s)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    combos = [(1e-2, 100), (1e-2, 500), (1e-2, 1000), (1e-1, 1000)]
    combo_colors = ["#4C72B0", "#6BAED6", "#DD8452", "#C44E52"]
    combo_labels = [
        "弱 (p=1e-2, M=100ms)",
        "(p=1e-2, M=500ms)",
        "(p=1e-2, M=1000ms)",
        "强 (p=1e-1, M=1000ms)",
    ]
    for ax, model in zip(axes, MODELS):
        for xi, L in enumerate(LENGTHS):
            vals = []
            for p, M in combos:
                r = next(
                    (
                        x
                        for x in rows
                        if x["phase"] == "v2_gc_grid"
                        and x["model"] == model
                        and int(x["length"]) == L
                        and abs(float(x["p_prob"]) - p) < 1e-12
                        and abs(float(x["m_ms"]) - M) < 1e-9
                    ),
                    None,
                )
                v = fnum(r.get("delta_ttft_warm_p50_ms")) if r else 0
                vals.append((v or 0) / 1000.0)
            weak, strong = vals[0], vals[3]
            ax.plot([xi, xi], [weak, strong], color="#BBBBBB", lw=1.6, zorder=1)
            for v, c in zip(vals, combo_colors):
                ax.scatter(xi, v, s=66, color=c, zorder=3,
                           edgecolors="black", linewidths=0.5)
            opt_row = next(
                (
                    x
                    for x in rows
                    if x["phase"] == "v2_opt_pairs"
                    and x["model"] == model
                    and int(x["length"]) == L
                ),
                None,
            )
            ov = fnum(opt_row.get("delta_ttft_warm_p50_ms")) if opt_row else 0
            ax.scatter(xi, (ov or 0) / 1000.0, marker="D", s=42,
                       color="#2CA02C", zorder=4,
                       edgecolors="black", linewidths=0.5)
            ax.annotate(
                f"{strong:.1f}s", (xi, strong), textcoords="offset points",
                xytext=(4, 4), fontsize=8.5, color="#C44E52",
            )
            if weak >= 0.5:
                ax.annotate(
                    f"{weak:.1f}s", (xi, weak), textcoords="offset points",
                    xytext=(4, -12), fontsize=8.5, color="#4C72B0",
                )
            ax.annotate(
                f"省 {strong - weak:.0f}s",
                (xi, (weak + strong) / 2),
                textcoords="offset points",
                xytext=(-8, 0),
                fontsize=8,
                color="#2C5F8A",
                ha="right",
            )
        ax.set_xticks(range(len(LENGTHS)))
        ax.set_xticklabels(["32K", "64K", "128K", "256K", "512K", "1M"])
        ax.set_xlabel("输入长度")
        ax.set_ylim(0, 35)
        ax.set_title("DeepSeek-V4-Pro" if model == "v4" else "Kimi-K3")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("warm ΔTTFT p50 (s，统一尺度)")
    proxy = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                   markersize=8, label=lab)
        for c, lab in zip(combo_colors, combo_labels)
    ]
    proxy.append(
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#2CA02C",
                   markersize=8, label="极限优化 (1e-4,10ms) ≈ 0")
    )
    axes[1].legend(handles=proxy, fontsize=8, loc="upper left",
                   bbox_to_anchor=(1.01, 1.0))
    fig.suptitle(
        "Q2：GC 优化效果（统一尺度）——竖线跨度 = 每 warm 请求可节省的 TTFT，"
        "优化 = 从红点降到蓝点"
    )
    fig.tight_layout()
    fig.savefig(PLOTS / "fig7_optimization_dumbbell.png", dpi=140)
    plt.close(fig)


def fig_system_perf() -> None:
    """System-level performance: duration inflation, effective utilization,
    relative TTFT inflation (weak vs strong GC)."""
    with open(ROOT / "system_perf_v2.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def pick(model, L, arm, p=None, M=None, phase="v2_gc_grid"):
        for r in rows:
            if (
                r.get("model") == model
                and int(r.get("length")) == L
                and r.get("arm") == arm
                and r.get("phase") == phase
            ):
                if p is None or (
                    abs(float(r.get("p_prob")) - p) < 1e-12
                    and abs(float(r.get("m_ms")) - M) < 1e-9
                ):
                    return r
        return None

    lengths = LENGTHS
    metrics = [
        ("duration_inflation_pct", "时长膨胀 (%)"),
        ("eff_util_pct", "等效 NPU 利用率 (%)"),
        ("relative_ttft_inflation_pct", "相对 TTFT 膨胀 (%)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for mi, (model, row_axes) in enumerate(zip(("v4", "k3"), axes)):
        for ci, (field, ylabel) in enumerate(metrics):
            ax = row_axes[ci]
            for arm, p, M, label in (
                ("rps_gc", 1e-2, 100, "弱 (p=1e-2, M=100ms)"),
                ("rps_gc", 1e-1, 1000, "强 (p=1e-1, M=1000ms)"),
            ):
                vals = []
                for L in lengths:
                    r = pick(model, L, arm, p, M)
                    vals.append(fnum(r.get(field)) if r else 0)
                color = "#C44E52" if label.startswith("强") else "#4C72B0"
                ax.plot(
                    range(len(lengths)),
                    vals,
                    marker="o",
                    label=label,
                    color=color,
                    lw=1.6,
                )
            ax.set_xticks(range(len(lengths)))
            ax.set_xticklabels(["32K", "64K", "128K", "256K", "512K", "1M"])
            ax.set_ylabel(ylabel)
            opt_vals = []
            for L in lengths:
                r = pick(model, L, "rps_gc", 1e-4, 10, "v2_opt_pairs")
                opt_vals.append(fnum(r.get(field)) if r else 0)
            ax.plot(
                range(len(lengths)),
                opt_vals,
                marker="s",
                ls="--",
                color="#2CA02C",
                label="极限优化 (1e-4,10ms)",
                lw=1.4,
            )
            ax.set_title(
                ("DeepSeek-V4-Pro" if model == "v4" else "Kimi-K3") + " · " + ylabel
            )
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle("系统性能：GC 对时长/等效利用率/TTFT 的影响（h95 × u90）")
    fig.tight_layout()
    fig.savefig(PLOTS / "fig8_system_perf.png", dpi=140)
    plt.close(fig)


def fig_relative_reduction() -> None:
    """Q2 relative reduction: relative TTFT inflation before/after optimization."""
    with open(ROOT / "system_perf_v2.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def pick(model, L, p, M, phase="v2_gc_grid"):
        return next(
            (
                r
                for r in rows
                if r.get("phase") == phase
                and r.get("model") == model
                and int(r.get("length")) == L
                and abs(float(r.get("p_prob")) - p) < 1e-12
                and abs(float(r.get("m_ms")) - M) < 1e-9
            ),
            None,
        )

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    lengths = (32768, 65536, 131072, 262144, 524288, 1048576)
    for ax, model in zip(axes, ("v4", "k3")):
        strong, weak, opt = [], [], []
        for L in lengths:
            strong.append(fnum(pick(model, L, 1e-1, 1000).get("relative_ttft_inflation_pct")) or 0)
            weak.append(fnum(pick(model, L, 1e-2, 100).get("relative_ttft_inflation_pct")) or 0)
            opt.append(fnum(pick(model, L, 1e-4, 10, "v2_opt_pairs").get("relative_ttft_inflation_pct")) or 0)
        x = range(len(lengths))
        ax.bar([i - 0.2 for i in x], strong, 0.4, label="优化前（强 GC）", color="#C44E52")
        ax.bar([i + 0.2 for i in x], weak, 0.4, label="部分优化（弱 GC）", color="#DD8452")
        ax.bar([i + 0.6 for i in x], opt, 0.4, label="极限优化 (1e-4,10ms)", color="#4C72B0")
        for i in x:
            if strong[i] > 1:
                ax.annotate(
                    f"↓{strong[i] - weak[i]:.0f}pp",
                    (i, max(strong[i], weak[i], opt[i])),
                    textcoords="offset points",
                    xytext=(0, 4),
                    fontsize=8,
                    ha="center",
                    color="#2C5F8A",
                )
        ax.set_xticks(list(x))
        ax.set_xticklabels(["32K", "64K", "128K", "256K", "512K", "1M"])
        ax.set_xlabel("输入长度")
        ax.set_ylabel("相对 TTFT 膨胀 (%，vs 同负载 no-GC warm p50)")
        ax.set_title("DeepSeek-V4-Pro" if model == "v4" else "Kimi-K3")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    fig.suptitle("Q2 相对降幅：TTFT 膨胀从强档 → 部分优化 → 极限优化（≈0）")
    fig.tight_layout()
    fig.savefig(PLOTS / "fig9_relative_reduction.png", dpi=140)
    plt.close(fig)


def fig_opt_benefit_pct() -> None:
    """Q2 optimization benefit comparison heatmaps.

    Rows are the four measured GC states, columns are input lengths; value =
    (Delta-TTFT(state) - Delta-TTFT(optimized tier)) / baseline warm TTFT p50
    in percent, i.e. the optimization benefit as a percentage of the no-GC
    baseline. The optimized tier itself is a zero baseline row.
    """
    with open(ROOT / "summary_metrics_v2.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    def get(model, L, arm=None, p=None, M=None, phase="v2_gc_grid"):
        for r in rows:
            if (
                r.get("phase") == phase
                and r.get("model") == model
                and int(r.get("length")) == L
                and (arm is None or r.get("arm") == arm)
                and (
                    p is None
                    or (
                        abs(float(r.get("p_prob")) - p) < 1e-12
                        and abs(float(r.get("m_ms")) - M) < 1e-9
                    )
                )
            ):
                return r
        return None

    states = [
        ("强 (1e-1,1000ms)", (1e-1, 1000)),
        ("(1e-2,1000ms)", (1e-2, 1000)),
        ("(1e-2,500ms)", (1e-2, 500)),
        ("弱 (1e-2,100ms)", (1e-2, 100)),
    ]

    def deltas(model, L):
        out = {}
        for p, M in ((1e-2, 100), (1e-2, 500), (1e-2, 1000), (1e-1, 1000)):
            r = get(model, L, p=p, M=M)
            out[(p, M)] = fnum(r.get("delta_ttft_warm_p50_ms")) or 0
        opt = get(model, L, phase="v2_opt_pairs")
        out["opt"] = fnum(opt.get("delta_ttft_warm_p50_ms")) or 0
        base = get(model, L, arm="rps_nogc")
        out["base"] = fnum(base.get("ttft_warm_p50_ms")) or 1
        return out

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True,
                             constrained_layout=True)
    for model, ax in zip(MODELS, axes):
        mat = []
        for _, (p, M) in states:
            row = []
            for L in LENGTHS:
                D = deltas(model, L)
                v = max((D[(p, M)] - D["opt"]) / D["base"] * 100.0, 0.0)
                row.append(v)
            mat.append(row)
        mat.append([0.0] * len(LENGTHS))  # optimized tier baseline row
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=160)
        ax.set_xticks(range(len(LENGTHS)))
        ax.set_xticklabels(["32K", "64K", "128K", "256K", "512K", "1M"])
        ax.set_yticks(range(len(states) + 1))
        ax.set_yticklabels([s[0] for s in states] + ["极限优化 (1e-4,10ms)"],
                           fontsize=8)
        ax.set_xlabel("输入长度")
        ax.set_title("DeepSeek-V4-Pro" if model == "v4" else "Kimi-K3")
        for i in range(len(states) + 1):
            for j in range(len(LENGTHS)):
                ax.text(j, i, f"{mat[i][j]:.1f}", ha="center", va="center",
                        fontsize=8)
    fig.colorbar(im, ax=axes,
                 label="优化收益（占基线 warm TTFT p50 的 %）")
    fig.suptitle(
        "Q2：各 GC 状态优化到极限档 (1e-4,10ms) 的收益百分比（统一 0–160%）"
    )
    fig.savefig(PLOTS / "fig10_opt_benefit_pct.png", dpi=140)
    plt.close(fig)


def fig_mechanism() -> None:
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.axis("off")
    boxes = [
        (0.02, "SSD GC 触发\n(写放大/回收)",
         "NAND 擦写约束，前台/后台 GC 阻塞 I/O"),
        (0.22, "KV 读路径 tail\n(逐层 load I/O)",
         "warm 请求从 RPS 加载 KV，GC 停顿落在这里"),
        (0.42, "暴露判定\nexposed = max(0, M − C_i)",
         "每层计算 C_i 越小越容易暴露（短上下文/低命中计算）"),
        (0.62, "TTFT 劣化\n(直接 + 排队传播)",
         "ΔTTFT 随 (p,M) 单调放大，u90 基线排队稀释比率"),
        (0.82, "服务不可用\ngoodput 下降",
         "V4 32K (1e-1,1000)：Δp50≈31s，goodput 91.3%"),
    ]
    for x, title, sub in boxes:
        ax.add_patch(
            plt.Rectangle((x, 0.42), 0.15, 0.42, fc="#EAF2FB", ec="#2C5F8A", lw=1.2)
        )
        ax.text(x + 0.075, 0.78, title, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x + 0.075, 0.55, sub, ha="center", va="center", fontsize=7.5, color="#333333")
        if x < 0.82:
            ax.annotate("", xy=(x + 0.155, 0.63), xytext=(x + 0.145, 0.63),
                        arrowprops=dict(arrowstyle="->", color="#2C5F8A"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.35, 1.0)
    ax.set_title("机制链：GC 长尾 → KV 读路径停顿 → TTFT 劣化", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOTS / "fig0_mechanism.png", dpi=140)
    plt.close(fig)


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    rows = load_metrics_rows()
    manifest = load_manifest()
    fig_mechanism()
    fig_critical_curve()
    fig_ratio_heatmap()
    fig_ecdf(manifest)
    fig_exposure_goodput(rows)
    fig_calibration(manifest)
    fig_h85_h95(rows)
    fig_optimization_benefit(rows)
    fig_optimization_dumbbell(rows)
    fig_system_perf()
    fig_relative_reduction()
    fig_opt_benefit_pct()
    print(f"plots written to {PLOTS}")
    for p in sorted(PLOTS.glob("*.png")):
        print(" ", p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
