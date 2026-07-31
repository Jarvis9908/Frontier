"""Focused summary plots for Frontier simulation runs.

The full plot surface emits one PNG per metric, which is exhaustive but hard
to scan. This module generates a small "table of contents" set that answers
the three questions most users ask first:

1. What is the latency distribution? (combined TTFT/TPOT/E2E CDF)
2. Does latency degrade over arrival order? (TTFT/E2E by request id)
3. Where does the GPU time go? (op-family share for prefill vs decode)

Plus a bonus chart showing decode per-token efficiency vs batch size.
"""

import json
import os
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from frontier.logger import init_logger
from frontier.metrics.data_series import DataSeries

logger = init_logger(__name__)

SUMMARY_DIR = "summary"

# Matplotlib-style palette so the summary charts match the classic look.
PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c")
PREFILL_COLOR = "#4C72B0"
DECODE_COLOR = "#DD8452"

# Canonical order used by the op-family share chart.
FAMILY_ORDER = ["attention", "moe", "norm/add", "dense_mlp", "comm", "overhead"]

OP_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "attention": (
        "attention_prefill_execution_time",
        "attention_decode_execution_time",
        "attention_kv_cache_save_execution_time",
        "attention_pre_proj_time",
        "attention_post_proj_time",
        "attention_rope_time",
        "attn_mla_decode_q_latent_proj_time",
        "attn_mla_decode_time",
        "attn_mla_kv_cache_save_time",
        "attn_mla_prefill_kv_up_proj_time",
        "attn_mla_prefill_time",
        "attn_mla_v_up_proj_time",
    ),
    "moe": (
        "moe_gating_linear_time",
        "moe_gating_routing_topk_time",
        "moe_grouped_gemm_time",
        "moe_shuffling_time",
        "expert_parallel_communication_time",
        "moe_tensor_parallel_allgather_time",
        "share_expert_act_time",
        "share_expert_down_proj_time",
        "share_expert_tensor_parallel_allreduce_time",
        "share_expert_up_proj_time",
    ),
    "norm/add": (
        "attn_norm_time",
        "mlp_norm_time",
        "add_attn_residual_time",
        "add_ffn_residual_time",
    ),
    "dense_mlp": (
        "mlp_layer_up_proj_execution_time",
        "mlp_layer_act_execution_time",
        "mlp_layer_down_proj_execution_time",
    ),
    "comm": (
        "attention_all_reduce_time",
        "mlp_all_reduce_time",
        "dp_input_allreduce_time",
        "dp_output_allreduce_time",
        "pipeline_parallel_communication_time",
        "ray_comm_time",
    ),
    "overhead": (
        "schedule_time",
        "prepare_inputs_e2e_time",
        "process_model_outputs_time",
        "sampler_e2e_time",
        "decode_draft_proposer_time",
        "mtp_terminal_overshoot_time",
        "pp_prefill_consumer_active_runtime_time",
        "pp_producer_send_path_runtime_time",
        "pp_receiver_head_runtime_time",
        "pp_stage_boundary_residual_runtime_time",
    ),
}

_PREFILL_MARKER_COMPONENTS = (
    "attention_prefill_execution_time",
    "attn_mla_prefill_time",
)

_IMAGE_EXPORT_WARNING_LOGGED = False


def _series_to_points(dataseries: DataSeries) -> List[Tuple[float, float]]:
    """Return [(x, y), ...] for a DataSeries, preserving insertion order."""
    df = dataseries._to_df()
    if df.empty:
        return []
    x = pd.to_numeric(df[dataseries._x_name], errors="coerce")
    y = pd.to_numeric(df[dataseries._y_name], errors="coerce")
    mask = x.notna() & y.notna()
    return list(zip(x[mask].tolist(), y[mask].tolist()))


def _cdf_points(dataseries: DataSeries) -> List[Tuple[float, float]]:
    """Return sorted (value, cdf_fraction) points, mirroring DataSeries.plot_cdf."""
    points = _series_to_points(dataseries)
    if not points:
        return []
    values = sorted(v for _, v in points)
    n = len(values)
    return [(v, (i + 1) / n) for i, v in enumerate(values)]


def _write_figure(fig: go.Figure, output_path: str) -> None:
    global _IMAGE_EXPORT_WARNING_LOGGED
    try:
        fig.write_image(output_path)
    except Exception as exc:  # pragma: no cover - exercised via monkeypatch
        if not _IMAGE_EXPORT_WARNING_LOGGED:
            logger.warning(
                "Summary plot image export is unavailable; continuing without PNG. "
                "path=%s error=%s",
                output_path,
                exc,
            )
            _IMAGE_EXPORT_WARNING_LOGGED = True


def build_latency_cdf_figure(
    series_map: Mapping[str, DataSeries],
) -> Optional[go.Figure]:
    """Combined CDF of TTFT, TPOT and request E2E on one figure."""
    labels = ("TTFT", "TPOT", "E2E")
    keys = ("ttft", "tpot", "request_e2e_time")
    traces = []
    stats = []
    for label, key in zip(labels, keys):
        dataseries = series_map.get(key)
        if dataseries is None:
            return None
        points = _cdf_points(dataseries)
        if not points:
            return None
        values = [p[0] for p in points]
        traces.append(
            go.Scatter(
                x=values,
                y=[p[1] for p in points],
                mode="lines",
                name=label,
                line=dict(width=2, color=PALETTE[len(traces)]),
            )
        )
        p50 = float(np.percentile(values, 50))
        p99 = float(np.percentile(values, 99))
        stats.append(f"{label} {p50:.2f}/{p99:.2f}")
    fig = go.Figure(traces)
    fig.update_layout(
        title=(
            "Latency distribution (TTFT / TPOT / E2E)"
            f"<br><sup>p50/p99 (ms): {stats[0]} &middot; {stats[1]} &middot; {stats[2]}</sup>"
        ),
        xaxis_title="ms",
        yaxis_title="CDF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        xaxis=dict(gridcolor="lightgray"),
        yaxis=dict(gridcolor="lightgray"),
        margin=dict(t=80),
    )
    return fig


def build_latency_by_arrival_figure(
    series_map: Mapping[str, DataSeries],
) -> Optional[go.Figure]:
    """TTFT and E2E per request, in arrival (request id) order."""
    traces = []
    for label, key in (("TTFT", "ttft"), ("E2E", "request_e2e_time")):
        dataseries = series_map.get(key)
        if dataseries is None:
            return None
        points = _series_to_points(dataseries)
        if not points:
            return None
        traces.append(
            go.Scatter(
                x=[p[0] for p in points],
                y=[p[1] for p in points],
                mode="markers",
                name=label,
                marker=dict(size=5, opacity=0.8, color=PALETTE[len(traces)]),
            )
        )
    fig = go.Figure(traces)
    fig.update_layout(
        title="Per-request latency by arrival order",
        xaxis_title="Request Id (arrival order)",
        yaxis_title="ms",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        xaxis=dict(gridcolor="lightgray"),
        yaxis=dict(gridcolor="lightgray"),
    )
    for i, label in enumerate(("TTFT", "E2E")):
        values = [p[1] for p in _series_to_points(series_map["ttft" if i == 0 else "request_e2e_time"])]
        median = float(np.median(values))
        fig.add_hline(
            y=median,
            line_dash="dash",
            line_color=PALETTE[i],
            line_width=1,
            annotation_text=f"{label} median {median:.1f} ms",
            annotation_position="top right",
        )
    return fig


def aggregate_op_families(
    ledger_path: Optional[str],
) -> Dict[Tuple[str, str], float]:
    """Aggregate stage-batch ledger component times by op family and phase."""
    totals: Dict[Tuple[str, str], float] = {}
    if not ledger_path or not os.path.exists(ledger_path):
        return totals
    with open(ledger_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            component_ms = row["execution_time"]["component_ledger_ms"]
            is_prefill = any(
                (component_ms.get(marker, 0.0) or 0.0) > 0.0
                for marker in _PREFILL_MARKER_COMPONENTS
            )
            phase = "prefill" if is_prefill else "decode"
            for family in FAMILY_ORDER:
                ms = sum(
                    (component_ms.get(key, 0.0) or 0.0)
                    for key in OP_FAMILIES[family]
                )
                if ms > 0.0:
                    key = (family, phase)
                    totals[key] = totals.get(key, 0.0) + ms
    return totals


def build_op_family_share_figure(
    aggregated: Mapping[Tuple[str, str], float],
) -> go.Figure:
    """Grouped horizontal bars: op-family GPU time for prefill vs decode."""
    prefill = [aggregated.get((family, "prefill"), 0.0) for family in FAMILY_ORDER]
    decode = [aggregated.get((family, "decode"), 0.0) for family in FAMILY_ORDER]
    fig = go.Figure(
        data=[
            go.Bar(
                y=FAMILY_ORDER,
                x=prefill,
                name="prefill",
                orientation="h",
                marker_color=PREFILL_COLOR,
                opacity=0.9,
                text=[f"{v:.1f}" if v else "" for v in prefill],
                textposition="outside",
            ),
            go.Bar(
                y=FAMILY_ORDER,
                x=decode,
                name="decode",
                orientation="h",
                marker_color=DECODE_COLOR,
                opacity=0.9,
                text=[f"{v:.1f}" if v else "" for v in decode],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        title="GPU time by op family (prefill vs decode)",
        xaxis_title="total ms",
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        xaxis=dict(gridcolor="lightgray"),
        margin=dict(l=10, r=70),
    )
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=FAMILY_ORDER,
        autorange="reversed",
    )
    return fig


def aggregate_decode_batch_scaling(
    ledger_path: Optional[str],
) -> List[Dict[str, float]]:
    """Per-token decode stage time grouped by concurrent batch size."""
    groups: Dict[int, List[Tuple[float, float]]] = {}
    if not ledger_path or not os.path.exists(ledger_path):
        return []
    with open(ledger_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            component_ms = row["execution_time"]["component_ledger_ms"]
            if any(
                (component_ms.get(marker, 0.0) or 0.0) > 0.0
                for marker in _PREFILL_MARKER_COMPONENTS
            ):
                continue
            batch_size = len(row.get("request_ids", []))
            tokens = sum(row.get("request_num_tokens", []) or [])
            duration_ms = row["execution_time"]["total_time_ms"]
            per_token_ms = duration_ms / tokens if tokens > 0 else 0.0
            groups.setdefault(batch_size, []).append((duration_ms, per_token_ms))
    rows = []
    for batch_size in sorted(groups):
        durations = [d for d, _ in groups[batch_size]]
        per_token = [p for _, p in groups[batch_size]]
        rows.append(
            {
                "batch_size": float(batch_size),
                "stage_count": float(len(durations)),
                "mean_duration_ms": sum(durations) / len(durations),
                "mean_per_token_ms": sum(per_token) / len(per_token),
            }
        )
    return rows


def build_decode_batch_scaling_figure(rows: Sequence[Mapping[str, float]]) -> go.Figure:
    """Decode mean per-token time vs batch size."""
    fig = go.Figure(
        go.Scatter(
            x=[row["batch_size"] for row in rows],
            y=[row["mean_per_token_ms"] for row in rows],
            mode="lines+markers",
            name="mean per-token ms",
            line=dict(width=2, color=PALETTE[0]),
            marker=dict(size=7, color=PALETTE[0]),
        )
    )
    fig.update_layout(
        title="Decode per-token time by batch size",
        xaxis_title="concurrent requests in decode stage",
        yaxis_title="ms / token",
        template="plotly_white",
        xaxis=dict(gridcolor="lightgray", dtick=1),
        yaxis=dict(gridcolor="lightgray"),
    )
    return fig


def write_summary_plots(
    series_map: Mapping[str, DataSeries],
    ledger_path: Optional[str],
    output_dir: str,
) -> List[str]:
    """Write the focused summary PNGs; returns the list of written paths."""
    os.makedirs(output_dir, exist_ok=True)
    written: List[str] = []

    cdf_fig = build_latency_cdf_figure(series_map)
    if cdf_fig is not None:
        path = os.path.join(output_dir, "summary_latency_cdf.png")
        _write_figure(cdf_fig, path)
        written.append(path)

    arrival_fig = build_latency_by_arrival_figure(series_map)
    if arrival_fig is not None:
        path = os.path.join(output_dir, "summary_latency_by_arrival.png")
        _write_figure(arrival_fig, path)
        written.append(path)

    if ledger_path and os.path.exists(ledger_path):
        aggregated = aggregate_op_families(ledger_path)
        if aggregated:
            path = os.path.join(output_dir, "summary_op_family_share.png")
            _write_figure(build_op_family_share_figure(aggregated), path)
            written.append(path)

        batch_rows = aggregate_decode_batch_scaling(ledger_path)
        if batch_rows:
            path = os.path.join(output_dir, "summary_decode_batch_scaling.png")
            _write_figure(build_decode_batch_scaling_figure(batch_rows), path)
            written.append(path)

    logger.info("Wrote %d summary plot(s) to %s", len(written), output_dir)
    return written
