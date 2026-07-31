#!/usr/bin/env python3
"""Emit an auditable latency table for the DeepSeek-V3 analytical NPU model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontier.cc_backend.backends.analytical_cc_backend import (
    AnalyticalCCBackend,
)
from frontier.cc_backend.cc_backend_config import AnalyticalCCBackendConfig
from frontier.execution_time_predictor.analytical_npu_model import (
    AnalyticalNPUParameters,
    DeepSeekV3AnalyticalNPUModel,
)
from frontier.types import ClusterType


LENGTHS = (1024, 4096, 16384, 65536, 262144, 524288, 1048576)


def _phase_ops(
    model: DeepSeekV3AnalyticalNPUModel, *, phase: str, context: int
) -> dict[str, float]:
    if phase == "prefill":
        result = model.attention_operator_times_ms(
            token_counts=[context], processed_tokens=[0]
        )
        for name in (
            "attn_mla_decode_q_latent_proj",
            "attn_mla_decode",
            "attn_mla_v_up_proj",
        ):
            result.pop(name)
        tokens = context
    else:
        result = model.attention_operator_times_ms(
            token_counts=[1], processed_tokens=[context]
        )
        for name in ("attn_mla_prefill_kv_up_proj", "attn_mla_prefill"):
            result.pop(name)
        tokens = 1
    result.update(model.moe_operator_times_ms(tokens=tokens, is_moe_layer=True))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/deepseek_v3_analytical_sensitivity_v2/model_audit"
        ),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parameters = AnalyticalNPUParameters()
    model = DeepSeekV3AnalyticalNPUModel(parameters)
    cc = AnalyticalCCBackend(
        AnalyticalCCBackendConfig(
            network_bandwidth_gbps=313.6,
            intra_node_bandwidth_gbps=313.6,
            network_latency_us=5.0,
        ),
        ClusterType.MONOLITHIC,
        "theoretical_288g",
        "theoretical_8gpu",
        64,
    )
    rows = []
    for context in LENGTHS:
        for phase in ("prefill", "decode"):
            tokens = context if phase == "prefill" else 1
            ops = _phase_ops(model, phase=phase, context=context)
            hidden_bytes = tokens * 7168 * 2
            tp_ms = cc.predict_allreduce(
                hidden_bytes,
                8,
                comm_domain="ATTN_TP",
            )
            routed_bytes = hidden_bytes * 8
            ep_dispatch_ms = cc.predict_all_to_all(
                routed_bytes,
                64,
                comm_domain="EP",
            )
            rows.append(
                {
                    "phase": phase,
                    "context_tokens": context,
                    "active_tokens": tokens,
                    "attention_compute_ms_per_layer": sum(
                        value
                        for name, value in ops.items()
                        if name.startswith("attn_")
                        or name in {"input_layernorm", "add_attn_residual"}
                    ),
                    "moe_compute_ms_per_layer": sum(
                        value
                        for name, value in ops.items()
                        if name.startswith("moe_")
                        or name.startswith("share_expert_")
                        or name
                        in {"post_attention_layernorm", "add_ffn_residual"}
                    ),
                    "attn_tp_allreduce_ms_per_layer": tp_ms,
                    "ep_dispatch_ms_per_layer": ep_dispatch_ms,
                    "ep_combine_ms_per_layer": ep_dispatch_ms,
                    "total_moe_layer_ms": (
                        sum(ops.values()) + tp_ms + 2 * ep_dispatch_ms
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "analytical_latency_table.csv", index=False)
    report = {
        "status": "uncalibrated-analytical-sensitivity",
        "hardware": {
            "fp8_matmul_tflops": parameters.fp8_matmul_tflops,
            "fp16_vector_tflops": parameters.fp16_vector_tflops,
            "hbm_bandwidth_gbyte_s": parameters.hbm_bandwidth_gbyte_s,
            "raw_link_gbyte_s": 56.0,
            "effective_link_gbyte_s": 39.2,
            "network_latency_us_per_step": 5.0,
        },
        "efficiencies": {
            "matmul": parameters.matmul_efficiency,
            "vector": parameters.vector_efficiency,
            "hbm": parameters.hbm_efficiency,
        },
        "collectives": {
            "attention_tp": "8-device ring, intra-node, 2*(n-1) latency steps",
            "expert_parallel": (
                "64-device all-to-all, inter-node, (n-1) latency steps "
                "for dispatch and combine"
            ),
        },
        "formula": (
            "op_ms=max(FLOPs/(peak*efficiency), bytes/(HBM*efficiency))"
            "+kernel_launch; communication uses algorithmic volume plus "
            "per-step latency"
        ),
        "warning": (
            "Efficiency and latency values are hypotheses, not measurements. "
            "Use the table for sensitivity analysis only."
        ),
        "table": str(args.output_dir / "analytical_latency_table.csv"),
    }
    (args.output_dir / "analytical_model_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
