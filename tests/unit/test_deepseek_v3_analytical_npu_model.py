import pytest

from frontier.cc_backend.backends.analytical_cc_backend import (
    AnalyticalCCBackend,
)
from frontier.cc_backend.cc_backend_config import AnalyticalCCBackendConfig
from frontier.execution_time_predictor.analytical_npu_model import (
    AnalyticalNPUParameters,
    DeepSeekV3AnalyticalNPUModel,
)
from frontier.types import ClusterType


def test_attention_grows_with_context_and_is_not_fixed_dummy_time() -> None:
    model = DeepSeekV3AnalyticalNPUModel(AnalyticalNPUParameters())
    short = model.attention_operator_times_ms(
        token_counts=[1], processed_tokens=[1024]
    )
    long = model.attention_operator_times_ms(
        token_counts=[1], processed_tokens=[131072]
    )
    assert long["attn_mla_decode"] > short["attn_mla_decode"]
    assert short["attn_mla_decode"] != pytest.approx(1.0)


def test_prefill_projection_grows_with_token_count() -> None:
    model = DeepSeekV3AnalyticalNPUModel(AnalyticalNPUParameters())
    small = model.attention_operator_times_ms(
        token_counts=[128], processed_tokens=[0]
    )
    large = model.attention_operator_times_ms(
        token_counts=[4096], processed_tokens=[0]
    )
    assert (
        large["attn_mla_prefill_kv_up_proj"]
        > small["attn_mla_prefill_kv_up_proj"]
    )
    assert large["attn_mla_prefill"] > small["attn_mla_prefill"]


def test_moe_uses_ep_sharding_and_dense_layer_is_distinct() -> None:
    model = DeepSeekV3AnalyticalNPUModel(AnalyticalNPUParameters())
    moe = model.moe_operator_times_ms(tokens=512, is_moe_layer=True)
    dense = model.moe_operator_times_ms(tokens=512, is_moe_layer=False)
    assert moe["moe_grouped_gemm"] > 0
    assert "mlp_up_proj" not in moe
    assert dense["mlp_up_proj"] > 0
    assert "moe_grouped_gemm" not in dense


def test_analytical_cc_uses_inter_node_bandwidth_for_ep() -> None:
    backend = AnalyticalCCBackend(
        AnalyticalCCBackendConfig(
            network_bandwidth_gbps=100.0,
            intra_node_bandwidth_gbps=400.0,
            network_latency_us=5.0,
        ),
        ClusterType.MONOLITHIC,
        "theoretical_288g",
        "theoretical_8gpu",
        64,
    )
    payload = 64 * 1024 * 1024
    tp = backend.predict_allreduce(
        payload, 8, comm_domain="ATTN_TP"
    )
    ep = backend.predict_allreduce(payload, 64, comm_domain="EP")
    assert ep > tp
