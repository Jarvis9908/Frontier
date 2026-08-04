from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from frontier.attention.families import get_attention_family


_DSA_MODEL_TYPE_MARKERS = (
    "deepseek_v32",
    "deepseek_v3_2",
    "deepseek_v3.2",
)
_DSA_FIELD_MARKERS = (
    "dsa_topk",
    "dsa_top_k",
    "dsa_index_topk",
    "dsa_indexer",
)
_UNKNOWN_EXOTIC_FIELD_MARKERS = (
    "sliding_window_pattern",
    "dual_chunk_attention",
    "attention_chunk_size",
)
_V4_MODEL_TYPE_MARKERS = (
    "deepseek_v4",
    "deepseek_v4_pro",
    "deepseek_v4_flash",
)
_V4_REQUIRED_FIELDS = (
    "compress_ratios",
    "head_dim",
    "index_topk",
    "o_groups",
    "o_lora_rank",
)
_KIMI_K3_MODEL_TYPE_MARKERS = ("kimi_k3",)
_KIMI_K3_REQUIRED_FIELDS = (
    "linear_attn_config",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "v_head_dim",
    "routed_expert_hidden_size",
)
_REQUIRED_MLA_FIELDS = (
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
)

@dataclass(frozen=True)
class AttentionFamilyBinding:
    """Concrete attention family selected for one model configuration."""

    family_id: str
    variant_id: str
    frozen: bool
    reason: str

    @property
    def family(self):
        return get_attention_family(self.family_id)

    def require_enabled_for_execution(self) -> None:
        self.family.require_enabled_for_execution()


def _get_attr(config: Any, name: str, default: Any = None) -> Any:
    return getattr(config, name, default)


def _has_truthy_attr(config: Any, name: str) -> bool:
    return bool(_get_attr(config, name, None))


def _model_type(config: Any) -> str:
    raw_model_type = _get_attr(config, "model_type", None)
    return str(raw_model_type or "").lower()


def _has_dsa_marker(config: Any) -> bool:
    model_type = _model_type(config)
    if any(marker in model_type for marker in _DSA_MODEL_TYPE_MARKERS):
        return True
    return any(_has_truthy_attr(config, marker) for marker in _DSA_FIELD_MARKERS)


def _has_v4_marker(config: Any) -> bool:
    model_type = _model_type(config)
    return any(marker in model_type for marker in _V4_MODEL_TYPE_MARKERS)


def _has_kimi_k3_marker(config: Any) -> bool:
    model_type = _model_type(config)
    return any(marker in model_type for marker in _KIMI_K3_MODEL_TYPE_MARKERS)


def _validate_kimi_k3_fields(config: Any) -> None:
    missing = [
        field_name
        for field_name in _KIMI_K3_REQUIRED_FIELDS
        if _get_attr(config, field_name, None) is None
    ]
    if missing:
        raise ValueError(
            "Kimi-K3 hybrid attention binding requires fields: "
            f"{missing}"
        )
    linear_attn_config = _get_attr(config, "linear_attn_config", {}) or {}
    if not linear_attn_config.get("kda_layers") or not linear_attn_config.get(
        "full_attn_layers"
    ):
        raise ValueError(
            "Kimi-K3 hybrid attention requires linear_attn_config with "
            "kda_layers and full_attn_layers"
        )


def _validate_v4_fields(config: Any) -> None:
    missing = [
        field_name
        for field_name in _V4_REQUIRED_FIELDS
        if _get_attr(config, field_name, None) is None
    ]
    if missing:
        raise ValueError(
            "DeepSeek-V4 sparse-MLA attention binding requires fields: "
            f"{missing}"
        )


def _unknown_exotic_fields(config: Any) -> list[str]:
    return [
        marker
        for marker in _UNKNOWN_EXOTIC_FIELD_MARKERS
        if _has_truthy_attr(config, marker)
    ]


def _validate_mla_fields(config: Any) -> None:
    missing = [
        field_name
        for field_name in _REQUIRED_MLA_FIELDS
        if _get_attr(config, field_name, None) is None
    ]
    if missing:
        raise ValueError(f"MLA attention binding requires fields: {missing}")


def _validate_mfa_fields(config: Any) -> None:
    missing = []
    if _get_attr(config, "share_q_dim", None) is None:
        missing.append("share_q_dim")
    if (
        _get_attr(config, "head_dim", None) is None
        and _get_attr(config, "_head_dim", None) is None
    ):
        missing.append("head_dim")
    if missing:
        raise ValueError(f"MFA attention binding requires fields: {missing}")


def _dense_variant_from_heads(num_q_heads: int, num_kv_heads: int) -> str:
    reason = f"num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
    if num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError(
            "Attention head counts must be positive: "
            f"{reason}"
        )
    if num_kv_heads == num_q_heads:
        return "mha"
    if num_kv_heads == 1:
        return "mqa"
    if 1 < num_kv_heads < num_q_heads:
        return "gqa"
    raise ValueError(
        "Unsupported attention head topology: "
        f"{reason}"
    )


def bind_attention_family(config: Any) -> AttentionFamilyBinding:
    """Bind a runtime or profiling model config to an attention family.

    Dense-FFN and MoE-FFN are intentionally ignored here. This rule engine only
    classifies the attention topology/cache family.
    """
    if _has_dsa_marker(config):
        return AttentionFamilyBinding(
            family_id="dsa_attention",
            variant_id="dsa",
            frozen=True,
            reason="DSA marker detected; truth backend remains frozen",
        )

    if _has_v4_marker(config):
        _validate_v4_fields(config)
        return AttentionFamilyBinding(
            family_id="sparse_mla_v4_attention",
            variant_id="sparse_mla_v4",
            frozen=False,
            reason="deepseek_v4 model_type with compress_ratios/head_dim",
        )

    if _has_kimi_k3_marker(config):
        _validate_kimi_k3_fields(config)
        return AttentionFamilyBinding(
            family_id="kimi_k3_hybrid_attention",
            variant_id="kda_mla",
            frozen=False,
            reason="kimi_k3 model_type with KDA/MLA layer table",
        )

    if bool(_get_attr(config, "use_mla", False)) and bool(
        _get_attr(config, "use_mfa", False)
    ):
        raise ValueError("use_mla and use_mfa are mutually exclusive")

    if bool(_get_attr(config, "use_mla", False)):
        _validate_mla_fields(config)
        return AttentionFamilyBinding(
            family_id="latent_mla_attention",
            variant_id="mla",
            frozen=False,
            reason="use_mla=True with required latent cache fields",
        )

    if bool(_get_attr(config, "use_mfa", False)):
        _validate_mfa_fields(config)
        num_q_heads = int(_get_attr(config, "num_q_heads"))
        num_kv_heads = int(_get_attr(config, "num_kv_heads"))
        if num_kv_heads != 1:
            raise ValueError(
                "use_mfa=True requires num_kv_heads=1 for Step3Text dense-KV "
                f"MFA topology, got num_kv_heads={num_kv_heads}"
            )
        variant_id = _dense_variant_from_heads(num_q_heads, num_kv_heads)
        return AttentionFamilyBinding(
            family_id="dense_attention",
            variant_id=variant_id,
            frozen=False,
            reason=(
                "use_mfa=True with Step3Text dense-KV attention topology; "
                f"num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"
            ),
        )

    exotic_fields = _unknown_exotic_fields(config)
    if exotic_fields:
        raise ValueError(
            "Unrecognized exotic attention fields require an explicit family "
            f"binding before execution: {exotic_fields}"
        )

    num_q_heads = int(_get_attr(config, "num_q_heads"))
    num_kv_heads = int(_get_attr(config, "num_kv_heads"))
    reason = f"num_q_heads={num_q_heads}, num_kv_heads={num_kv_heads}"

    variant_id = _dense_variant_from_heads(num_q_heads, num_kv_heads)

    return AttentionFamilyBinding(
        family_id="dense_attention",
        variant_id=variant_id,
        frozen=False,
        reason=reason,
    )
