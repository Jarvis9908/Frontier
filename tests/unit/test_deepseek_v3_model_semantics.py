"""DeepSeek-V3 model semantics: HF parsing, MoE layers, MLA and EP profile."""

from __future__ import annotations

import pytest

from frontier.attention.model_binding import bind_attention_family
from frontier.config import ReplicaConfig
from frontier.config.model_config import BaseModelConfig
from frontier.model_architectures import (
    ExpertParallelCollective,
    get_model_architecture_profile,
)
from frontier.types import ClusterType


def _load_deepseek_v3() -> BaseModelConfig:
    return BaseModelConfig.create_from_name("deepseek-v3")


def test_deepseek_v3_parsed_as_moe() -> None:
    config = _load_deepseek_v3()

    assert config.is_moe is True
    assert config.num_experts == 256
    assert config.num_experts_per_tok == 8
    assert config.mlp_hidden_dim == 2048  # moe_intermediate_size
    assert config.share_expert_dim == 2048  # moe_intermediate_size x n_shared_experts


def test_deepseek_v3_first_k_dense_layers_are_dense_moe() -> None:
    config = _load_deepseek_v3()

    moe_layer_ids = config.get_moe_layer_ids()
    assert len(moe_layer_ids) == 58  # layers 3..60 (61 layers, first 3 dense)
    assert moe_layer_ids[0] == 3
    assert moe_layer_ids[-1] == 60
    assert config.is_moe_layer(0) is False
    assert config.is_moe_layer(2) is False
    assert config.is_moe_layer(3) is True
    assert config.get_num_moe_layers() == 58


def test_deepseek_v3_mla_attention_binding() -> None:
    config = _load_deepseek_v3()

    assert config.use_mla is True
    assert config.kv_lora_rank == 512
    binding = bind_attention_family(config)
    assert binding.family_id == "latent_mla_attention"
    assert binding.variant_id == "mla"
    assert config.get_runtime_num_kv_heads() == 1
    assert config.get_runtime_head_size() == 512 + 64


def test_deepseek_v3_architecture_profile() -> None:
    config = _load_deepseek_v3()
    profile = get_model_architecture_profile(config)

    assert profile.profile_id == "deepseek_v3"
    assert profile.attention_shape_log_kind == "mla"
    assert profile.supports_share_expert(config) is True
    assert profile.expert_parallel_collective is ExpertParallelCollective.ALLTOALL
    assert (
        profile.uses_expert_parallel_alltoall(ClusterType.MONOLITHIC, expected_ep_size=64)
        is True
    )
    # Structural requirements (is_moe + share_expert_dim + MLA family) hold.
    profile.validate_structural_requirements(config)


def test_deepseek_v3_single_engine_64_npu_parallel_config() -> None:
    replica_config = ReplicaConfig(
        model_name="deepseek-v3",
        num_pipeline_stages=1,
        attn_tensor_parallel_size=8,
        attn_data_parallel_size=8,
        moe_tensor_parallel_size=1,
        moe_expert_parallel_size=64,
        device="a100",
    )

    # vLLM EP semantics: EP = TP x DP; shared-domain MoE invariant holds.
    assert replica_config.world_size == 1 * 8 * 8
    assert (
        replica_config.attn_tensor_parallel_size * replica_config.attn_data_parallel_size
        == replica_config.moe_tensor_parallel_size * replica_config.moe_expert_parallel_size
    )
    assert replica_config.total_expert_num == 256  # auto-set from model config
    assert replica_config.router_topk == 8  # auto-set from model config
    assert replica_config.local_expert_num == 4  # 256 // 64


def test_existing_moe_and_dense_parsing_unchanged() -> None:
    mixtral = BaseModelConfig.create_from_name("mixtral_8x7b_moe")
    assert mixtral.is_moe is True
    assert mixtral.num_experts == 8
    assert mixtral.share_expert_dim is None or mixtral.share_expert_dim == 0

    dense = BaseModelConfig.create_from_name("meta-llama/Llama-2-tiny")
    assert dense.is_moe is False
    assert dense.num_experts == 0


def test_deepseek_v3_profiling_model_config_carries_moe_fields() -> None:
    from frontier.profiling.common.model_config import ModelConfig

    profiling_config = ModelConfig.from_model_name("deepseek-v3")
    assert profiling_config.is_moe is True
    assert profiling_config.num_experts == 256
    assert profiling_config.num_experts_per_tok == 8
    assert len(profiling_config.get_moe_layer_ids()) == 58


def test_moe_layer_enum_inference_validation() -> None:
    from frontier.config.model_config import _infer_moe_layers_enum_from_hf_config

    with pytest.raises(ValueError, match="leaves no MoE layers"):
        _infer_moe_layers_enum_from_hf_config(
            {"first_k_dense_replace": 8, "moe_layer_freq": 1}, num_layers=8
        )
    with pytest.raises(ValueError, match="moe_layer_freq must be positive"):
        _infer_moe_layers_enum_from_hf_config(
            {"first_k_dense_replace": 0, "moe_layer_freq": 0}, num_layers=8
        )
