"""File to store names for different metrics captured during profiling."""

import enum


class OperationMetrics(enum.Enum):
    """Enum for operation metrics used in profiling."""
    
    # MLP operations
    MLP_UP_PROJ = "mlp_up_proj"
    MLP_UP_PROJ_ALL_GATHER = "mlp_up_proj_all_gather"
    MLP_ACTIVATION = "mlp_activation"
    MLP_DOWN_PROJ = "mlp_down_proj"
    MLP_DOWN_PROJ_ALL_REDUCE = "mlp_down_proj_all_reduce"
    
    # Attention operations
    ATTN_PRE_PROJ = "attn_pre_proj"
    ATTN_PRE_PROJ_ALL_GATHER = "attn_pre_proj_all_gather"
    ATTN_POST_PROJ = "attn_post_proj"
    ATTN_POST_PROJ_ALL_REDUCE = "attn_post_proj_all_reduce"
    ATTN_KV_CACHE_SAVE = "attn_kv_cache_save"
    ATTN = "attn"
    ATTN_PREFILL = "attn_prefill"
    ATTN_DECODE = "attn_decode"
    # Catalog names for vLLM-grounded MLA scopes; native Frontier profiling wrappers
    # must add explicit timers before claiming measured MLA profiling support.
    ATTN_MLA_KV_CACHE_SAVE = "attn_mla_kv_cache_save"
    ATTN_MLA_PREFILL_KV_UP_PROJ = "attn_mla_prefill_kv_up_proj"
    ATTN_MLA_PREFILL = "attn_mla_prefill"
    ATTN_MLA_DECODE_Q_LATENT_PROJ = "attn_mla_decode_q_latent_proj"
    ATTN_MLA_DECODE = "attn_mla_decode"
    ATTN_MLA_V_UP_PROJ = "attn_mla_v_up_proj"
    ATTN_V4_MHC = "attn_v4_mhc"
    ATTN_V4_INDEXER = "attn_v4_indexer"
    ATTN_V4_COMPRESSOR = "attn_v4_compressor"
    ATTN_V4_SWA_KV_CACHE_SAVE = "attn_v4_swa_kv_cache_save"
    ATTN_V4_COMPRESSED_KV_CACHE_SAVE = "attn_v4_compressed_kv_cache_save"
    ATTN_V4_PREFILL = "attn_v4_prefill"
    ATTN_V4_DECODE = "attn_v4_decode"
    ATTN_V4_O_PROJ = "attn_v4_o_proj"
    ATTN_KDA_PROJ = "attn_kda_proj"
    ATTN_KDA_CONV = "attn_kda_conv"
    ATTN_KDA_GATE = "attn_kda_gate"
    ATTN_KDA_PREFILL = "attn_kda_prefill"
    ATTN_KDA_DECODE = "attn_kda_decode"
    ATTN_KDA_STATE_SAVE = "attn_kda_state_save"
    ATTN_KDA_O_PROJ = "attn_kda_o_proj"
    ATTN_ROPE = "attn_rope"
    ATTN_INPUT_RESHAPE = "attn_input_reshape"
    ATTN_OUTPUT_RESHAPE = "attn_output_reshape"
    
    # Embedding operations
    EMBED_LINEAR = "embed_linear"
    EMBED_ALL_REDUCE = "embed_all_reduce"
    MTP_FUSION_PROJ = "mtp_fusion_proj"
    LM_HEAD_LINEAR = "lm_head_linear"
    LM_HEAD_ALL_GATHER = "lm_head_all_gather"
    
    # Normalization operations
    INPUT_LAYERNORM = "input_layernorm"
    POST_ATTENTION_LAYERNORM = "post_attention_layernorm"
    NORM = "norm"
    
    # Other operations
    ADD = "add"
    NCCL_SEND = "nccl_send"
    NCCL_RECV = "nccl_recv"


class CpuOperationMetrics(enum.Enum):
    """Enum for CPU operation metrics used in profiling."""
    
    SCHEDULE = "schedule"
    SAMPLER_E2E = "sample_e2e"
    PREPARE_INPUTS_E2E = "prepare_inputs_e2e"
    MODEL_EXECUTION_E2E = "model_execution_e2e"
    PROCESS_MODEL_OUTPUTS = "process_model_outputs"
