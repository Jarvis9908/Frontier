from typing import Optional

from frontier.attention.memory import get_attention_runtime_kv_layout
from frontier.attention.model_binding import bind_attention_family
from frontier.config import ReplicaConfig
from frontier.errors import FrontierMemoryOOMError
from frontier.entities.replica import Replica
from frontier.spec_decode import method_uses_lookahead_slots
from frontier.types import ClusterType
from frontier.utils.param_counter import ParamCounter


class MemoryPlanner:
    def __init__(
        self,
        replica_config: ReplicaConfig,
        replica: Replica,
        cluster_type: ClusterType = None,
    ) -> None:
        self._replica_config = replica_config
        self._replica = replica
        self._cluster_type = cluster_type

        self._param_counter = ParamCounter(
            replica_config=replica_config,
            cluster_type=self._cluster_type,
        )

    def _get_effective_gpu_memory_utilization(
        self, gpu_memory_utilization: Optional[float]
    ) -> float:
        if gpu_memory_utilization is not None:
            if gpu_memory_utilization <= 0 or gpu_memory_utilization > 1.0:
                raise ValueError(
                    "gpu_memory_utilization must be in (0, 1], "
                    f"got={gpu_memory_utilization!r}"
                )
            return gpu_memory_utilization

        return 1 - self._replica.memory_margin_fraction

    def _get_requested_memory_bytes(
        self, gpu_memory_utilization: Optional[float]
    ) -> int:
        utilization = self._get_effective_gpu_memory_utilization(
            gpu_memory_utilization
        )
        return int(self._replica.total_memory_gb * 1024**3 * utilization)

    @staticmethod
    def _validate_non_kv_cache_overhead_bytes(
        non_kv_cache_overhead_bytes: int,
    ) -> int:
        if non_kv_cache_overhead_bytes < 0:
            raise ValueError(
                "non_kv_cache_overhead_bytes must be >= 0, "
                f"got={non_kv_cache_overhead_bytes!r}"
            )
        return int(non_kv_cache_overhead_bytes)

    def _raise_memory_oom(
        self,
        *,
        reason: str,
        message: str,
        details: dict[str, object],
    ) -> None:
        cluster_name = (
            self._cluster_type.name if self._cluster_type is not None else "MONOLITHIC"
        )
        error_details = {
            "cluster_type": cluster_name,
            "model_name": self._replica_config.model_config.get_name(),
            **details,
        }
        raise FrontierMemoryOOMError(
            message,
            reason=reason,
            details=error_details,
        )

    def _get_kv_cache_memory_per_layer_per_request(self) -> int:
        # DECODE_FFN does not allocate KV cache blocks.
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0

        return (
            self._get_kv_cache_dtype_size_bytes()
            * self._get_kv_cache_elements_per_token_per_worker()
            * self._replica.max_request_tokens
        )

    def _get_kv_cache_dtype_size_bytes(self) -> float:
        """KV cache element size in bytes (2.0 BF16 default; FP8 = 1.0).

        Honors an explicit ``kv_cache_transfer`` quantization precision when
        configured, otherwise defaults to BF16.
        """
        try:
            from frontier.config import get_quantization_manager

            quant_manager = get_quantization_manager()
            if quant_manager.has_explicit_precision("kv_cache_transfer"):
                return float(
                    quant_manager.get_precision("kv_cache_transfer").bytes_per_element
                )
        except Exception:
            pass
        return 2.0

    def _get_kv_cache_elements_per_token_per_worker(self) -> int:
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0

        family = bind_attention_family(self._replica_config.model_config).family
        layout = get_attention_runtime_kv_layout(
            family,
            runtime_num_kv_heads_per_worker=(
                self._replica.kv_heads_per_tensor_parallel_worker
            ),
            runtime_head_size=self._replica.attention_head_dim,
        )
        return layout.elements_per_token_per_worker

    def _uses_heterogeneous_kv_bytes(self) -> bool:
        """Return whether per-layer KV bytes vary by layer (DeepSeek-V4)."""
        family = bind_attention_family(self._replica_config.model_config).family
        return family.family_id == "sparse_mla_v4_attention"

    def _uses_kimi_k3_hybrid_kv_bytes(self) -> bool:
        """Return whether per-layer KV bytes mix MLA blocks and KDA state."""
        family = bind_attention_family(self._replica_config.model_config).family
        return family.family_id == "kimi_k3_hybrid_attention"

    def _get_kimi_k3_kda_state_bytes(self) -> int:
        """Per-rank KDA recurrent + conv state bytes (all KDA layers)."""
        model = self._replica_config.model_config
        linear_attn_config = model.linear_attn_config or {}
        heads = int(linear_attn_config.get("num_heads", 0) or 0)
        head_dim = int(linear_attn_config.get("head_dim", 0) or 0)
        conv_kernel = int(linear_attn_config.get("short_conv_kernel_size", 4) or 4)
        attn_tp = max(1, int(self._replica_config.attn_tensor_parallel_size))
        if heads <= 0 or head_dim <= 0:
            return 0
        local_heads = max(1, heads // attn_tp)
        per_layer_state_bytes = (
            local_heads * head_dim * head_dim
            + (3 * heads * head_dim // attn_tp) * (conv_kernel - 1)
        ) * 2
        kda_layer_count = len(
            set(
                int(value)
                for value in (linear_attn_config.get("kda_layers") or [])
            )
        )
        return int(per_layer_state_bytes * max(kda_layer_count, 0))

    def _get_kimi_k3_mla_bytes_per_block(self, block_size: int) -> int:
        """Gated-MLA latent block bytes (24 layers, NoPE, BF16)."""
        model = self._replica_config.model_config
        kv_lora_rank = int(getattr(model, "kv_lora_rank", 0) or 0)
        full_attn_layer_count = len(
            set(
                int(value)
                for value in (
                    (model.linear_attn_config or {}).get("full_attn_layers") or []
                )
            )
        )
        return int(2 * kv_lora_rank * int(block_size) * full_attn_layer_count)

    def _get_kimi_k3_total_kv_bytes_per_block(self, block_size: int) -> int:
        """K3 prefix-block payload: MLA latent blocks + KDA boundary states."""
        return (
            self._get_kimi_k3_mla_bytes_per_block(block_size)
            + self._get_kimi_k3_kda_state_bytes()
        )

    def _get_v4_total_kv_bytes_per_block(self, block_size: int) -> int:
        model = self._replica_config.model_config
        return int(
            sum(
                model.get_v4_kv_cache_bytes_per_block(layer_id, int(block_size))
                for layer_id in range(model.num_layers)
            )
        )

    def _get_kv_cache_memory_per_layer_per_block(self, block_size: int) -> int:
        # DECODE_FFN does not allocate KV cache blocks.
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0

        if self._uses_heterogeneous_kv_bytes():
            total = self._get_v4_total_kv_bytes_per_block(block_size)
            return max(int(total / max(int(self._replica.num_layers), 1)), 1)
        if self._uses_kimi_k3_hybrid_kv_bytes():
            total = self._get_kimi_k3_total_kv_bytes_per_block(block_size)
            return max(int(total / max(int(self._replica.num_layers), 1)), 1)

        return (
            self._get_kv_cache_dtype_size_bytes()
            * block_size
            * self._get_kv_cache_elements_per_token_per_worker()
        )

    def get_kv_cache_bytes_per_block(self, block_size: int) -> int:
        """Total KV cache bytes for one full block across all layers
        (per worker), used for lower-tier capacity conversion."""
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0
        if self._uses_heterogeneous_kv_bytes():
            return self._get_v4_total_kv_bytes_per_block(block_size)
        if self._uses_kimi_k3_hybrid_kv_bytes():
            return self._get_kimi_k3_total_kv_bytes_per_block(block_size)
        return (
            self._get_kv_cache_memory_per_layer_per_block(block_size)
            * self._replica.num_layers
        )

    def _get_parameter_memory_per_device(self) -> int:
        return int(
            self._get_param_bytes_per_element()
            * self._param_counter.get_num_parameters_per_device()
        )

    def _get_param_bytes_per_element(self) -> float:
        """Weight element size in bytes (2.0 BF16 default; FP8 = 1.0)."""
        quantization_config = getattr(
            self._replica_config.model_config, "quantization_config", None
        )
        if quantization_config is not None:
            quant_method = str(
                getattr(quantization_config, "quant_method", "") or ""
            ).lower()
            if quant_method == "fp8":
                return 1.0
            if quant_method == "mxfp4":
                # MXFP4 E2M1 payload + UE8M0 scale (1 byte / 32 elements).
                return 0.5 + 1.0 / 32.0
        return 2.0

    def get_parameter_memory_per_device_bytes(self) -> int:
        """Return parameter memory per device in bytes."""
        return self._get_parameter_memory_per_device()

    def _get_kv_cache_memory_per_device_per_request(self) -> int:
        # DECODE_FFN does not allocate KV cache blocks.
        if self._cluster_type == ClusterType.DECODE_FFN:
            return 0

        if self._uses_heterogeneous_kv_bytes():
            model = self._replica_config.model_config
            return int(
                sum(
                    model.get_v4_kv_cache_bytes_per_block(
                        layer_id, self._replica.max_request_tokens
                    )
                    for layer_id in range(model.num_layers)
                )
            )
        if self._uses_kimi_k3_hybrid_kv_bytes():
            return self._get_kimi_k3_total_kv_bytes_per_block(
                self._replica.max_request_tokens
            )

        return (
            self._get_kv_cache_memory_per_layer_per_request()
            * self._replica.num_layers
        )

    def get_num_blocks(
        self,
        *,
        block_size: int,
        gpu_memory_utilization: Optional[float] = None,
        non_kv_cache_overhead_bytes: int = 0,
    ) -> int:
        """Estimate vLLM-style KV cache block count for one device.

        vLLM computes:
          requested_memory = total_memory * gpu_memory_utilization
          available_kv_cache_memory = requested_memory - non_kv_cache_memory
          num_blocks = floor(available_kv_cache_memory / page_size / num_layers)

        Frontier approximates non_kv_cache_memory with parameter memory
        plus an optional calibrated overhead term.
        """
        page_size = self._get_kv_cache_memory_per_layer_per_block(block_size)
        if page_size == 0:
            return 0

        requested_memory = self._get_requested_memory_bytes(gpu_memory_utilization)
        parameter_memory_per_device = self._get_parameter_memory_per_device()
        overhead_bytes = self._validate_non_kv_cache_overhead_bytes(
            non_kv_cache_overhead_bytes
        )

        if parameter_memory_per_device >= requested_memory:
            self._raise_memory_oom(
                reason="parameter_memory_exceeds_requested_budget",
                message=(
                    "Model parameter shard does not fit inside the requested GPU "
                    "memory budget."
                ),
                details={
                    "requested_memory_bytes": requested_memory,
                    "parameter_memory_per_device_bytes": parameter_memory_per_device,
                    "non_kv_cache_overhead_bytes": overhead_bytes,
                    "block_size": int(block_size),
                },
            )

        available_kv_cache_memory = (
            requested_memory - parameter_memory_per_device - overhead_bytes
        )
        if available_kv_cache_memory <= 0:
            self._raise_memory_oom(
                reason="insufficient_kv_cache_budget",
                message="No KV cache budget remains after subtracting weights and non-KV overhead.",
                details={
                    "requested_memory_bytes": requested_memory,
                    "parameter_memory_per_device_bytes": parameter_memory_per_device,
                    "non_kv_cache_overhead_bytes": overhead_bytes,
                    "available_kv_cache_memory_bytes": available_kv_cache_memory,
                    "block_size": int(block_size),
                    "page_size_bytes": int(page_size),
                    "num_layers": int(self._replica.num_layers),
                },
            )

        num_blocks = int(
            available_kv_cache_memory // page_size // self._replica.num_layers
        )
        num_blocks = max(num_blocks, 0)

        if num_blocks <= 0:
            self._raise_memory_oom(
                reason="insufficient_kv_cache_budget",
                message="Not enough KV cache budget to allocate even one block.",
                details={
                    "requested_memory_bytes": requested_memory,
                    "parameter_memory_per_device_bytes": parameter_memory_per_device,
                    "available_kv_cache_memory_bytes": available_kv_cache_memory,
                    "non_kv_cache_overhead_bytes": overhead_bytes,
                    "page_size_bytes": int(page_size),
                    "num_layers": int(self._replica.num_layers),
                },
            )

        return num_blocks

    def get_max_batch_size(
        self,
        gpu_memory_utilization: Optional[float] = None,
        non_kv_cache_overhead_bytes: int = 0,
    ) -> int:
        """Return a legacy worst-case request-count estimate.

        Warning:
            This uses `replica.max_request_tokens` as a static per-request KV
            footprint proxy, so it is intentionally conservative and should not
            be used as the runtime admission bound for `vllm_v1` or `sglang`
            schedulers. Those schedulers admit work using token budget and
            block-level checks at runtime.
        """
        requested_memory = self._get_requested_memory_bytes(gpu_memory_utilization)
        parameter_memory_per_device = self._get_parameter_memory_per_device()
        overhead_bytes = self._validate_non_kv_cache_overhead_bytes(
            non_kv_cache_overhead_bytes
        )
        kv_cache_memory_per_device_per_request = (
            self._get_kv_cache_memory_per_device_per_request()
        )

        memory_for_kv_cache = (
            requested_memory - parameter_memory_per_device - overhead_bytes
        )

        # For clusters that do not use KV cache (e.g., DECODE_FFN),
        # the batch size is bounded by an activation-memory proxy.
        if kv_cache_memory_per_device_per_request == 0:
            if self._cluster_type == ClusterType.DECODE_FFN:
                estimated_memory_per_request = max(
                    parameter_memory_per_device // 100,
                    1024 * 1024,
                )
                number_of_requests = max(
                    1, memory_for_kv_cache // estimated_memory_per_request
                )
            else:
                raise NotImplementedError(
                    f"Unsupported cluster_type: {self._cluster_type}"
                )
        else:
            number_of_requests = (
                memory_for_kv_cache // kv_cache_memory_per_device_per_request
            )

        if number_of_requests <= 0:
            self._raise_memory_oom(
                reason="insufficient_request_budget",
                message="Not enough memory to store even a single worst-case request.",
                details={
                    "requested_memory_bytes": requested_memory,
                    "parameter_memory_per_device_bytes": parameter_memory_per_device,
                    "memory_for_kv_cache_bytes": memory_for_kv_cache,
                    "kv_cache_per_request_bytes": kv_cache_memory_per_device_per_request,
                    "non_kv_cache_overhead_bytes": overhead_bytes,
                },
            )

        return number_of_requests

    def get_max_request_slots(
        self,
        gpu_memory_utilization: Optional[float] = None,
        non_kv_cache_overhead_bytes: int = 0,
    ) -> int:
        return (
            self.get_max_batch_size(
                gpu_memory_utilization,
                non_kv_cache_overhead_bytes,
            )
            * self._replica.num_pipeline_stages
        )

    @staticmethod
    def estimate_speculative_lookahead_tokens(
        method: str, planned_draft_tokens: int
    ) -> int:
        planned = int(planned_draft_tokens)
        if planned < 0:
            raise ValueError(
                f"planned_draft_tokens must be >= 0, got={planned_draft_tokens}"
            )
        if not method_uses_lookahead_slots(method):
            return 0
        return planned
