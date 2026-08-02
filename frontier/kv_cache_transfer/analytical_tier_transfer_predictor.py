from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from frontier.config.multi_level_cache_config import (
        AnalyticalMultiLevelCacheConfig,
    )


class AnalyticalTierTransferPredictor:
    """Analytical latency model for lower-tier KV cache transfers.

    transfer_time_ms = latency_ms + (size_bytes / effective_bandwidth)

    Phase 1 uses only the CPU tier (GPU <-> CPU over PCIe); SSD segments
    are wired in phase 2.
    """

    def __init__(self, config: "AnalyticalMultiLevelCacheConfig") -> None:
        self._config = config

    def get_transfer_time_ms(
        self,
        size_bytes: int,
        bandwidth_gbps: float,
        latency_ms: float,
        concurrency: int = 1,
    ) -> float:
        size_bytes = max(int(size_bytes), 0)
        if size_bytes <= 0:
            return float(latency_ms)
        effective_bandwidth_gbps = (
            bandwidth_gbps * self._config.bandwidth_efficiency
        )
        concurrency = max(int(concurrency), 1)
        if self._config.enable_bandwidth_contention:
            effective_bandwidth_gbps /= concurrency
        bandwidth_bytes_per_ms = (effective_bandwidth_gbps * 1e9) / (8.0 * 1e3)
        return latency_ms + (size_bytes / bandwidth_bytes_per_ms)

    def _effective_size_bytes(self, num_blocks: int, bytes_per_block: int) -> int:
        size_bytes = int(num_blocks) * int(bytes_per_block)
        if self._config.enable_compression:
            return max(int(size_bytes / self._config.compression_ratio), 0)
        return size_bytes

    def get_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        concurrency: int = 1,
    ) -> float:
        """CPU -> GPU load latency (single segment in phase 1)."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_transfer_time_ms(
            size_bytes,
            self._config.gpu_to_cpu_bandwidth_gbps,
            self._config.gpu_to_cpu_latency_ms,
            concurrency,
        )

    def get_layer_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        num_layers: int,
        concurrency: int = 1,
    ) -> float:
        """CPU -> GPU load latency for a single KV layer.

        ``bytes_per_block`` is the whole-block (all-layers) byte count; the
        per-layer byte count is derived by uniform division. This matches the
        assumption that every transformer layer owns the same KV size.
        """
        num_layers = max(int(num_layers), 1)
        per_layer_bytes = self._effective_size_bytes(
            num_blocks, max(int(bytes_per_block) // num_layers, 1)
        )
        return self.get_transfer_time_ms(
            per_layer_bytes,
            self._config.gpu_to_cpu_bandwidth_gbps,
            self._config.gpu_to_cpu_latency_ms,
            concurrency,
        )

    def get_store_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        concurrency: int = 1,
    ) -> float:
        """GPU -> CPU store latency."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_transfer_time_ms(
            size_bytes,
            self._config.gpu_to_cpu_bandwidth_gbps,
            self._config.gpu_to_cpu_latency_ms,
            concurrency,
        )

    def get_ssd_store_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        concurrency: int = 1,
    ) -> float:
        """GPU -> SSD store latency (SSD sequential write link)."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_transfer_time_ms(
            size_bytes,
            self._config.gpu_to_ssd_bandwidth_gbps,
            self._config.gpu_to_ssd_latency_ms,
            concurrency,
        )

    def get_ssd_to_cpu_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        concurrency: int = 1,
    ) -> float:
        """SSD -> CPU segment latency (two-stage load, segment 1)."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_transfer_time_ms(
            size_bytes,
            self._config.cpu_to_ssd_bandwidth_gbps,
            self._config.cpu_to_ssd_latency_ms,
            concurrency,
        )

    def get_ssd_to_cpu_layer_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        num_layers: int,
        concurrency: int = 1,
    ) -> float:
        """SSD -> CPU segment latency for a single KV layer."""
        num_layers = max(int(num_layers), 1)
        per_layer_bytes = self._effective_size_bytes(
            num_blocks, max(int(bytes_per_block) // num_layers, 1)
        )
        return self.get_transfer_time_ms(
            per_layer_bytes,
            self._config.cpu_to_ssd_bandwidth_gbps,
            self._config.cpu_to_ssd_latency_ms,
            concurrency,
        )
