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
    ) -> float:
        size_bytes = max(int(size_bytes), 0)
        if size_bytes <= 0:
            return float(latency_ms)
        bandwidth_bytes_per_ms = (bandwidth_gbps * 1e9) / (8.0 * 1e3)
        return latency_ms + (size_bytes / bandwidth_bytes_per_ms)

    def _effective_size_bytes(self, num_blocks: int, bytes_per_block: int) -> int:
        size_bytes = int(num_blocks) * int(bytes_per_block)
        if self._config.enable_compression:
            return max(int(size_bytes / self._config.compression_ratio), 0)
        return size_bytes

    def get_load_time_ms(self, num_blocks: int, bytes_per_block: int) -> float:
        """CPU -> GPU load latency (single segment in phase 1)."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_transfer_time_ms(
            size_bytes,
            self._config.gpu_to_cpu_bandwidth_gbps,
            self._config.gpu_to_cpu_latency_ms,
        )

    def get_store_time_ms(self, num_blocks: int, bytes_per_block: int) -> float:
        """GPU -> CPU store latency."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_transfer_time_ms(
            size_bytes,
            self._config.gpu_to_cpu_bandwidth_gbps,
            self._config.gpu_to_cpu_latency_ms,
        )

    def get_ssd_store_time_ms(self, num_blocks: int, bytes_per_block: int) -> float:
        """GPU -> SSD store latency."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_transfer_time_ms(
            size_bytes,
            self._config.gpu_to_ssd_bandwidth_gbps,
            self._config.gpu_to_ssd_latency_ms,
        )

    def get_ssd_to_cpu_load_time_ms(
        self, num_blocks: int, bytes_per_block: int
    ) -> float:
        """SSD -> CPU segment latency (two-stage load, segment 1)."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_transfer_time_ms(
            size_bytes,
            self._config.cpu_to_ssd_bandwidth_gbps,
            self._config.cpu_to_ssd_latency_ms,
        )
