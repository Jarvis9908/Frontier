from __future__ import annotations

import math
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

    # ------------------------------------------------------------------
    # GDS (GPUDirect Storage) transport: single-segment SSD <-> GPU DMA.
    # Transfer sizes are quantized up to gds_alignment_bytes (O_DIRECT);
    # transfers larger than the registered GPU pool are modeled as serial
    # chunks, each paying fixed latency (the pool caps in-flight bytes, so
    # chunks of the same transfer never contend with each other).
    # ------------------------------------------------------------------

    @property
    def is_gds_mode(self) -> bool:
        return str(getattr(self._config, "ssd_io_mode", "staged")) == "gds"

    def _gds_aligned_size_bytes(
        self, num_blocks: int, bytes_per_block: int
    ) -> int:
        """Quantize a whole-block transfer size up to the O_DIRECT
        alignment. Only affects transfer duration, never capacity."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        if size_bytes <= 0:
            return 0
        alignment = max(int(self._config.gds_alignment_bytes), 1)
        return int(math.ceil(size_bytes / alignment) * alignment)

    def _gds_chunk_spec(self, size_bytes: int) -> tuple[int, int]:
        """Return ``(chunk_bytes, num_chunks)`` for a GDS transfer.

        Chunking is derived from the explicit ``gds_chunk_size_mb`` when
        set, otherwise from ``gds_buffer_pool_mb`` (transfers larger than
        the registered pool must be staged through it in serial pieces).
        """
        size_bytes = max(int(size_bytes), 0)
        if size_bytes <= 0:
            return 1, 0
        alignment = max(int(self._config.gds_alignment_bytes), 1)
        chunk_mb = float(self._config.gds_chunk_size_mb)
        if chunk_mb <= 0:
            chunk_mb = float(self._config.gds_buffer_pool_mb)
        chunk_bytes = max(int(chunk_mb * 1024 * 1024), alignment)
        chunk_bytes = int(math.floor(chunk_bytes / alignment) * alignment)
        if chunk_bytes <= 0:
            chunk_bytes = alignment
        num_chunks = int(math.ceil(size_bytes / chunk_bytes))
        return chunk_bytes, num_chunks

    def _gds_transfer_time_ms(
        self,
        size_bytes: int,
        bandwidth_gbps: float,
        latency_ms: float,
        concurrency: int = 1,
    ) -> float:
        """GDS transfer duration with alignment quantization and serial
        chunking through the registered GPU pool."""
        size_bytes = max(int(size_bytes), 0)
        if size_bytes <= 0:
            return float(latency_ms)
        chunk_bytes, num_chunks = self._gds_chunk_spec(size_bytes)
        per_chunk_time = self.get_transfer_time_ms(
            min(size_bytes, chunk_bytes),
            bandwidth_gbps,
            latency_ms,
            concurrency,
        )
        return float(num_chunks) * per_chunk_time

    def get_gds_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        concurrency: int = 1,
    ) -> float:
        """GDS SSD -> GPU direct load latency (single segment)."""
        size_bytes = self._gds_aligned_size_bytes(num_blocks, bytes_per_block)
        return self._gds_transfer_time_ms(
            size_bytes,
            self._config.gds_read_bandwidth_gbps,
            self._config.gds_read_latency_ms,
            concurrency,
        )

    def get_gds_store_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        concurrency: int = 1,
    ) -> float:
        """GDS GPU -> SSD direct store latency (single segment)."""
        size_bytes = self._gds_aligned_size_bytes(num_blocks, bytes_per_block)
        return self._gds_transfer_time_ms(
            size_bytes,
            self._config.gds_write_bandwidth_gbps,
            self._config.gds_write_latency_ms,
            concurrency,
        )

    def get_gds_layer_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        num_layers: int,
        concurrency: int = 1,
    ) -> float:
        """GDS SSD -> GPU direct load latency for a single KV layer."""
        num_layers = max(int(num_layers), 1)
        per_layer_bytes = self._gds_aligned_size_bytes(
            num_blocks, max(int(bytes_per_block) // num_layers, 1)
        )
        return self._gds_transfer_time_ms(
            per_layer_bytes,
            self._config.gds_read_bandwidth_gbps,
            self._config.gds_read_latency_ms,
            concurrency,
        )

    # ------------------------------------------------------------------
    # RPS (remote pooled storage): dual-ledger transfer model.
    #
    # A single RPS transfer traverses the target server's aggregated SSD
    # pool and then the shared L1 switch. Both are serial resources, so the
    # net duration is the sum of the pool segment and the switch segment.
    # ``bytes_per_block`` is expected to be the full-replica byte count for
    # the shared ledgers (A' accounting; the ranks-per-node multiplier for
    # node-side CPU segments is wired by the scheduler in M3).
    # ------------------------------------------------------------------

    def rps_enabled(self) -> bool:
        return int(getattr(self._config, "rps_ssds_per_server", 0) or 0) > 0

    def _rps_pool_bandwidth_gbps(self, is_write: bool) -> float:
        per_ssd = (
            self._config.rps_per_ssd_write_bandwidth_gbps
            if is_write
            else self._config.rps_per_ssd_read_bandwidth_gbps
        )
        return (
            float(per_ssd)
            * int(self._config.rps_ssds_per_server)
            * float(self._config.rps_pooling_efficiency)
        )

    def _rps_switch_bandwidth_gbps(self) -> float:
        return (
            float(self._config.l1_switch_bandwidth_gbps)
            * float(self._config.l1_switch_efficiency)
        )

    def _rps_chunk_spec(self, size_bytes: int) -> tuple[int, int]:
        """Return the aligned RPS chunk size and chunk count.

        RPS RDMA transfers use the registered buffer pool as the default
        chunk size.  The analytical layerwise experiment charges the fixed
        SSD and network latency once for every such chunk, while charging the
        payload bytes only once over each shared link.
        """
        size_bytes = max(int(size_bytes), 0)
        if size_bytes <= 0:
            return 1, 0
        alignment = max(int(self._config.rps_alignment_bytes), 1)
        chunk_mb = float(self._config.rps_chunk_size_mb)
        if chunk_mb <= 0:
            chunk_mb = float(self._config.rps_buffer_pool_mb)
        chunk_bytes = max(int(chunk_mb * 1024 * 1024), alignment)
        chunk_bytes = int(chunk_bytes // alignment * alignment)
        if chunk_bytes <= 0:
            chunk_bytes = alignment
        aligned_size = int(math.ceil(size_bytes / alignment) * alignment)
        return chunk_bytes, int(math.ceil(aligned_size / chunk_bytes))

    def get_rps_layer_transfer_time_ms(
        self,
        size_bytes: int,
        pool_concurrency: int = 1,
        switch_concurrency: int = 1,
        *,
        fixed_latency_ms: float | None = None,
        extra_latency_ms: float = 0.0,
        per_chunk_fixed_latency: bool = False,
    ) -> float:
        """Analytical RPS RDMA duration for one layer's exact payload.

        With ``per_chunk_fixed_latency=True`` this implements the experiment
        model directly:

        ``K * (ssd_latency + network_latency) + D/B_pool + D/B_switch``.

        In the per-chunk analytical mode, ``extra_latency_ms`` is the tail
        delta for each registered RDMA chunk as well.  This keeps a tail-
        affected layer's physical I/O cost proportional to its chunk count.
        When chunk charging is disabled, the extra latency remains a single
        layer-level delta for backwards-compatible callers.
        """
        size_bytes = max(int(size_bytes), 0)
        fixed = (
            float(self._config.rps_per_ssd_read_latency_ms)
            if fixed_latency_ms is None
            else max(float(fixed_latency_ms), 0.0)
        )
        if size_bytes <= 0:
            return fixed + float(self._config.rps_network_latency_ms)

        if not per_chunk_fixed_latency:
            return self.get_rps_net_time_ms(
                size_bytes,
                False,
                pool_concurrency,
                switch_concurrency,
            ) + max(float(extra_latency_ms), 0.0)

        _, num_chunks = self._rps_chunk_spec(size_bytes)
        pool_data_ms = self.get_transfer_time_ms(
            size_bytes,
            self._rps_pool_bandwidth_gbps(False),
            0.0,
            pool_concurrency,
        )
        switch_data_ms = self.get_transfer_time_ms(
            size_bytes,
            self._rps_switch_bandwidth_gbps(),
            0.0,
            switch_concurrency,
        )
        fixed_per_chunk_ms = fixed + float(self._config.rps_network_latency_ms)
        tail_per_chunk_ms = max(float(extra_latency_ms), 0.0)
        return (
            float(num_chunks) * (fixed_per_chunk_ms + tail_per_chunk_ms)
            + pool_data_ms
            + switch_data_ms
        )

    def get_rps_pool_time_ms(
        self,
        size_bytes: int,
        is_write: bool,
        concurrency: int = 1,
    ) -> float:
        """Server-pool segment duration (per-server ledger)."""
        latency = (
            self._config.rps_per_ssd_write_latency_ms
            if is_write
            else self._config.rps_per_ssd_read_latency_ms
        )
        return self.get_transfer_time_ms(
            size_bytes,
            self._rps_pool_bandwidth_gbps(is_write),
            latency,
            concurrency,
        )

    def get_rps_switch_time_ms(
        self,
        size_bytes: int,
        is_write: bool,
        concurrency: int = 1,
    ) -> float:
        """L1 switch segment duration (cluster-wide ledger)."""
        return self.get_transfer_time_ms(
            size_bytes,
            self._rps_switch_bandwidth_gbps(),
            self._config.rps_network_latency_ms,
            concurrency,
        )

    def get_rps_net_time_ms(
        self,
        size_bytes: int,
        is_write: bool,
        pool_concurrency: int = 1,
        switch_concurrency: int = 1,
    ) -> float:
        """Full RPS transfer duration = pool segment + switch segment."""
        if not self.rps_enabled():
            raise ValueError("RPS tier is disabled (rps_ssds_per_server=0)")
        return (
            self.get_rps_pool_time_ms(
                size_bytes, is_write, pool_concurrency
            )
            + self.get_rps_switch_time_ms(
                size_bytes, is_write, switch_concurrency
            )
        )

    def get_rps_store_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        pool_concurrency: int = 1,
        switch_concurrency: int = 1,
    ) -> float:
        """GPU -> RPS store latency (single segment over both ledgers)."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_rps_net_time_ms(
            size_bytes, True, pool_concurrency, switch_concurrency
        )

    def get_rps_to_cpu_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        pool_concurrency: int = 1,
        switch_concurrency: int = 1,
    ) -> float:
        """RPS -> CPU segment latency (staged load, segment 1)."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_rps_net_time_ms(
            size_bytes, False, pool_concurrency, switch_concurrency
        )

    def get_rps_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        pool_concurrency: int = 1,
        switch_concurrency: int = 1,
    ) -> float:
        """RPS -> GPU direct load latency (rdma mode, single segment)."""
        size_bytes = self._effective_size_bytes(num_blocks, bytes_per_block)
        return self.get_rps_net_time_ms(
            size_bytes, False, pool_concurrency, switch_concurrency
        )

    def get_rps_to_cpu_layer_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        num_layers: int,
        pool_concurrency: int = 1,
        switch_concurrency: int = 1,
    ) -> float:
        """RPS -> CPU segment latency for a single KV layer (staged)."""
        num_layers = max(int(num_layers), 1)
        per_layer_bytes = self._effective_size_bytes(
            num_blocks, max(int(bytes_per_block) // num_layers, 1)
        )
        return self.get_rps_net_time_ms(
            per_layer_bytes, False, pool_concurrency, switch_concurrency
        )

    def get_rps_layer_load_time_ms(
        self,
        num_blocks: int,
        bytes_per_block: int,
        num_layers: int,
        pool_concurrency: int = 1,
        switch_concurrency: int = 1,
    ) -> float:
        """RPS -> GPU direct load latency for a single KV layer (rdma)."""
        num_layers = max(int(num_layers), 1)
        per_layer_bytes = self._effective_size_bytes(
            num_blocks, max(int(bytes_per_block) // num_layers, 1)
        )
        return self.get_rps_net_time_ms(
            per_layer_bytes, False, pool_concurrency, switch_concurrency
        )
