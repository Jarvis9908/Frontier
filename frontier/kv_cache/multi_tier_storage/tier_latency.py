from __future__ import annotations

import math
from typing import Optional


class TierLatencyCalculator:
    """Deterministic transport-latency model for KV tier load/store (design phase 2).

    The latency is a pure bandwidth-bound model with **no GC tail injection**
    (``enable_gc=False`` in phase 2; GC stall is phase 3). Two transport paths:

    - **load** (SSD -> GPU, admit path for a below-hit request):
        - GDS off (strong-gateway C1, two serial segments):
          ``size/ssd_read_bw + size/host_link_bw``
        - GDS on (direct single segment, P5.4):
          ``size/ssd_direct_bw``
    - **store** (GPU -> SSD, batch-end path):
        - GDS off (two segments):
          ``size/host_link_bw + size/ssd_write_bw``
        - GDS on (single direct segment, Phase 6):
          ``size/ssd_direct_bw``

    Phase 6 splits the store path into two explicit stages:
    - **stage 1** (GPU -> DRAM, host-link only): ``size/host_link_bw``
    - **stage 2** (DRAM -> SSD, or GDS direct): ``size/ssd_write_bw`` or
      ``size/ssd_direct_bw`` when GDS is enabled.

    Bandwidths are in **GB/s** (bytes-per-second = bandwidth * 1e9). Sizes are in
    **bytes**. The returned latency is in **seconds**.

    ``is_active()`` short-circuits the whole multi-tier transport machinery when
    the SSD tier is disabled or every relevant bandwidth is 0 (phase 0/1
    byte-level regression: no events, no per-request time accrual).

    Phase 2 keeps ``enable_gc=False``; the GC stall skeleton (``query_stall``,
    ``is_busy``, ``io_queue``) lives on :class:`SSDTier` and is intentionally
    never called from here (K1): the latency is computed directly from the
    bandwidths above with zero stochastic component.
    """

    _BPS_SCALE = 1e9  # GB/s -> bytes/s

    def __init__(
        self,
        *,
        host_link_bandwidth_gbps: float,
        dram_to_ssd_read_bandwidth_gbps: float,
        dram_to_ssd_write_bandwidth_gbps: float,
        ssd_direct_bandwidth_gbps: float,
        gds_enabled: bool,
        ssd_active: bool,
        disk_io_parallelism: int = 1,
    ) -> None:
        self._host_link_bps = float(host_link_bandwidth_gbps) * self._BPS_SCALE
        self._ssd_read_bps = float(dram_to_ssd_read_bandwidth_gbps) * self._BPS_SCALE
        self._ssd_write_bps = float(dram_to_ssd_write_bandwidth_gbps) * self._BPS_SCALE
        self._ssd_direct_bps = float(ssd_direct_bandwidth_gbps) * self._BPS_SCALE
        self._gds_enabled = bool(gds_enabled)
        self._ssd_active = bool(ssd_active)
        self._disk_io_parallelism = max(1, int(disk_io_parallelism))

    # ------------------------------------------------------------------
    # Active gate (phase 0/1 byte-level regression short-circuit)
    # ------------------------------------------------------------------
    def is_active(self) -> bool:
        """True iff multi-tier transport latency should be modeled.

        Inactive (returns 0 latency, no events) when the SSD tier is disabled or
        when no load/store can accumulate positive time (all bandwidths 0 -> a
        0-sized transfer would otherwise be a div-by-zero). ``plan_load_for_admission``
        / ``plan_store_for_batch`` both gate on this before emitting events.
        """
        if not self._ssd_active:
            return False
        if self._gds_enabled:
            return self._ssd_direct_bps > 0
        # Strong-gateway path needs both the SSD read and host-link segments.
        return (self._ssd_read_bps > 0) and (self._host_link_bps > 0)

    def is_store_active(self) -> bool:
        """Store-side active gate. GDS extends to store direction (Phase 6)."""
        if not self._ssd_active:
            return False
        if self._gds_enabled:
            return self._ssd_direct_bps > 0
        return (self._host_link_bps > 0) and (self._ssd_write_bps > 0)

    # ------------------------------------------------------------------
    # Latency formulas (seconds). Bandwidth == 0 -> latency 0 (not inf).
    # ------------------------------------------------------------------
    def load_latency(self, size_bytes: int, num_chunks: int = 1) -> float:
        """Below-hit load latency for ``size_bytes`` of KV (SSD -> GPU).

        When ``num_chunks > 1``, the total size is partitioned into ``num_chunks``
        equal chunks; each chunk's per-chunk latency is computed from the serial
        formula, and the total is ``ceil(num_chunks / disk_io_parallelism) *
        per_chunk_latency``, modelling concurrent SSD I/O.
        """
        if size_bytes <= 0 or not self.is_active():
            return 0.0
        _nc = max(1, int(num_chunks))
        if _nc == 1:
            if self._gds_enabled:
                return size_bytes / self._ssd_direct_bps
            return (size_bytes / self._ssd_read_bps) + (size_bytes / self._host_link_bps)
        chunk_bytes = size_bytes / _nc
        if self._gds_enabled:
            per_chunk = chunk_bytes / self._ssd_direct_bps
        else:
            per_chunk = (chunk_bytes / self._ssd_read_bps) + (chunk_bytes / self._host_link_bps)
        waves = math.ceil(_nc / max(1, self._disk_io_parallelism))
        return waves * per_chunk

    def store_latency(self, size_bytes: int, num_chunks: int = 1) -> float:
        """Batch-end store latency for ``size_bytes`` of KV (GPU -> SSD).

        Phase 6: GDS extends to the store direction. When GDS is enabled the
        store is a single direct segment; otherwise it is the sum of stage 1
        (host-link) + stage 2 (SSD write). This is equivalent to
        ``store_stage1_latency() + store_stage2_latency()``.

        When ``num_chunks > 1``, the same concurrent-chunk formula as
        :meth:`load_latency` applies.
        """
        if size_bytes <= 0 or not self.is_store_active():
            return 0.0
        _nc = max(1, int(num_chunks))
        if _nc == 1:
            if self._gds_enabled:
                return size_bytes / self._ssd_direct_bps
            return (size_bytes / self._host_link_bps) + (size_bytes / self._ssd_write_bps)
        chunk_bytes = size_bytes / _nc
        if self._gds_enabled:
            per_chunk = chunk_bytes / self._ssd_direct_bps
        else:
            per_chunk = (chunk_bytes / self._host_link_bps) + (chunk_bytes / self._ssd_write_bps)
        waves = math.ceil(_nc / max(1, self._disk_io_parallelism))
        return waves * per_chunk

    def store_stage1_latency(self, size_bytes: int) -> float:
        """GPU -> DRAM store segment (host link only). Zero when GDS is enabled.

        Phase 6: this models the synchronous ``memcpy`` from GPU to CPU DRAM
        over the host link (PCIe / NVLink). It does NOT contend with the SSD
        NAND channels, so it is never queued behind GC.
        """
        if size_bytes <= 0 or not self._ssd_active:
            return 0.0
        if self._gds_enabled:
            return 0.0  # GDS bypasses host link entirely
        if self._host_link_bps <= 0:
            return 0.0
        return size_bytes / self._host_link_bps

    def store_stage2_latency(self, size_bytes: int) -> float:
        """DRAM -> SSD store segment (SSD write, or GDS direct write).

        Phase 6: this models the async CPU-to-disk write (background thread pool).
        When GDS is enabled, the write goes directly from GPU to SSD via
        GPUDirect Storage (single segment). This IS an SSD IO and may be
        queued behind GC via :meth:`SSDTier.plan_io`.
        """
        if size_bytes <= 0 or not self._ssd_active:
            return 0.0
        if self._gds_enabled:
            if self._ssd_direct_bps <= 0:
                return 0.0
            return size_bytes / self._ssd_direct_bps
        if self._ssd_write_bps <= 0:
            return 0.0
        return size_bytes / self._ssd_write_bps

    # ------------------------------------------------------------------
    # Phase 5 layerwise overlap (F1-c)
    # ------------------------------------------------------------------
    def layerwise_effective_load_latency(
        self,
        size_bytes: int,
        num_layers: int,
        per_layer_compute_sec: float,
        efficiency: float = 1.0,
    ) -> float:
        """Analytical pipeline overlap: reduce effective load latency via
        per-layer load/compute interleaving (F1-c).

        The pipeline formula:
          per_layer_load = total_load / num_layers
          overlapped_savings = efficiency * (L-1) * min(per_layer_load, per_layer_compute)
          effective = max(per_layer_load, total_load - overlapped_savings)

        *efficiency* is a tunable overlap efficiency factor in [0.0, 1.0]:
        ``1.0`` = perfect pipeline (original formula, backward-compatible);
        ``0.0`` = no overlap (equivalent to raw bandwidth-only latency).

        Clamped to ``load_latency(size_bytes)`` (never worse than no-overlap).

        When ``per_layer_compute_sec <= 0`` or ``num_layers <= 1``, returns the
        raw ``load_latency`` (no benefit).
        """
        if per_layer_compute_sec <= 0.0 or num_layers <= 1:
            return self.load_latency(size_bytes)
        total_load = self.load_latency(size_bytes)
        if total_load <= 0.0:
            return 0.0
        # Per-layer load: total / num_layers. Float division is safe here
        # because load_latency is linear in size for the basic bandwidth
        # path; disk_io_parallelism effects are captured in total_load.
        per_layer_load = total_load / float(num_layers)
        overlapped_savings = efficiency * (num_layers - 1) * min(per_layer_load, per_layer_compute_sec)
        effective = max(per_layer_load, total_load - overlapped_savings)
        return min(effective, total_load)

    @classmethod
    def from_configs(
        cls,
        *,
        host_link_bandwidth_gbps: float,
        mts_cfg,
        ssd_active: bool,
        disk_io_parallelism: int = 1,
    ) -> "TierLatencyCalculator":
        """Build from a :class:`MultiTierStorageConfig` + device host-link bw."""
        return cls(
            host_link_bandwidth_gbps=float(host_link_bandwidth_gbps),
            dram_to_ssd_read_bandwidth_gbps=float(
                getattr(mts_cfg, "dram_to_ssd_read_bandwidth_gbps", 0.0)
            ),
            dram_to_ssd_write_bandwidth_gbps=float(
                getattr(mts_cfg, "dram_to_ssd_write_bandwidth_gbps", 0.0)
            ),
            ssd_direct_bandwidth_gbps=float(
                getattr(mts_cfg, "ssd_direct_bandwidth_gbps", 0.0)
            ),
            gds_enabled=bool(getattr(mts_cfg, "gds_enabled", False)),
            ssd_active=bool(ssd_active),
            disk_io_parallelism=max(1, int(disk_io_parallelism)),
        )
