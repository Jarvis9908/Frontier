from __future__ import annotations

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
    - **store** (GPU -> SSD, batch-end path, always two segments):
        ``size/host_link_bw + size/ssd_write_bw``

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
    ) -> None:
        self._host_link_bps = float(host_link_bandwidth_gbps) * self._BPS_SCALE
        self._ssd_read_bps = float(dram_to_ssd_read_bandwidth_gbps) * self._BPS_SCALE
        self._ssd_write_bps = float(dram_to_ssd_write_bandwidth_gbps) * self._BPS_SCALE
        self._ssd_direct_bps = float(ssd_direct_bandwidth_gbps) * self._BPS_SCALE
        self._gds_enabled = bool(gds_enabled)
        self._ssd_active = bool(ssd_active)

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
        """Store-side active gate. Store never uses GDS (always two segments)."""
        if not self._ssd_active:
            return False
        return (self._host_link_bps > 0) and (self._ssd_write_bps > 0)

    # ------------------------------------------------------------------
    # Latency formulas (seconds). Bandwidth == 0 -> latency 0 (not inf).
    # ------------------------------------------------------------------
    def load_latency(self, size_bytes: int) -> float:
        """Below-hit load latency for ``size_bytes`` of KV (SSD -> GPU)."""
        if size_bytes <= 0 or not self.is_active():
            return 0.0
        if self._gds_enabled:
            return size_bytes / self._ssd_direct_bps
        return (size_bytes / self._ssd_read_bps) + (size_bytes / self._host_link_bps)

    def store_latency(self, size_bytes: int) -> float:
        """Batch-end store latency for ``size_bytes`` of KV (GPU -> SSD).

        Store is always two segments (host-link + SSD write) regardless of GDS:
        GDS is a load-only direct path (P5.4).
        """
        if size_bytes <= 0 or not self.is_store_active():
            return 0.0
        return (size_bytes / self._host_link_bps) + (size_bytes / self._ssd_write_bps)

    @classmethod
    def from_configs(
        cls,
        *,
        host_link_bandwidth_gbps: float,
        mts_cfg,
        ssd_active: bool,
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
        )
