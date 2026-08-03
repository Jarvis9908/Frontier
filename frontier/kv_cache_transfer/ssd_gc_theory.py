"""Pure-function derivation of SSD GC parameters from device-level inputs.

``derive_theory_parameters`` maps the project's only SSD facts (capacity,
theoretical peak bandwidth, bandwidth efficiency) plus a few assumption-tier
knobs (fill ratio u, GC bandwidth fraction c, per-pass copy budget B_gc)
onto the parameters consumed by :class:`SsdGcState`.

Conservation contract (enforced in unit tests and asserted at runtime):

.. code-block:: text

    WA = 1 / (1 - u)
    B_eff = peak_gbps * bandwidth_efficiency
    copy_bw = B_eff * c
    write_volume: T = B_gc / (WA - 1)   and   (WA - 1) * T == B_gc
    occupancy:    B_gc = (high - low) * capacity
    stall_base = B_gc / copy_bw
    degraded_ratio = max(1 - c, 0.01)

Design reference: ``docs/roadmap/ssd-gc-theory-mode-design.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from frontier.config.multi_level_cache_config import (
        AnalyticalMultiLevelCacheConfig,
    )

_MIB = float(1024**2)
_MIN_DEGRADED_RATIO = 0.01


@dataclass(frozen=True)
class SsdGcTheoryParams:
    """Derived theory parameters (immutable audit record)."""

    fill_ratio: float
    write_amplification: float
    effective_bandwidth_gbps: float
    gc_bandwidth_fraction: float
    copy_bandwidth_gbps: float
    pass_budget_bytes: int
    trigger_threshold_bytes: int
    stall_base_ms: float
    degraded_ratio: float
    lognormal_mu: float
    fixed_overhead_ms: float
    threshold_overridden: bool = False


def derive_theory_parameters(
    config: "AnalyticalMultiLevelCacheConfig",
    capacity_bytes: int,
) -> SsdGcTheoryParams:
    """Derive GC parameters for one cache domain from config + capacity."""
    capacity = max(int(capacity_bytes), 0)
    u = float(config.gc_theory_fill_ratio)
    wa = float(config.write_amplification)
    if wa <= 0.0:
        wa = 1.0 / max(1.0 - u, 1e-9)

    peak_gbps = float(config.cpu_to_ssd_bandwidth_gbps)
    b_eff_gbps = peak_gbps * float(config.bandwidth_efficiency)
    c = float(config.gc_theory_gc_bandwidth_fraction)
    copy_bw_gbps = b_eff_gbps * c

    trigger = str(config.gc_trigger_mode)
    if trigger == "occupancy":
        high = float(config.gc_occupancy_high_watermark)
        low = float(config.gc_occupancy_low_watermark)
        pass_budget = int((high - low) * capacity)
        threshold = pass_budget
        overridden = False
    else:
        pass_budget = max(int(float(config.gc_theory_pass_budget_mib) * _MIB), 1)
        if float(config.gc_trigger_write_gb) > 0.0:
            threshold = int(float(config.gc_trigger_write_gb) * (1024**3))
            overridden = True
        else:
            threshold = max(
                int(
                    round(pass_budget / max(wa - 1.0, 1e-9))
                ),
                1,
            )
            overridden = False

    copy_bw_bytes_per_ms = copy_bw_gbps * 1e9 / (8.0 * 1e3)
    overhead_ms = float(config.gc_fixed_overhead_ms)
    if copy_bw_bytes_per_ms > 0.0:
        stall_base_ms = pass_budget / copy_bw_bytes_per_ms + overhead_ms
    else:
        stall_base_ms = overhead_ms
    stall_base_ms = max(stall_base_ms, 1e-9)

    return SsdGcTheoryParams(
        fill_ratio=u,
        write_amplification=wa,
        effective_bandwidth_gbps=b_eff_gbps,
        gc_bandwidth_fraction=c,
        copy_bandwidth_gbps=copy_bw_gbps,
        pass_budget_bytes=pass_budget,
        trigger_threshold_bytes=threshold,
        stall_base_ms=stall_base_ms,
        degraded_ratio=max(1.0 - c, _MIN_DEGRADED_RATIO),
        lognormal_mu=math.log(stall_base_ms),
        fixed_overhead_ms=overhead_ms,
        threshold_overridden=overridden,
    )
