"""Per-domain SSD garbage-collection (GC) long-tail latency state machine.

GC is modeled as an SSD link service model, orthogonal to the KV storage
layer: :class:`SsdGcState` decides when a GC pass fires, how long it lasts,
and how SSD I/O is served while it is in flight. It is created per cache
domain (same lifecycle as :class:`TransferBandwidthLedger`) and consulted by
the KV tier transport events through ``plan_io``.

Design reference: ``docs/roadmap/ssd-gc-long-tail-latency-design.md``.

Trigger models
--------------
- ``write_volume`` (default): a cumulative host-write counter accrues every
  completed SSD store; a pass fires when the counter crosses a threshold
  derived from over-provisioning and write amplification
  (``threshold = op_bytes * WA``, ``WA = 1/(1-u)`` when not configured).
- ``occupancy``: a pass fires when the cache-domain SSD usage reaches the
  high watermark; the per-pass reclaim budget is ``(high-low) * capacity``
  and the pass re-arms after that budget of new stores (reclaim debt).
- ``periodic``: a pass fires every ``gc_interval_sec`` of simulation time,
  optionally phase-shifted per domain.
- ``off``: explicit no-GC control group.

Parameter sources
-----------------
- ``explicit`` (default): all ``gc_*`` fields are used as given.
- ``theory``: threshold, stall base, and degraded ratio are derived by
  :func:`frontier.kv_cache_transfer.ssd_gc_theory.derive_theory_parameters`
  from capacity, theoretical peak bandwidth, and ``gc_theory_*``
  assumptions; audit fields are reported in ``make_stats()``.

Service models
--------------
- ``degraded_bandwidth`` (default): while busy, I/O is served at reduced
  bandwidth (``duration / r``) instead of being queued.
- ``full_block``: while busy, I/O is queued (loads first under
  ``reads_first``) and released FIFO/priority order at GC end with
  ``end = max(emit_at, gc_end) + duration``.

Determinism
-----------
The per-domain RNG is seeded at construction (``gc_random_seed`` or a fixed
default 42, plus ``domain_id``). Stall values are sampled synchronously at
fire time, so the RNG consumption order equals the deterministic DES write
order. Fire count/timing is seed-independent for ``write_volume``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from frontier.config.multi_level_cache_config import (
    AnalyticalMultiLevelCacheConfig,
)
from frontier.kv_cache_transfer.ssd_gc_theory import (
    SsdGcTheoryParams,
    derive_theory_parameters,
)

_PRIORITY_READ = 0
_PRIORITY_WRITE = 1


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return float(
        sorted_values[lo] * (1.0 - (pos - lo))
        + sorted_values[hi] * (pos - lo)
    )


@dataclass
class GcPass:
    """A single in-flight GC pass (start/end pair snapshot)."""

    start_time: float
    end_time: float
    stall_ms: float
    io_queue_depth_at_start: int
    write_counter_at_fire: int
    chained: bool = False
    usage_at_fire: Optional[float] = None


@dataclass
class _QueuedIo:
    """A transport deferred to the GC-end release (full_block policy)."""

    priority: int
    seq: int
    direction: str
    emit_at: float
    duration_ms: float
    build_end: Callable[[float], Optional[object]]


class SsdGcState:
    """GC trigger/stall/service state machine for one cache domain."""

    def __init__(
        self,
        config: AnalyticalMultiLevelCacheConfig,
        *,
        capacity_bytes: int,
        domain_id: int = 0,
        usage_fn: Optional[Callable[[], float]] = None,
        enable_gc_override: Optional[bool] = None,
    ) -> None:
        self._config = config
        self._capacity_bytes = max(int(capacity_bytes), 0)
        self._domain_id = int(domain_id)
        self._enable = bool(
            config.enable_ssd_gc
            if enable_gc_override is None
            else enable_gc_override
        )
        self._trigger_mode = str(config.gc_trigger_mode)
        self._policy = str(config.gc_service_policy)
        self._priority_policy = str(config.gc_priority_policy)
        self._degraded_ratio = float(config.gc_degraded_bandwidth_ratio)
        self._stall_mode = str(config.gc_stall_mode)
        self._extreme_stall_ms = float(config.gc_extreme_stall_ms)
        self._extreme_probability = float(config.gc_extreme_probability)
        self._parameter_source = str(config.gc_parameter_source)
        self._theory: Optional[SsdGcTheoryParams] = None
        if self._parameter_source == "theory":
            self._theory = derive_theory_parameters(
                config, self._capacity_bytes
            )
            self._threshold_bytes = self._theory.trigger_threshold_bytes
            self._degraded_ratio = self._theory.degraded_ratio
        else:
            self._threshold_bytes = self._derive_threshold_bytes()
        self._occupancy_high = float(config.gc_occupancy_high_watermark)
        self._occupancy_low = float(config.gc_occupancy_low_watermark)
        if self._trigger_mode == "occupancy" and self._theory is None:
            # Explicit occupancy: the per-pass reclaim budget is the
            # high-low watermark gap (same conservation as theory mode).
            self._threshold_bytes = max(
                int(
                    (self._occupancy_high - self._occupancy_low)
                    * self._capacity_bytes
                ),
                1,
            )
        self._usage_fn = usage_fn
        self._occupancy_armed = True
        self._occupancy_usage_max = 0.0

        seed_base = (
            int(config.gc_random_seed)
            if config.gc_random_seed is not None
            else 42
        )
        self._rng = np.random.default_rng(seed_base + self._domain_id)

        self._write_counter = 0
        self._gc_counter_at_last_fire = 0
        self._gc_busy = False
        self._gc_free_at = float("-inf")
        self._io_queue: Deque[_QueuedIo] = deque()
        self._seq = 0
        self._consecutive_count = 0
        self._extreme_io_count = 0
        self._extreme_total_ms = 0.0
        interval = max(float(config.gc_interval_sec), 0.0)
        self._next_periodic_time = (
            float(config.gc_phase_offset) * interval
            if self._trigger_mode == "periodic"
            else float("inf")
        )

        # Statistics (aggregated in make_stats()).
        self._gc_count = 0
        self._gc_stalls_ms: List[float] = []
        self._queue_depth_peak = 0
        self._blocked_load_count = 0
        self._blocked_store_count = 0
        self._extra_load_ms = 0.0
        self._extra_store_ms = 0.0

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------

    def _derive_threshold_bytes(self) -> int:
        if self._config.gc_trigger_write_gb > 0:
            return int(self._config.gc_trigger_write_gb * (1024**3))
        if self._capacity_bytes <= 0:
            return 1 << 62
        op_ratio = float(self._config.overprovisioning_ratio)
        if op_ratio <= 0:
            return 1 << 62
        u = 1.0 - op_ratio
        wa = float(self._config.write_amplification)
        if wa <= 0:
            wa = 1.0 / max(u, 1e-6)
        return max(int(self._capacity_bytes * op_ratio * wa), 1)

    def _effective_duration_ms(self, duration_ms: float) -> float:
        """Duration of a transfer served under the active GC policy."""
        if self._policy == "full_block" or self._degraded_ratio <= 0:
            return float(duration_ms)
        return float(duration_ms) / self._degraded_ratio

    def _sample_stall_ms(self) -> float:
        """Draw one GC stall (ms) synchronously at fire time."""
        if self._stall_mode == "mixture":
            # Normal passes use the fixed overhead as the short component.
            # The capacity-derived copy base is not meaningful for the
            # per-I/O extreme model at realistic SSD-pool capacities (it
            # would produce multi-million-second passes), so it is not used.
            return float(self._config.gc_fixed_overhead_ms)
        if self._stall_mode == "lognormal":
            mu = (
                self._theory.lognormal_mu
                if self._theory is not None
                else self._config.gc_lognormal_mu
            )
            return float(
                self._rng.lognormal(
                    mu,
                    self._config.gc_lognormal_sigma,
                )
            )
        if self._theory is not None:
            base_ms = self._theory.stall_base_ms
            jitter = float(
                self._rng.lognormal(0.0, self._config.gc_lognormal_sigma)
            )
            return base_ms * jitter
        # structured_jitter: base derived from valid bytes / copy bandwidth,
        # multiplied by a lognormal jitter centered at 1 (median).
        u = 1.0 - float(self._config.overprovisioning_ratio)
        valid_ratio = (
            float(self._config.gc_valid_ratio)
            if self._config.gc_valid_ratio > 0
            else max(1.0 - u, 0.0)
        )
        valid_bytes = float(self._capacity_bytes) * valid_ratio
        copy_bps = float(self._config.gc_copy_bandwidth_gbps) * 1e9
        base_ms = float(self._config.gc_fixed_overhead_ms)
        if copy_bps > 0:
            base_ms += valid_bytes / copy_bps * 1e3
        jitter = float(
            self._rng.lognormal(0.0, self._config.gc_lognormal_sigma)
        )
        return base_ms * jitter

    def _sample_extreme_stall_ms(self, direction: str) -> float:
        """Per-I/O extreme (long-tail) stall for mixture mode (loads only).

        With probability ``gc_extreme_probability``, a single load I/O is
        served with an additional total stall of ``gc_extreme_stall_ms``
        (SSD p99.95 long-tail semantics). GC pass frequency stays controlled
        by the trigger mode; the two mechanisms are independent.
        """
        if (
            not self._enable
            or self._stall_mode != "mixture"
            or direction != "read"
        ):
            return 0.0
        if self._rng.random() >= self._extreme_probability:
            return 0.0
        self._extreme_io_count += 1
        self._extreme_total_ms += self._extreme_stall_ms
        return self._extreme_stall_ms

    def _probe_usage(self) -> Optional[float]:
        """Current cache-domain SSD occupancy ratio, or None if unavailable."""
        if self._usage_fn is None:
            return None
        try:
            usage = float(self._usage_fn())
        except Exception:
            return None
        return max(min(usage, 1.0), 0.0)

    def _expected_gc_count(self) -> Optional[int]:
        """Theory-audit expected pass count for the observed write volume."""
        if self._trigger_mode == "write_volume":
            if self._threshold_bytes <= 0:
                return 0
            return self._write_counter // self._threshold_bytes
        if self._trigger_mode == "occupancy":
            if self._occupancy_usage_max < self._occupancy_high:
                return 0
            if self._threshold_bytes <= 0:
                return 1
            return 1 + self._write_counter // self._threshold_bytes
        return None

    def _no_trigger_reason(self) -> Optional[str]:
        if self._gc_count > 0:
            return None
        if not self._enable:
            return "disabled"
        if self._trigger_mode == "off":
            return "trigger_mode_off"
        if self._trigger_mode == "write_volume":
            return "store_volume_below_threshold"
        if self._trigger_mode == "occupancy":
            if self._usage_fn is None:
                return "occupancy_tracking_unavailable"
            return "occupancy_below_high_watermark"
        if self._trigger_mode == "periodic":
            return "simulation_ended_before_first_interval"
        return None

    # ------------------------------------------------------------------
    # Public state
    # ------------------------------------------------------------------

    @property
    def enable_gc(self) -> bool:
        return self._enable

    @property
    def is_busy(self) -> bool:
        return self._gc_busy

    @property
    def gc_free_at(self) -> float:
        """Simulation time at which the current GC pass ends (or -inf)."""
        return float(self._gc_free_at)

    @property
    def domain_id(self) -> int:
        return self._domain_id

    @property
    def gc_write_counter(self) -> int:
        return self._write_counter

    @property
    def gc_threshold_bytes(self) -> int:
        return self._threshold_bytes

    @property
    def io_queue_depth(self) -> int:
        return len(self._io_queue)

    @property
    def gc_stalls_ms(self) -> List[float]:
        return list(self._gc_stalls_ms)

    @property
    def trigger_mode(self) -> str:
        return self._trigger_mode

    @property
    def service_policy(self) -> str:
        return self._policy

    @property
    def priority_policy(self) -> str:
        return self._priority_policy

    @property
    def stall_mode(self) -> str:
        return self._stall_mode

    @property
    def extreme_stall_ms(self) -> float:
        return float(self._extreme_stall_ms)

    @property
    def extreme_probability(self) -> float:
        return float(self._extreme_probability)

    @property
    def degraded_ratio(self) -> float:
        return self._degraded_ratio

    @property
    def parameter_source(self) -> str:
        return self._parameter_source

    @property
    def theory_params(self) -> Optional[SsdGcTheoryParams]:
        return self._theory

    @property
    def occupancy_high_watermark(self) -> float:
        return self._occupancy_high

    @property
    def occupancy_low_watermark(self) -> float:
        return self._occupancy_low

    # ------------------------------------------------------------------
    # I/O planning
    # ------------------------------------------------------------------

    def plan_io(
        self,
        *,
        direction: str,
        emit_at: float,
        duration_ms: float,
        build_end: Callable[[float], Optional[object]],
    ) -> Tuple[bool, Optional[float], float, Optional[GcPass]]:
        """Plan one transport's End against the GC state.

        Returns ``(queued, end_time, gc_wait_ms, fired_pass)``:
        - idle (or GC disabled): ``(False, emit_at + duration, 0.0)``;
          ``fired_pass`` is non-None when this arrival triggered a periodic GC
          pass (the caller must emit the GC event pair);
        - busy + full_block: ``(True, None, 0.0)`` -- the caller emits no End;
          the ``build_end`` closure is released by :meth:`on_gc_end`;
        - busy + degraded_bandwidth:
          ``(False, emit_at + duration/r, wait_ms, fired_pass)``.

        In ``mixture`` stall mode a per-I/O extreme stall is sampled for
        load directions before the service policy is applied; when it hits,
        ``gc_extreme_stall_ms`` is added to the served duration and reported
        as GC wait.
        """
        base = float(duration_ms)
        extreme_ms = self._sample_extreme_stall_ms(direction)
        service_ms = base + extreme_ms
        fired = None
        if self._enable and not self._gc_busy:
            fired = self._maybe_fire_gc(float(emit_at), chained=False)
        if not self._enable or not self._gc_busy:
            gc_wait_ms = extreme_ms
            if extreme_ms > 0:
                if direction == "read":
                    self._blocked_load_count += 1
                    self._extra_load_ms += extreme_ms
                else:
                    self._blocked_store_count += 1
                    self._extra_store_ms += extreme_ms
            return False, float(emit_at) + service_ms * 1e-3, gc_wait_ms, fired

        if self._policy == "full_block":
            if self._priority_policy == "reads_first":
                priority = (
                    _PRIORITY_READ if direction == "read" else _PRIORITY_WRITE
                )
            else:
                priority = _PRIORITY_WRITE
            self._seq += 1
            self._io_queue.append(
                _QueuedIo(
                    priority=priority,
                    seq=self._seq,
                    direction=direction,
                    emit_at=float(emit_at),
                    duration_ms=service_ms,
                    build_end=build_end,
                )
            )
            self._queue_depth_peak = max(
                self._queue_depth_peak, len(self._io_queue)
            )
            if direction == "read":
                self._blocked_load_count += 1
                if extreme_ms > 0:
                    self._extra_load_ms += extreme_ms
            else:
                self._blocked_store_count += 1
            return True, None, 0.0, fired

        effective = self._effective_duration_ms(service_ms)
        end_time = float(emit_at) + effective * 1e-3
        gc_wait_ms = max(effective - base, 0.0)
        if gc_wait_ms > 0:
            if direction == "read":
                self._blocked_load_count += 1
                self._extra_load_ms += gc_wait_ms
            else:
                self._blocked_store_count += 1
                self._extra_store_ms += gc_wait_ms
        return False, end_time, gc_wait_ms, fired

    # ------------------------------------------------------------------
    # GC trigger / lifecycle
    # ------------------------------------------------------------------

    def on_ssd_write_completed(
        self, now: float, write_bytes: int
    ) -> Optional[GcPass]:
        """Accrue a completed SSD store and return a fired pass (or None)."""
        if not self._enable:
            return None
        if write_bytes > 0:
            self._write_counter += int(write_bytes)
        return self._maybe_fire_gc(float(now), chained=False)

    def _maybe_fire_gc(self, now: float, *, chained: bool) -> Optional[GcPass]:
        if not self._enable or self._gc_busy:
            return None
        usage_at_fire: Optional[float] = None
        if self._trigger_mode == "periodic":
            if now < self._next_periodic_time:
                return None
        elif self._trigger_mode == "write_volume":
            if (
                self._write_counter - self._gc_counter_at_last_fire
            ) < self._threshold_bytes:
                return None
        elif self._trigger_mode == "occupancy":
            usage_at_fire = self._probe_usage()
            if usage_at_fire is None:
                return None
            self._occupancy_usage_max = max(
                self._occupancy_usage_max, usage_at_fire
            )
            if (
                self._write_counter - self._gc_counter_at_last_fire
            ) >= self._threshold_bytes:
                self._occupancy_armed = True
            if (
                usage_at_fire < self._occupancy_high
                or not self._occupancy_armed
            ):
                return None
        else:
            return None
        if (
            self._config.gc_max_consecutive_passes > 0
            and self._consecutive_count
            >= self._config.gc_max_consecutive_passes
        ):
            return None

        self._gc_counter_at_last_fire = self._write_counter
        stall_ms = self._sample_stall_ms()
        stall_sec = stall_ms * 1e-3
        self._gc_busy = True
        self._gc_free_at = float(now) + stall_sec
        self._consecutive_count += 1
        self._gc_count += 1
        self._gc_stalls_ms.append(stall_ms)
        if self._trigger_mode == "occupancy":
            self._occupancy_armed = False
        if usage_at_fire is None and self._usage_fn is not None:
            usage_at_fire = self._probe_usage()
        if self._trigger_mode == "periodic":
            interval = max(float(self._config.gc_interval_sec), 0.0)
            phase = (
                float(self._config.gc_phase_offset) * interval
                if interval > 0
                else 0.0
            )
            # Align to the phase grid so periodic passes land on the same
            # simulated times regardless of which write triggered the check.
            k = math.floor((float(now) - phase) / interval) + 1
            self._next_periodic_time = phase + k * interval
        return GcPass(
            start_time=float(now),
            end_time=self._gc_free_at,
            stall_ms=stall_ms,
            io_queue_depth_at_start=len(self._io_queue),
            write_counter_at_fire=self._write_counter,
            chained=bool(chained),
            usage_at_fire=usage_at_fire,
        )

    def on_gc_end(
        self, now: float
    ) -> Tuple[List[object], Optional[GcPass]]:
        """Release the queue, flip idle, and probe a chained pass.

        Returns ``(released_end_events, chained_pass_or_None)``. Ordering is
        deterministic: queue entries are released by ``(priority, seq)``; the
        chained probe runs only on writes accrued during the finished window
        (threshold slide) so the cumulative counter can never loop forever.
        """
        if not self._enable:
            return [], None
        released: List[object] = []
        floor = float(now)
        ordered = sorted(
            self._io_queue, key=lambda io: (io.priority, io.seq)
        )
        self._io_queue.clear()
        for io in ordered:
            effective = self._effective_duration_ms(io.duration_ms)
            end_time = max(float(io.emit_at), floor) + effective * 1e-3
            extra_ms = max(
                (end_time - float(io.emit_at)) * 1e3 - io.duration_ms,
                0.0,
            )
            if io.direction == "read":
                self._extra_load_ms += extra_ms
            else:
                self._extra_store_ms += extra_ms
            event = io.build_end(end_time)
            if event is not None:
                released.append(event)
        self._gc_busy = False
        chained = (
            self._maybe_fire_gc(float(now), chained=True)
            if self._trigger_mode in ("write_volume", "occupancy")
            else None
        )
        if chained is None:
            self._consecutive_count = 0
        return released, chained

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def make_stats(self) -> Dict[str, object]:
        stats = {
            "ssd_gc_count": self._gc_count,
            "ssd_gc_stall_total_ms": round(sum(self._gc_stalls_ms), 6),
            "ssd_gc_stall_p50_ms": (
                round(_percentile(self._gc_stalls_ms, 0.5), 6)
                if self._gc_stalls_ms
                else None
            ),
            "ssd_gc_stall_p99_ms": (
                round(_percentile(self._gc_stalls_ms, 0.99), 6)
                if self._gc_stalls_ms
                else None
            ),
            "ssd_io_queue_depth_peak": self._queue_depth_peak,
            "ssd_gc_blocked_load_count": self._blocked_load_count,
            "ssd_gc_blocked_store_count": self._blocked_store_count,
            "ssd_gc_extra_load_ms": round(self._extra_load_ms, 6),
            "ssd_gc_extra_store_ms": round(self._extra_store_ms, 6),
            "ssd_gc_extreme_io_count": self._extreme_io_count,
            "ssd_gc_extreme_total_ms": round(self._extreme_total_ms, 6),
        }
        audit: Dict[str, object] = {
            "gc_parameter_source": self._parameter_source,
            "gc_trigger_mode": self._trigger_mode,
            "gc_service_policy": self._policy,
            "gc_stall_mode": self._stall_mode,
        }
        if self._stall_mode == "mixture":
            audit.update(
                {
                    "gc_extreme_stall_ms": round(self._extreme_stall_ms, 6),
                    "gc_extreme_probability": round(
                        self._extreme_probability, 9
                    ),
                }
            )
        if self._theory is not None:
            audit.update(
                {
                    "theory_fill_ratio": round(
                        self._theory.fill_ratio, 6
                    ),
                    "theory_write_amplification": round(
                        self._theory.write_amplification, 6
                    ),
                    "theory_effective_bandwidth_gbps": round(
                        self._theory.effective_bandwidth_gbps, 6
                    ),
                    "theory_gc_bandwidth_fraction": round(
                        self._theory.gc_bandwidth_fraction, 6
                    ),
                    "theory_copy_bandwidth_gbps": round(
                        self._theory.copy_bandwidth_gbps, 6
                    ),
                    "theory_pass_budget_bytes": int(
                        self._theory.pass_budget_bytes
                    ),
                    "theory_stall_base_ms": round(
                        self._theory.stall_base_ms, 6
                    ),
                    "theory_degraded_ratio": round(
                        self._theory.degraded_ratio, 6
                    ),
                    "theory_threshold_overridden": bool(
                        self._theory.threshold_overridden
                    ),
                }
            )
        final_usage = (
            self._probe_usage() if self._usage_fn is not None else None
        )
        audit.update(
            {
                "gc_threshold_bytes": int(self._threshold_bytes),
                "observed_ssd_store_bytes": int(self._write_counter),
                "expected_gc_count": self._expected_gc_count(),
                "occupancy_usage_max": (
                    round(self._occupancy_usage_max, 6)
                    if self._usage_fn is not None
                    else None
                ),
                "occupancy_usage_final": (
                    round(final_usage, 6)
                    if final_usage is not None
                    else None
                ),
                "no_trigger_reason": self._no_trigger_reason(),
            }
        )
        stats["ssd_gc_audit"] = audit
        return stats


def make_percentile(values: List[float], pct: float) -> Optional[float]:
    """Small public percentile helper (re-export for tests/metrics)."""
    return _percentile(values, pct)
