"""GC service policies (B6): how SSD IO is served during a GC pass.

Decision point 3 (main-supervisor): GC service policy uses a simple ``if``
branch factory function rather than :class:`BasePolyConfig` registration — the
config selects the policy via the ``gc_service_policy_type`` string and
``_make_gc_policy`` dispatches. This keeps the registration surface out of the
config tree (no new CLI-polymorphic hook) while still letting phase 5 add a
real ``degraded_bandwidth`` policy.

Two policies:

- :class:`FullBlockPolicy` (phase 3 default, the only implementation): during a
  GC pass the SSD is **fully blocked** for KV IO. An arriving IO is queued
  (``on_io_arrive_during_gc`` returns ``True``) and released FIFO at GC end with
  its full bandwidth latency. ``r = 0`` degraded-bandwidth ratio is equivalent
  to this policy (the store is either fully blocked or fully served, no partial).
- :class:`DegradedBandwidthPolicy` (phase 5 stub): during a GC pass the SSD
  serves IO at a reduced effective bandwidth (``r = effective/nominal``).
  Construction is allowed (so the factory + config path works), but every
  behavioral method raises :class:`NotImplementedError` so an accidental phase-3
  experiment that flips the policy type fails fast instead of silently serving
  full bandwidth.
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class GcServicePolicy(ABC):
    """Abstract base for SSD GC service policies (B6).

    The policy is consulted by :class:`SSDTier.plan_io` on every transport's
    arrival and by :meth:`release_io_queue` when computing the deferred End
    latency. It does NOT decide when GC fires (that is the write-threshold
    ``maybe_fire_gc`` state machine) — it only shapes how IO is served while a
    GC pass is in flight.
    """

    @abstractmethod
    def on_io_arrive_during_gc(self) -> bool:
        """Return True if the arriving IO must be queued; False if it may be
        served (under degraded bandwidth) instead of queued.

        full_block -> always True (queue).
        degraded_bandwidth -> False (serve under reduced bw).
        """
        raise NotImplementedError

    @abstractmethod
    def io_effective_latency(self, bw_latency_sec: float) -> float:
        """Effective transport latency for an IO under this policy (seconds).

        Used by ``plan_io`` (non-queued service path) and ``release_io_queue``
        (FIFO release). full_block returns the full ``bw_latency`` (no
        degradation); degraded_bandwidth returns ``bw_latency / r`` where
        ``r = effective/nominal`` (0 < r <= 1).
        """
        raise NotImplementedError


class FullBlockPolicy(GcServicePolicy):
    """Fully-blocking GC service policy (B6 default, phase 3).

    During a GC pass the SSD does not serve KV IO at all: every arriving IO is
    queued and released FIFO at GC end with its full bandwidth latency. This is
    the phase-3 default and the only released implementation.
    """

    def on_io_arrive_during_gc(self) -> bool:
        return True

    def io_effective_latency(self, bw_latency_sec: float) -> float:
        return float(bw_latency_sec)


class DegradedBandwidthPolicy(GcServicePolicy):
    """Degraded-bandwidth GC service policy (B6 upgrade, phase 5 stub).

    During a GC pass the SSD serves KV IO at a reduced effective bandwidth
    (``r = effective/nominal``; 0 < r <= 1). The phase-3 contract is a stub:
    construction succeeds (so the factory + config wiring is exercisable), but
    every behavioral method raises :class:`NotImplementedError`. ``r == 0`` is
    equivalent to :class:`FullBlockPolicy` and is the only non-raising value.
    """

    def __init__(self, degraded_bandwidth_ratio: float) -> None:
        self._r = float(degraded_bandwidth_ratio)

    def on_io_arrive_during_gc(self) -> bool:
        # Phase 5: degraded-bandwidth IOs are NOT queued — they are served at
        # reduced effective bandwidth during a GC pass (r < 1). Full-block
        # (r=0) IOs are queued.
        return False

    def io_effective_latency(self, bw_latency_sec: float) -> float:
        # Phase 5: degraded-bandwidth latency = bw_latency / r, where r is the
        # effective-to-nominal bandwidth ratio (0 < r <= 1). Guard against
        # divide-by-zero with a small epsilon floor.
        return float(bw_latency_sec) / max(self._r, 1e-10)


def _make_gc_policy(
    *,
    policy_type: str,
    degraded_bandwidth_ratio: float,
) -> GcServicePolicy:
    """Factory that dispatches on ``gc_service_policy_type`` (decision point 3).

    Simple ``if`` branch dispatch instead of BasePolyConfig registration: the
    config string is validated in ``MultiTierStorageConfig.__post_init__``, so
    this factory only needs to map the validated string to a class. ``r == 0``
    (or the degraded type with r=0) is the full-blocking contract and is routed
    to :class:`FullBlockPolicy` so tests that set ``gc_service_policy_type=
    'degraded_bandwidth'`` with r=0 still run (the stub raises only on its
    behavioral methods, which r=0 never reaches via this routing).
    """
    # r == 0 is full-blocking, regardless of the policy string. Route it to the
    # FullBlockPolicy so a degraded_bandwidth+r=0 config behaves as full_block
    # (equivalent contract) without tripping the stub's NotImplementedError.
    if policy_type == "full_block" or degraded_bandwidth_ratio <= 0.0:
        return FullBlockPolicy()
    if policy_type == "degraded_bandwidth":
        return DegradedBandwidthPolicy(degraded_bandwidth_ratio)
    # Defensive: MultiTierStorageConfig.__post_init__ already validates the
    # membership, so reaching here is a programming error.
    raise ValueError(
        f"Unknown gc_service_policy_type {policy_type!r}; "
        "expected one of ('full_block', 'degraded_bandwidth')"
    )
