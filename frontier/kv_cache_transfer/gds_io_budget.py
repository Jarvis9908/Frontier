from __future__ import annotations

from typing import Dict


class GdsIoBudget:
    """Per-domain in-flight byte budget for GDS transfers.

    GPUDirect Storage requires a registered GPU memory pool
    (``gds_buffer_pool_mb``). This budget caps the total bytes of GDS
    transfers currently in flight: a transfer larger than the pool is
    already chunked serially by :class:`AnalyticalTierTransferPredictor`,
    so a transfer only reserves ``min(size, pool)`` bytes and is admitted
    while that amount fits. When the pool is exhausted, the scheduler
    defers issuance and retries on the next schedule event.

    The budget is orthogonal to :class:`TransferBandwidthLedger`: the
    ledger divides link bandwidth among admitted transfers, while this
    budget gates admission itself.
    """

    def __init__(self, pool_bytes: int) -> None:
        self._pool_bytes = max(int(pool_bytes), 1)
        self._in_flight_bytes = 0
        self._peak_usage_bytes = 0
        self._queued_attempts = 0
        self._admitted_transfers = 0

    @property
    def pool_bytes(self) -> int:
        return self._pool_bytes

    @property
    def in_flight_bytes(self) -> int:
        return self._in_flight_bytes

    @property
    def peak_usage_bytes(self) -> int:
        return self._peak_usage_bytes

    @property
    def queued_attempts(self) -> int:
        return self._queued_attempts

    @property
    def admitted_transfers(self) -> int:
        return self._admitted_transfers

    def _reservation_bytes(self, size_bytes: int) -> int:
        """Bytes reserved in the pool for a transfer of ``size_bytes``."""
        return max(min(int(size_bytes), self._pool_bytes), 0)

    def try_reserve(self, size_bytes: int) -> bool:
        """Admit a transfer if its pool reservation fits; otherwise count
        a queued attempt and return False."""
        reservation = self._reservation_bytes(size_bytes)
        if self._in_flight_bytes + reservation > self._pool_bytes:
            self._queued_attempts += 1
            return False
        self._in_flight_bytes += reservation
        self._admitted_transfers += 1
        if self._in_flight_bytes > self._peak_usage_bytes:
            self._peak_usage_bytes = self._in_flight_bytes
        return True

    def release(self, size_bytes: int) -> None:
        """Release the pool reservation of a completed transfer."""
        reservation = self._reservation_bytes(size_bytes)
        self._in_flight_bytes = max(
            self._in_flight_bytes - reservation, 0
        )

    def make_stats(self) -> Dict[str, object]:
        return {
            "pool_bytes": self._pool_bytes,
            "in_flight_bytes": self._in_flight_bytes,
            "peak_usage_bytes": self._peak_usage_bytes,
            "peak_usage_mb": round(self._peak_usage_bytes / (1024 * 1024), 6),
            "queued_attempts": self._queued_attempts,
            "admitted_transfers": self._admitted_transfers,
        }
