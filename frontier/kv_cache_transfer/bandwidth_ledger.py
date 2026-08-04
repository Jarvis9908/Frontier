from __future__ import annotations

from collections import defaultdict
from typing import Dict


# RPS (remote pooled storage) ledger link keys. Server-pool ledgers are
# per storage server; the L1-switch ledger is a single cluster-wide resource.
RPS_READ_LINK = "rps_read"
RPS_WRITE_LINK = "rps_write"
RPS_SWITCH_READ_LINK = "rps_switch_read"
RPS_SWITCH_WRITE_LINK = "rps_switch_write"


class TransferBandwidthLedger:
    """Tracks in-flight transfers per physical link.

    Links:
      - "cpu": GPU <-> CPU (PCIe)
      - "ssd_write": GPU -> SSD
      - "ssd_read": SSD -> CPU
      - "rps_read" / "rps_write": per-server RPS pool
      - "rps_switch_read" / "rps_switch_write": shared L1 switch

    Transfers on the same link share the link's bandwidth: the effective
    bandwidth of a new transfer is ``theoretical * efficiency / concurrency``
    where concurrency is the number of in-flight transfers after admission.
    """

    def __init__(self) -> None:
        self._in_flight: Dict[str, int] = defaultdict(int)
        self._peak: Dict[str, int] = defaultdict(int)

    def begin(self, link: str) -> int:
        """Register a transfer on ``link``; returns concurrency after it."""
        concurrency = self._in_flight[link] + 1
        self._in_flight[link] = concurrency
        if concurrency > self._peak[link]:
            self._peak[link] = concurrency
        return concurrency

    def end(self, link: str) -> None:
        """Release one transfer on ``link``."""
        if self._in_flight.get(link, 0) > 0:
            self._in_flight[link] -= 1

    def concurrency(self, link: str) -> int:
        return int(self._in_flight.get(link, 0))

    def make_stats(self) -> Dict[str, int]:
        return {link: int(peak) for link, peak in sorted(self._peak.items())}
