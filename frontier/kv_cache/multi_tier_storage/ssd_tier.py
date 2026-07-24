from __future__ import annotations

from collections import OrderedDict
from typing import Hashable, Iterable, List


class SSDTier:
    """Hash-keyed SSD KV store with LRU eviction.

    Phase 1 semantics (design §2 / §3):
    - Capacity is expressed in **GPU blocks**, derived from
      ``ssd_capacity_gb`` / ``bytes_per_gpu_block`` by the owning manager.
    - Keys are the same block hashes the HBM :class:`BlockPool` uses, so a
      below-hit is "hash present on SSD but not currently cached in HBM".
    - ``store_blocks`` / ``load_blocks`` are zero-latency placeholders; phase 2
      attaches transport-latency events to these operations.
    - Eviction is strict LRU on insertion order; ``store_blocks`` of an already
      present hash refreshes its LRU position without growing the store.

    The store never raises on capacity overflow: it evicts the least-recently
    used entries until the new entry fits. ``capacity_blocks == 0`` disables the
    tier (the owning manager gates on that instead of constructing this class).
    """

    def __init__(self, capacity_blocks: int, bytes_per_block: int) -> None:
        if capacity_blocks <= 0:
            raise ValueError(
                f"SSDTier capacity_blocks must be > 0, got {capacity_blocks}"
            )
        if bytes_per_block <= 0:
            raise ValueError(
                f"SSDTier bytes_per_block must be > 0, got {bytes_per_block}"
            )
        self._capacity_blocks = int(capacity_blocks)
        self._bytes_per_block = int(bytes_per_block)
        # OrderedDict preserves insertion / access order; front = LRU.
        # The value is unused; only ordering and membership matter.
        self._store: "OrderedDict[Hashable, None]" = OrderedDict()

    @property
    def capacity_blocks(self) -> int:
        return self._capacity_blocks

    @property
    def bytes_per_block(self) -> int:
        return self._bytes_per_block

    @property
    def capacity_bytes(self) -> int:
        return self._capacity_blocks * self._bytes_per_block

    @property
    def num_stored_blocks(self) -> int:
        return len(self._store)

    def contains(self, block_hash: Hashable) -> bool:
        """Membership check **without** touching LRU order (read-only probe).

        Below-hit admission probes with :meth:`contains` so a failed admission
        (request not yet allocated) does not silently promote the probed hash
        to most-recently-used.
        """
        return block_hash in self._store

    def store_blocks(self, block_hashes: Iterable[Hashable]) -> List[Hashable]:
        """Insert hashes, evicting LRU entries as needed.

        Returns the list of hashes that were **newly inserted** on this call
        (hashes already present are refreshed but not reported). Used by the
        manager to count store fan-out for chunk-increment bookkeeping.
        """
        newly_inserted: List[Hashable] = []
        for h in block_hashes:
            if h in self._store:
                # Refresh LRU position; not a new insertion.
                self._store.move_to_end(h)
                continue
            while len(self._store) >= self._capacity_blocks:
                self._store.popitem(last=False)  # evict LRU (front)
            self._store[h] = None
            newly_inserted.append(h)
        return newly_inserted

    def load_blocks(self, block_hashes: Iterable[Hashable]) -> List[Hashable]:
        """Lookup hashes, **refreshing** LRU order for hits.

        ``load`` models a real SSD read: a successful lookup promotes the entry
        so subsequent eviction spares it. This is distinct from the read-only
        :meth:`contains` probe used during admission.
        """
        found: List[Hashable] = []
        for h in block_hashes:
            if h in self._store:
                self._store.move_to_end(h)
                found.append(h)
        return found

    def reset(self) -> None:
        self._store.clear()

    # ------------------------------------------------------------------
    # GC stall skeleton (K1, phase 3 wiring). Phase 2 keeps enable_gc=False;
    # these accessors are zero/empty so TierLatencyCalculator computes latency
    # directly from bandwidths with no stochastic component. Phase 3 will make
    # query_stall sample the lognormal tail and is_busy/io_queue reflect GC
    # contention; phase 2 never calls them.
    # ------------------------------------------------------------------
    def query_stall(self, size_bytes: int) -> float:
        """GC-induced stall for a transfer of ``size_bytes`` (seconds).

        Phase 2 skeleton: always 0 (``enable_gc=False``). Phase 3 will inject the
        lognormal tail (B4); until then latency is purely bandwidth-bound.
        """
        return 0.0

    def is_busy(self) -> bool:
        """Whether the SSD is currently servicing a GC pass (phase 3).

        Phase 2: always False (no GC). Phase 3 will return True during an
        in-flight GC pass so :meth:`query_stall` can degrade effective bandwidth.
        """
        return False

    @property
    def io_queue_depth(self) -> int:
        """Outstanding IO queue depth (phase 3 contention model).

        Phase 2: always 0 (no queueing modeled; transport is synchronous-blocking
        per request/batch). Phase 3 may populate this for the degraded-bandwidth
        GC service policy (B6).
        """
        return 0
