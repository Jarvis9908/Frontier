from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Dict, Hashable, List, Optional

if TYPE_CHECKING:
    from frontier.config.multi_level_cache_config import (
        AnalyticalMultiLevelCacheConfig,
    )


class KVCacheTier(str, Enum):
    GPU = "gpu"
    CPU = "cpu"
    SSD = "ssd"


class TierBlockState(str, Enum):
    ABSENT = "absent"
    READY = "ready"
    WRITING = "writing"
    LOADING = "loading"


class TierLookupResult(Enum):
    HIT = 1
    MISS = 2
    HIT_PENDING = 3
    RETRY = 4


@dataclass
class TierBlockRecord:
    block_hash: Hashable
    tier: KVCacheTier
    state: TierBlockState = TierBlockState.READY
    ref_cnt: int = 0
    last_access: float = 0.0
    size_bytes: int = 0


class TieredCacheManager:
    """Per-replica lower-tier KV cache (CPU in phase 1, SSD in phase 2).

    Each tier owns independent copies of prefix-cache blocks. Store is
    write-through (a copy is written when a block is produced); lookup is
    ordered (GPU handled by KVCacheManager, then CPU, then SSD); eviction is
    per-tier LRU and never moves data between tiers.
    """

    def __init__(
        self,
        config: "AnalyticalMultiLevelCacheConfig",
        num_cpu_blocks: int,
        bytes_per_block: int,
    ) -> None:
        self._config = config
        self._num_cpu_blocks = int(num_cpu_blocks)
        self._bytes_per_block = int(bytes_per_block)
        self._records: Dict[Hashable, Dict[KVCacheTier, TierBlockRecord]] = (
            defaultdict(dict)
        )
        self._cpu_lru: "OrderedDict[Hashable, None]" = OrderedDict()
        self._num_cpu_used_blocks = 0
        self._cpu_write_pending = 0

        # Statistics
        self.store_count = 0
        self.store_failure_count = 0
        self.evict_count = 0
        self.cpu_lookup_count = 0
        self.cpu_hit_count = 0

    # ------------------------------------------------------------------
    # Capacity helpers
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._num_cpu_blocks > 0

    @property
    def num_cpu_blocks(self) -> int:
        return self._num_cpu_blocks

    @property
    def num_cpu_used_blocks(self) -> int:
        return self._num_cpu_used_blocks

    @property
    def num_cpu_free_blocks(self) -> int:
        return self._num_cpu_blocks - self._num_cpu_used_blocks

    @property
    def bytes_per_block(self) -> int:
        return self._bytes_per_block

    @property
    def cpu_usage(self) -> float:
        if self._num_cpu_blocks <= 0:
            return 0.0
        return self._num_cpu_used_blocks / self._num_cpu_blocks

    # ------------------------------------------------------------------
    # Lookup (read path)
    # ------------------------------------------------------------------

    def lookup(self, block_hash: Hashable) -> TierLookupResult:
        """Check whether a CPU copy of ``block_hash`` is available."""
        if not self.enabled:
            return TierLookupResult.MISS
        record = self._records.get(block_hash, {}).get(KVCacheTier.CPU)
        if record is None:
            return TierLookupResult.MISS
        self.cpu_lookup_count += 1
        if record.state == TierBlockState.READY:
            self.cpu_hit_count += 1
            self.touch([block_hash])
            return TierLookupResult.HIT
        if record.state == TierBlockState.WRITING:
            return TierLookupResult.HIT_PENDING
        return TierLookupResult.RETRY

    def touch(self, hashes: List[Hashable]) -> None:
        """Mark CPU copies as recently used (LRU refresh)."""
        for block_hash in hashes:
            record = self._records.get(block_hash, {}).get(KVCacheTier.CPU)
            if record is None:
                continue
            record.last_access = 1.0
            if record.state == TierBlockState.READY:
                self._cpu_lru.pop(block_hash, None)
                self._cpu_lru[block_hash] = None

    # ------------------------------------------------------------------
    # Store path (write-through fan-out; CPU tier in phase 1)
    # ------------------------------------------------------------------

    def begin_store(self, hashes: List[Hashable]) -> List[Hashable]:
        """Reserve CPU slots for ``hashes`` and mark them WRITING.

        Deduplicates hashes that are already READY or WRITING. Evicts LRU
        READY blocks when the CPU tier is full. Returns the hashes that were
        actually admitted for storing.
        """
        if not self.enabled:
            return []
        to_store: List[Hashable] = []
        for block_hash in hashes:
            record = self._records[block_hash].get(KVCacheTier.CPU)
            if record is not None and record.state in (
                TierBlockState.READY,
                TierBlockState.WRITING,
            ):
                continue
            if self._num_cpu_used_blocks >= self._num_cpu_blocks:
                if not self._evict_lru_cpu_block():
                    self.store_failure_count += 1
                    continue
            self._records[block_hash][KVCacheTier.CPU] = TierBlockRecord(
                block_hash=block_hash,
                tier=KVCacheTier.CPU,
                state=TierBlockState.WRITING,
                ref_cnt=1,
                last_access=0.0,
                size_bytes=self._bytes_per_block,
            )
            self._num_cpu_used_blocks += 1
            self._cpu_write_pending += 1
            to_store.append(block_hash)
        return to_store

    def complete_store(
        self, hashes: List[Hashable], success: bool = True
    ) -> None:
        """Mark WRITING CPU copies as READY (or roll back on failure)."""
        for block_hash in hashes:
            record = self._records[block_hash].get(KVCacheTier.CPU)
            if record is None or record.state != TierBlockState.WRITING:
                continue
            self._cpu_write_pending -= 1
            if success:
                record.state = TierBlockState.READY
                record.ref_cnt = 0
                self._cpu_lru[block_hash] = None
                self.store_count += 1
            else:
                del self._records[block_hash][KVCacheTier.CPU]
                self._maybe_cleanup_hash(block_hash)
                self._num_cpu_used_blocks -= 1

    # ------------------------------------------------------------------
    # Eviction (per-tier independent)
    # ------------------------------------------------------------------

    def _evict_lru_cpu_block(self) -> bool:
        for block_hash in list(self._cpu_lru.keys()):
            record = self._records[block_hash].get(KVCacheTier.CPU)
            if record is None or record.state != TierBlockState.READY:
                continue
            if record.ref_cnt > 0:
                continue
            del self._cpu_lru[block_hash]
            del self._records[block_hash][KVCacheTier.CPU]
            self._maybe_cleanup_hash(block_hash)
            self._num_cpu_used_blocks -= 1
            self.evict_count += 1
            return True
        return False

    def _maybe_cleanup_hash(self, block_hash: Hashable) -> None:
        if not self._records[block_hash]:
            del self._records[block_hash]

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def make_stats(self) -> Dict[str, object]:
        return {
            "cpu_capacity_blocks": self._num_cpu_blocks,
            "cpu_used_blocks": self._num_cpu_used_blocks,
            "cpu_write_pending": self._cpu_write_pending,
            "store_count": self.store_count,
            "store_failure_count": self.store_failure_count,
            "evict_count": self.evict_count,
            "cpu_lookup_count": self.cpu_lookup_count,
            "cpu_hit_count": self.cpu_hit_count,
        }
