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
    """Per-replica lower-tier KV cache (CPU + SSD in phase 2).

    Each tier owns independent copies of prefix-cache blocks. Store is
    write-through fan-out (a copy is written to every enabled tier when a
    block is produced); lookup is ordered (GPU handled by KVCacheManager,
    then CPU, then SSD); eviction is per-tier LRU and never moves data
    between tiers. Loads are asynchronous: LOADING states are pinned and
    completed by DES events.
    """

    def __init__(
        self,
        config: "AnalyticalMultiLevelCacheConfig",
        num_cpu_blocks: int,
        bytes_per_block: int,
        num_ssd_blocks: int = 0,
    ) -> None:
        self._config = config
        self._num_cpu_blocks = int(num_cpu_blocks)
        self._num_ssd_blocks = int(num_ssd_blocks)
        self._bytes_per_block = int(bytes_per_block)
        self._records: Dict[Hashable, Dict[KVCacheTier, TierBlockRecord]] = (
            defaultdict(dict)
        )
        self._cpu_lru: "OrderedDict[Hashable, None]" = OrderedDict()
        self._ssd_lru: "OrderedDict[Hashable, None]" = OrderedDict()
        self._num_cpu_used_blocks = 0
        self._num_ssd_used_blocks = 0
        self._cpu_write_pending = 0
        self._ssd_write_pending = 0
        # lookup counts for store_threshold filtering (only used when >= 2)
        self._lookup_counts: Dict[Hashable, int] = {}
        # hashes stored at least once in any tier (write-amplification basis)
        self._unique_hashes: set = set()

        # Statistics
        self.store_count = 0
        self.store_failure_count = 0
        self.evict_count = 0
        self.cpu_evict_count = 0
        self.ssd_evict_count = 0
        self.cpu_lookup_count = 0
        self.cpu_hit_count = 0
        self.ssd_lookup_count = 0
        self.ssd_hit_count = 0

    # ------------------------------------------------------------------
    # Capacity helpers
    # ------------------------------------------------------------------

    def is_tier_enabled(self, tier: KVCacheTier) -> bool:
        if tier == KVCacheTier.CPU:
            return self._num_cpu_blocks > 0
        if tier == KVCacheTier.SSD:
            return self._num_ssd_blocks > 0
        return False

    @property
    def enabled(self) -> bool:
        return self.is_tier_enabled(KVCacheTier.CPU) or self.is_tier_enabled(
            KVCacheTier.SSD
        )

    def num_blocks(self, tier: KVCacheTier) -> int:
        if tier == KVCacheTier.CPU:
            return self._num_cpu_blocks
        if tier == KVCacheTier.SSD:
            return self._num_ssd_blocks
        return 0

    def num_used_blocks(self, tier: KVCacheTier) -> int:
        if tier == KVCacheTier.CPU:
            return self._num_cpu_used_blocks
        if tier == KVCacheTier.SSD:
            return self._num_ssd_used_blocks
        return 0

    def num_free_blocks(self, tier: KVCacheTier) -> int:
        return self.num_blocks(tier) - self.num_used_blocks(tier)

    def usage(self, tier: KVCacheTier) -> float:
        if self.num_blocks(tier) <= 0:
            return 0.0
        return self.num_used_blocks(tier) / self.num_blocks(tier)

    @property
    def bytes_per_block(self) -> int:
        return self._bytes_per_block

    # Backward-compatible CPU-only helpers (phase 1 API)
    @property
    def num_cpu_blocks(self) -> int:
        return self.num_blocks(KVCacheTier.CPU)

    @property
    def num_cpu_used_blocks(self) -> int:
        return self.num_used_blocks(KVCacheTier.CPU)

    @property
    def num_cpu_free_blocks(self) -> int:
        return self.num_free_blocks(KVCacheTier.CPU)

    @property
    def cpu_usage(self) -> float:
        return self.usage(KVCacheTier.CPU)

    def _lru(self, tier: KVCacheTier) -> "OrderedDict[Hashable, None]":
        if tier == KVCacheTier.CPU:
            return self._cpu_lru
        if tier == KVCacheTier.SSD:
            return self._ssd_lru
        raise ValueError(f"Unsupported LRU tier: {tier}")

    def _record(self, block_hash: Hashable, tier: KVCacheTier) -> Optional[TierBlockRecord]:
        return self._records.get(block_hash, {}).get(tier)

    # ------------------------------------------------------------------
    # Lookup (read path, ordered CPU -> SSD)
    # ------------------------------------------------------------------

    def lookup(self, block_hash: Hashable) -> TierLookupResult:
        """Check lower-tier copies in order (CPU then SSD)."""
        if not self.enabled:
            return TierLookupResult.MISS
        cpu_result = self.lookup_tier(block_hash, KVCacheTier.CPU)
        if cpu_result != TierLookupResult.MISS:
            return cpu_result
        return self.lookup_tier(block_hash, KVCacheTier.SSD)

    def lookup_tier(
        self, block_hash: Hashable, tier: KVCacheTier
    ) -> TierLookupResult:
        """Check a single tier for ``block_hash``."""
        if not self.is_tier_enabled(tier):
            return TierLookupResult.MISS
        if self._config.store_threshold >= 2:
            self._lookup_counts[block_hash] = (
                self._lookup_counts.get(block_hash, 0) + 1
            )
        if tier == KVCacheTier.CPU:
            self.cpu_lookup_count += 1
        else:
            self.ssd_lookup_count += 1
        record = self._record(block_hash, tier)
        if record is None:
            return TierLookupResult.MISS
        if record.state == TierBlockState.READY:
            if tier == KVCacheTier.CPU:
                self.cpu_hit_count += 1
            else:
                self.ssd_hit_count += 1
            self.touch([block_hash], tier)
            return TierLookupResult.HIT
        return TierLookupResult.HIT_PENDING

    def touch(self, hashes: List[Hashable], tier: KVCacheTier) -> None:
        """Mark copies in ``tier`` as recently used (LRU refresh)."""
        lru = self._lru(tier)
        for block_hash in hashes:
            record = self._record(block_hash, tier)
            if record is None:
                continue
            record.last_access = 1.0
            if record.state == TierBlockState.READY:
                lru.pop(block_hash, None)
                lru[block_hash] = None

    # ------------------------------------------------------------------
    # Store path (write-through fan-out per tier)
    # ------------------------------------------------------------------

    def begin_store(
        self,
        hashes: List[Hashable],
        tier: KVCacheTier = KVCacheTier.CPU,
    ) -> List[Hashable]:
        """Reserve ``tier`` slots for ``hashes`` and mark them WRITING.

        Deduplicates hashes already READY/WRITING in that tier, applies
        store_threshold filtering, and evicts LRU blocks when full. Returns
        the hashes admitted for storing.
        """
        if not self.is_tier_enabled(tier):
            return []
        to_store: List[Hashable] = []
        for block_hash in hashes:
            record = self._record(block_hash, tier)
            if record is not None and record.state in (
                TierBlockState.READY,
                TierBlockState.WRITING,
            ):
                continue
            if (
                self._config.store_threshold >= 2
                and self._lookup_counts.get(block_hash, 0)
                < self._config.store_threshold
            ):
                continue
            if self.num_used_blocks(tier) >= self.num_blocks(tier):
                if not self._evict_lru_block(tier):
                    self.store_failure_count += 1
                    continue
            if not self._records.get(block_hash):
                self._unique_hashes.add(block_hash)
            self._records[block_hash][tier] = TierBlockRecord(
                block_hash=block_hash,
                tier=tier,
                state=TierBlockState.WRITING,
                ref_cnt=1,
                last_access=0.0,
                size_bytes=self._bytes_per_block,
            )
            if tier == KVCacheTier.CPU:
                self._num_cpu_used_blocks += 1
                self._cpu_write_pending += 1
            else:
                self._num_ssd_used_blocks += 1
                self._ssd_write_pending += 1
            to_store.append(block_hash)
        return to_store

    def complete_store(
        self,
        hashes: List[Hashable],
        tier: KVCacheTier = KVCacheTier.CPU,
        success: bool = True,
    ) -> None:
        """Mark WRITING copies in ``tier`` as READY (or roll back)."""
        for block_hash in hashes:
            record = self._record(block_hash, tier)
            if record is None or record.state != TierBlockState.WRITING:
                continue
            if tier == KVCacheTier.CPU:
                self._cpu_write_pending -= 1
            else:
                self._ssd_write_pending -= 1
            if success:
                record.state = TierBlockState.READY
                record.ref_cnt = 0
                self._lru(tier)[block_hash] = None
                self.store_count += 1
            else:
                del self._records[block_hash][tier]
                self._maybe_cleanup_hash(block_hash)
                if tier == KVCacheTier.CPU:
                    self._num_cpu_used_blocks -= 1
                else:
                    self._num_ssd_used_blocks -= 1

    # ------------------------------------------------------------------
    # Load path (async, event-driven)
    # ------------------------------------------------------------------

    def begin_cpu_load(self, hashes: List[Hashable]) -> List[Hashable]:
        """Mark CPU READY copies as LOADING (pinned during CPU->GPU load)."""
        loaded: List[Hashable] = []
        for block_hash in hashes:
            record = self._record(block_hash, KVCacheTier.CPU)
            if record is None or record.state != TierBlockState.READY:
                continue
            record.state = TierBlockState.LOADING
            record.ref_cnt = 1
            self._cpu_lru.pop(block_hash, None)
            loaded.append(block_hash)
        return loaded

    def begin_ssd_load(self, hashes: List[Hashable]) -> List[Hashable]:
        """Mark SSD READY copies as LOADING (pinned during SSD->CPU read)."""
        loaded: List[Hashable] = []
        for block_hash in hashes:
            record = self._record(block_hash, KVCacheTier.SSD)
            if record is None or record.state != TierBlockState.READY:
                continue
            record.state = TierBlockState.LOADING
            record.ref_cnt = 1
            self._ssd_lru.pop(block_hash, None)
            loaded.append(block_hash)
        return loaded

    def on_ssd_to_cpu_complete(
        self, hashes: List[Hashable]
    ) -> tuple[List[Hashable], List[Hashable]]:
        """SSD->CPU segment finished.

        SSD copies return to READY (copy retained). Each hash also gets a CPU
        promotion copy (WRITING -> READY); if the CPU tier has no room and
        nothing is evictable, the hash is reported as failed.

        Returns ``(ok_hashes, failed_hashes)``.
        """
        ok: List[Hashable] = []
        failed: List[Hashable] = []
        for block_hash in hashes:
            ssd_record = self._record(block_hash, KVCacheTier.SSD)
            if ssd_record is not None and ssd_record.state == TierBlockState.LOADING:
                ssd_record.state = TierBlockState.READY
                ssd_record.ref_cnt = 0
                self._ssd_lru[block_hash] = None

            cpu_record = self._record(block_hash, KVCacheTier.CPU)
            if cpu_record is not None and cpu_record.state in (
                TierBlockState.READY,
                TierBlockState.WRITING,
            ):
                ok.append(block_hash)
                continue
            if self._num_cpu_used_blocks >= self._num_cpu_blocks:
                if not self._evict_lru_block(KVCacheTier.CPU):
                    failed.append(block_hash)
                    continue
            self._records[block_hash][KVCacheTier.CPU] = TierBlockRecord(
                block_hash=block_hash,
                tier=KVCacheTier.CPU,
                state=TierBlockState.READY,
                ref_cnt=0,
                last_access=1.0,
                size_bytes=self._bytes_per_block,
            )
            self._num_cpu_used_blocks += 1
            self._cpu_lru[block_hash] = None
            ok.append(block_hash)
        return ok, failed

    def on_cpu_load_complete(
        self, hashes: List[Hashable], success: bool = True
    ) -> None:
        """CPU->GPU segment finished; CPU copies stay resident."""
        for block_hash in hashes:
            record = self._record(block_hash, KVCacheTier.CPU)
            if record is None or record.state != TierBlockState.LOADING:
                continue
            record.state = TierBlockState.READY
            record.ref_cnt = 0
            self._cpu_lru[block_hash] = None

    def on_ssd_load_failed(self, hashes: List[Hashable]) -> None:
        """Roll back SSD LOADING copies to READY on failure."""
        for block_hash in hashes:
            record = self._record(block_hash, KVCacheTier.SSD)
            if record is None or record.state != TierBlockState.LOADING:
                continue
            record.state = TierBlockState.READY
            record.ref_cnt = 0
            self._ssd_lru[block_hash] = None

    # ------------------------------------------------------------------
    # Eviction (per-tier independent)
    # ------------------------------------------------------------------

    def _evict_lru_block(self, tier: KVCacheTier) -> bool:
        lru = self._lru(tier)
        for block_hash in list(lru.keys()):
            record = self._record(block_hash, tier)
            if record is None or record.state != TierBlockState.READY:
                continue
            if record.ref_cnt > 0:
                continue
            del lru[block_hash]
            del self._records[block_hash][tier]
            self._maybe_cleanup_hash(block_hash)
            if tier == KVCacheTier.CPU:
                self._num_cpu_used_blocks -= 1
                self.cpu_evict_count += 1
            else:
                self._num_ssd_used_blocks -= 1
                self.ssd_evict_count += 1
            self.evict_count += 1
            return True
        return False

    def _maybe_cleanup_hash(self, block_hash: Hashable) -> None:
        if not self._records[block_hash]:
            del self._records[block_hash]

    @property
    def unique_blocks(self) -> int:
        return len(self._unique_hashes)

    @property
    def unique_bytes(self) -> int:
        return self.unique_blocks * self._bytes_per_block

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def make_stats(self) -> Dict[str, object]:
        return {
            "cpu_capacity_blocks": self._num_cpu_blocks,
            "cpu_used_blocks": self._num_cpu_used_blocks,
            "cpu_write_pending": self._cpu_write_pending,
            "ssd_capacity_blocks": self._num_ssd_blocks,
            "ssd_used_blocks": self._num_ssd_used_blocks,
            "ssd_write_pending": self._ssd_write_pending,
            "store_count": self.store_count,
            "store_failure_count": self.store_failure_count,
            "evict_count": self.evict_count,
            "cpu_evict_count": self.cpu_evict_count,
            "ssd_evict_count": self.ssd_evict_count,
            "cpu_lookup_count": self.cpu_lookup_count,
            "cpu_hit_count": self.cpu_hit_count,
            "ssd_lookup_count": self.ssd_lookup_count,
            "ssd_hit_count": self.ssd_hit_count,
            "unique_blocks": self.unique_blocks,
            "unique_bytes": self.unique_bytes,
        }
