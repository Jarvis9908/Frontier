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
    RPS = "rps"


# Tiers that hold independent lower-tier copies managed by TieredCacheManager
# (GPU blocks live in the KVCacheManager block pool and are not recorded here).
_LOWER_TIERS = (KVCacheTier.CPU, KVCacheTier.SSD, KVCacheTier.RPS)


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
    # Layerwise-load progress accounting. Legacy whole-block records keep
    # num_layers=1 and layer_progress=num_layers once READY.
    num_layers: int = 1
    layer_progress: int = 0
    cpu_gpu_in_flight: int = 0


class TieredCacheManager:
    """Per-replica lower-tier KV cache (CPU + SSD + RPS).

    Each tier owns independent copies of prefix-cache blocks. Store is
    write-through fan-out (a copy is written to every enabled tier when a
    block is produced); lookup is ordered (GPU handled by KVCacheManager,
    then CPU, then SSD, then RPS); eviction is per-tier LRU and never moves
    data between tiers. Loads are asynchronous: LOADING states are pinned and
    completed by DES events.

    Capacity / LRU / used / write-pending state is parameterized by
    ``KVCacheTier``; CPU and SSD keep their legacy public helpers and stats
    keys, and RPS is a third tier with the same state machine plus
    RPS-specific load methods (staged promotion vs direct single-segment).
    """

    def __init__(
        self,
        config: "AnalyticalMultiLevelCacheConfig",
        num_cpu_blocks: int,
        bytes_per_block: int,
        num_ssd_blocks: int = 0,
        num_rps_blocks: int = 0,
    ) -> None:
        self._config = config
        self._num_blocks: Dict[KVCacheTier, int] = {
            KVCacheTier.CPU: int(num_cpu_blocks),
            KVCacheTier.SSD: int(num_ssd_blocks),
            KVCacheTier.RPS: int(num_rps_blocks),
        }
        self._bytes_per_block = int(bytes_per_block)
        self._records: Dict[Hashable, Dict[KVCacheTier, TierBlockRecord]] = (
            defaultdict(dict)
        )
        self._lrus: Dict[KVCacheTier, "OrderedDict[Hashable, None]"] = {
            tier: OrderedDict() for tier in _LOWER_TIERS
        }
        self._num_used_blocks: Dict[KVCacheTier, int] = {
            tier: 0 for tier in _LOWER_TIERS
        }
        self._write_pending: Dict[KVCacheTier, int] = {
            tier: 0 for tier in _LOWER_TIERS
        }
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
        self.rps_evict_count = 0
        self.cpu_lookup_count = 0
        self.cpu_hit_count = 0
        self.ssd_lookup_count = 0
        self.ssd_hit_count = 0
        self.rps_lookup_count = 0
        self.rps_hit_count = 0

    # ------------------------------------------------------------------
    # Capacity helpers
    # ------------------------------------------------------------------

    def is_tier_enabled(self, tier: KVCacheTier) -> bool:
        return self.num_blocks(tier) > 0

    @property
    def enabled(self) -> bool:
        return any(self.is_tier_enabled(tier) for tier in _LOWER_TIERS)

    def num_blocks(self, tier: KVCacheTier) -> int:
        return int(self._num_blocks.get(tier, 0))

    def num_used_blocks(self, tier: KVCacheTier) -> int:
        return int(self._num_used_blocks.get(tier, 0))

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
        if tier not in self._lrus:
            raise ValueError(f"Unsupported LRU tier: {tier}")
        return self._lrus[tier]

    def _record(self, block_hash: Hashable, tier: KVCacheTier) -> Optional[TierBlockRecord]:
        return self._records.get(block_hash, {}).get(tier)

    # ------------------------------------------------------------------
    # Lookup (read path, ordered CPU -> SSD -> RPS)
    # ------------------------------------------------------------------

    def lookup(self, block_hash: Hashable) -> TierLookupResult:
        """Check lower-tier copies in order (CPU, then SSD, then RPS)."""
        if not self.enabled:
            return TierLookupResult.MISS
        for tier in _LOWER_TIERS:
            result = self.lookup_tier(block_hash, tier)
            if result != TierLookupResult.MISS:
                return result
        return TierLookupResult.MISS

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
        elif tier == KVCacheTier.SSD:
            self.ssd_lookup_count += 1
        else:
            self.rps_lookup_count += 1
        record = self._record(block_hash, tier)
        if record is None:
            return TierLookupResult.MISS
        if record.state == TierBlockState.READY:
            if tier == KVCacheTier.CPU:
                self.cpu_hit_count += 1
            elif tier == KVCacheTier.SSD:
                self.ssd_hit_count += 1
            else:
                self.rps_hit_count += 1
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
            self._num_used_blocks[tier] += 1
            self._write_pending[tier] += 1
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
            self._write_pending[tier] -= 1
            if success:
                record.state = TierBlockState.READY
                record.ref_cnt = 0
                record.num_layers = max(int(record.num_layers), 1)
                record.layer_progress = record.num_layers
                self._lru(tier)[block_hash] = None
                self.store_count += 1
            else:
                del self._records[block_hash][tier]
                self._maybe_cleanup_hash(block_hash)
                self._num_used_blocks[tier] -= 1

    # ------------------------------------------------------------------
    # Load path (async, event-driven)
    # ------------------------------------------------------------------

    def begin_cpu_load(
        self,
        hashes: List[Hashable],
        num_layers: int = 1,
        allow_partial: bool = False,
    ) -> List[Hashable]:
        """Mark CPU READY copies as LOADING (pinned during CPU->GPU load).

        In layerwise mode ``num_layers`` is the total layer count; the record
        stays LOADING until every layer has been transferred (see
        ``on_cpu_load_complete``). With ``allow_partial`` the source may
        already be a partially promoted CPU copy (SSD->CPU pipeline); its
        layer progress is preserved and only the in-flight read counter is
        incremented.
        """
        loaded: List[Hashable] = []
        num_layers = max(int(num_layers), 1)
        for block_hash in hashes:
            record = self._record(block_hash, KVCacheTier.CPU)
            if record is None:
                continue
            if (
                record.state == TierBlockState.READY
                and record.layer_progress >= record.num_layers
            ):
                record.state = TierBlockState.LOADING
                record.ref_cnt = 1
                record.num_layers = num_layers
                record.layer_progress = 0
                record.cpu_gpu_in_flight += 1
                self._lru(KVCacheTier.CPU).pop(block_hash, None)
                loaded.append(block_hash)
            elif allow_partial and record.state == TierBlockState.LOADING:
                record.num_layers = num_layers
                record.cpu_gpu_in_flight += 1
                loaded.append(block_hash)
        return loaded

    def begin_ssd_load(
        self, hashes: List[Hashable], num_layers: int = 1
    ) -> List[Hashable]:
        """Mark SSD READY copies as LOADING (pinned during SSD->CPU read)."""
        return self._begin_source_load(KVCacheTier.SSD, hashes, num_layers)

    def begin_rps_load(
        self, hashes: List[Hashable], num_layers: int = 1
    ) -> List[Hashable]:
        """Mark RPS READY copies as LOADING (pinned during RPS->CPU/GPU read)."""
        return self._begin_source_load(KVCacheTier.RPS, hashes, num_layers)

    def _begin_source_load(
        self, source_tier: KVCacheTier, hashes: List[Hashable], num_layers: int
    ) -> List[Hashable]:
        loaded: List[Hashable] = []
        num_layers = max(int(num_layers), 1)
        for block_hash in hashes:
            record = self._record(block_hash, source_tier)
            if record is None or record.state != TierBlockState.READY:
                continue
            record.state = TierBlockState.LOADING
            record.ref_cnt = 1
            record.num_layers = num_layers
            record.layer_progress = 0
            self._lru(source_tier).pop(block_hash, None)
            loaded.append(block_hash)
        return loaded

    def on_ssd_to_cpu_complete(
        self,
        hashes: List[Hashable],
        layer_id: int = 0,
        num_layers: int = 1,
    ) -> tuple[List[Hashable], List[Hashable]]:
        """SSD->CPU segment finished (staged promotion to CPU)."""
        return self._on_source_to_cpu_complete(
            KVCacheTier.SSD, hashes, layer_id, num_layers
        )

    def on_rps_to_cpu_complete(
        self,
        hashes: List[Hashable],
        layer_id: int = 0,
        num_layers: int = 1,
    ) -> tuple[List[Hashable], List[Hashable]]:
        """RPS->CPU segment finished (staged promotion to CPU).

        Mirrors the SSD staged path: the RPS copy advances its layer
        progress, and a CPU promotion copy is created/advanced. With the CPU
        tier disabled (RPS-only staged), the segment stages through transient
        host memory and no persistent CPU copy is retained.
        """
        return self._on_source_to_cpu_complete(
            KVCacheTier.RPS, hashes, layer_id, num_layers
        )

    def _on_source_to_cpu_complete(
        self,
        source_tier: KVCacheTier,
        hashes: List[Hashable],
        layer_id: int = 0,
        num_layers: int = 1,
    ) -> tuple[List[Hashable], List[Hashable]]:
        """Source tier -> CPU segment finished.

        Source copies stay LOADING until all layers are transferred
        (HIT_PENDING while partially loaded; the copy is retained). Each hash
        also gets or advances a CPU promotion copy. In layerwise mode the CPU
        copy is created with ``layer_progress = layer_id + 1`` and stays
        LOADING until every layer has been promoted. If the CPU tier has no
        room and nothing is evictable, the hash is reported as failed.

        Source-only (``num_cpu_blocks == 0``) follows LMCache semantics: the
        segment stages through transient host memory and no persistent CPU
        copy is retained, so the transfer is always reported as ok and the
        subsequent CPU->GPU segment proceeds normally.

        Returns ``(ok_hashes, failed_hashes)``.
        """
        ok: List[Hashable] = []
        failed: List[Hashable] = []
        layer_id = max(int(layer_id), 0)
        num_layers = max(int(num_layers), 1)
        progress = min(layer_id + 1, num_layers)
        for block_hash in hashes:
            source_record = self._record(block_hash, source_tier)
            if (
                source_record is not None
                and source_record.state == TierBlockState.LOADING
            ):
                source_record.layer_progress = max(
                    int(source_record.layer_progress), progress
                )
                if source_record.layer_progress >= source_record.num_layers:
                    source_record.state = TierBlockState.READY
                    source_record.ref_cnt = 0
                    self._lru(source_tier)[block_hash] = None

            if not self.is_tier_enabled(KVCacheTier.CPU):
                # Source-only: transient host staging, no persistent CPU copy.
                ok.append(block_hash)
                continue

            cpu_record = self._record(block_hash, KVCacheTier.CPU)
            if cpu_record is not None and cpu_record.state in (
                TierBlockState.READY,
                TierBlockState.WRITING,
            ):
                ok.append(block_hash)
                continue
            if (
                cpu_record is not None
                and cpu_record.state == TierBlockState.LOADING
            ):
                cpu_record.layer_progress = max(
                    int(cpu_record.layer_progress), progress
                )
                if (
                    cpu_record.layer_progress >= cpu_record.num_layers
                    and cpu_record.cpu_gpu_in_flight == 0
                ):
                    cpu_record.state = TierBlockState.READY
                    cpu_record.ref_cnt = 0
                    self._lru(KVCacheTier.CPU)[block_hash] = None
                ok.append(block_hash)
                continue
            if self.num_used_blocks(KVCacheTier.CPU) >= self.num_blocks(
                KVCacheTier.CPU
            ):
                if not self._evict_lru_block(KVCacheTier.CPU):
                    failed.append(block_hash)
                    continue
            self._records[block_hash][KVCacheTier.CPU] = TierBlockRecord(
                block_hash=block_hash,
                tier=KVCacheTier.CPU,
                state=(
                    TierBlockState.READY
                    if progress >= num_layers
                    else TierBlockState.LOADING
                ),
                ref_cnt=0,
                last_access=1.0,
                size_bytes=self._bytes_per_block,
                num_layers=num_layers,
                layer_progress=progress,
            )
            self._num_used_blocks[KVCacheTier.CPU] += 1
            if progress >= num_layers:
                self._lru(KVCacheTier.CPU)[block_hash] = None
            ok.append(block_hash)
        return ok, failed

    def on_cpu_load_complete(
        self,
        hashes: List[Hashable],
        layer_id: int = 0,
        num_layers: int = 1,
        success: bool = True,
    ) -> None:
        """CPU->GPU segment finished; CPU copies stay resident.

        In layerwise mode each call advances one layer; the record only
        returns to READY (unpinned) after the final layer completes.
        """
        layer_id = max(int(layer_id), 0)
        num_layers = max(int(num_layers), 1)
        progress = min(layer_id + 1, num_layers)
        for block_hash in hashes:
            record = self._record(block_hash, KVCacheTier.CPU)
            if record is None or record.state != TierBlockState.LOADING:
                continue
            if not success:
                record.state = TierBlockState.READY
                record.ref_cnt = 0
                record.layer_progress = max(
                    int(record.layer_progress), record.num_layers
                )
                record.cpu_gpu_in_flight = max(
                    0, int(record.cpu_gpu_in_flight) - 1
                )
                self._lru(KVCacheTier.CPU)[block_hash] = None
                continue
            record.cpu_gpu_in_flight = max(
                0, int(record.cpu_gpu_in_flight) - 1
            )
            record.layer_progress = max(int(record.layer_progress), progress)
            if (
                record.layer_progress < record.num_layers
                or record.cpu_gpu_in_flight > 0
            ):
                continue
            record.state = TierBlockState.READY
            record.ref_cnt = 0
            self._lru(KVCacheTier.CPU)[block_hash] = None

    def on_gds_load_complete(
        self,
        hashes: List[Hashable],
        layer_id: int = 0,
        num_layers: int = 1,
    ) -> None:
        """GDS SSD -> GPU direct load finished; SSD copies stay resident."""
        self._on_direct_load_complete(
            KVCacheTier.SSD, hashes, layer_id, num_layers
        )

    def on_rps_load_complete(
        self,
        hashes: List[Hashable],
        layer_id: int = 0,
        num_layers: int = 1,
    ) -> None:
        """RPS -> GPU direct load finished (rdma mode); RPS copies stay
        resident and no CPU copy is created (mirrors the GDS path)."""
        self._on_direct_load_complete(
            KVCacheTier.RPS, hashes, layer_id, num_layers
        )

    def _on_direct_load_complete(
        self,
        tier: KVCacheTier,
        hashes: List[Hashable],
        layer_id: int = 0,
        num_layers: int = 1,
    ) -> None:
        """Direct source tier -> GPU load finished; copies stay resident.

        Unlike the staged path, a direct load never creates or advances a CPU
        copy (data goes straight to GPU memory). Layerwise mode advances one
        layer per call; the record only returns to READY (unpinned) after the
        final layer completes.
        """
        layer_id = max(int(layer_id), 0)
        num_layers = max(int(num_layers), 1)
        progress = min(layer_id + 1, num_layers)
        for block_hash in hashes:
            record = self._record(block_hash, tier)
            if record is None or record.state != TierBlockState.LOADING:
                continue
            record.layer_progress = max(int(record.layer_progress), progress)
            if record.layer_progress < record.num_layers:
                continue
            record.state = TierBlockState.READY
            record.ref_cnt = 0
            self._lru(tier)[block_hash] = None

    def on_ssd_load_failed(self, hashes: List[Hashable]) -> None:
        """Roll back SSD LOADING copies to READY on failure."""
        self._on_load_failed(KVCacheTier.SSD, hashes)

    def on_rps_load_failed(self, hashes: List[Hashable]) -> None:
        """Roll back RPS LOADING copies to READY on failure."""
        self._on_load_failed(KVCacheTier.RPS, hashes)

    def _on_load_failed(
        self, tier: KVCacheTier, hashes: List[Hashable]
    ) -> None:
        for block_hash in hashes:
            record = self._record(block_hash, tier)
            if record is None or record.state != TierBlockState.LOADING:
                continue
            record.state = TierBlockState.READY
            record.ref_cnt = 0
            record.layer_progress = max(
                int(record.layer_progress), record.num_layers
            )
            self._lru(tier)[block_hash] = None

    # ------------------------------------------------------------------
    # Eviction (per-tier independent)
    # ------------------------------------------------------------------

    def _evict_lru_block(self, tier: KVCacheTier) -> bool:
        lru = self._lru(tier)
        for block_hash in list(lru.keys()):
            record = self._record(block_hash, tier)
            if record is None or record.state != TierBlockState.READY:
                continue
            if record.layer_progress < record.num_layers:
                continue
            if record.ref_cnt > 0:
                continue
            del lru[block_hash]
            del self._records[block_hash][tier]
            self._maybe_cleanup_hash(block_hash)
            self._num_used_blocks[tier] -= 1
            if tier == KVCacheTier.CPU:
                self.cpu_evict_count += 1
            elif tier == KVCacheTier.SSD:
                self.ssd_evict_count += 1
            else:
                self.rps_evict_count += 1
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
            "cpu_capacity_blocks": self._num_blocks[KVCacheTier.CPU],
            "cpu_used_blocks": self._num_used_blocks[KVCacheTier.CPU],
            "cpu_write_pending": self._write_pending[KVCacheTier.CPU],
            "ssd_capacity_blocks": self._num_blocks[KVCacheTier.SSD],
            "ssd_used_blocks": self._num_used_blocks[KVCacheTier.SSD],
            "ssd_write_pending": self._write_pending[KVCacheTier.SSD],
            "rps_capacity_blocks": self._num_blocks[KVCacheTier.RPS],
            "rps_used_blocks": self._num_used_blocks[KVCacheTier.RPS],
            "rps_write_pending": self._write_pending[KVCacheTier.RPS],
            "store_count": self.store_count,
            "store_failure_count": self.store_failure_count,
            "evict_count": self.evict_count,
            "cpu_evict_count": self.cpu_evict_count,
            "ssd_evict_count": self.ssd_evict_count,
            "rps_evict_count": self.rps_evict_count,
            "cpu_lookup_count": self.cpu_lookup_count,
            "cpu_hit_count": self.cpu_hit_count,
            "ssd_lookup_count": self.ssd_lookup_count,
            "ssd_hit_count": self.ssd_hit_count,
            "rps_lookup_count": self.rps_lookup_count,
            "rps_hit_count": self.rps_hit_count,
            "unique_blocks": self.unique_blocks,
            "unique_bytes": self.unique_bytes,
        }
