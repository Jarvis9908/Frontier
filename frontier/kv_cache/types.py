from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Hashable, List

if TYPE_CHECKING:
    from frontier.kv_cache.kv_cache_block import KVCacheBlock


@dataclass
class PrefixLookupResult:
    """Result of a multi-tier prefix lookup.

    `gpu_blocks` are contiguous prefix blocks already resident in the GPU
    block pool. `cpu_hashes` are the contiguous continuation found in the
    CPU tier (loaded into freshly allocated GPU blocks). All counts are in
    tokens.
    """

    gpu_blocks: List["KVCacheBlock"] = field(default_factory=list)
    gpu_tokens: int = 0
    cpu_tokens: int = 0
    ssd_tokens: int = 0
    rps_tokens: int = 0
    pending_tokens: int = 0
    cpu_hashes: List[Hashable] = field(default_factory=list)
    ssd_hashes: List[Hashable] = field(default_factory=list)
    rps_hashes: List[Hashable] = field(default_factory=list)
