"""Multi-tier KV cache storage backend (HBM / DRAM / SSD).

Phase 1 (this package) ships only :class:`SSDTier`: an LRU, capacity-bounded
hash-keyed store used to model KV offload to SSD. The store/load path carries
**zero transport latency** in phase 1 (latency is introduced in phase 2 via the
transfer-event plumbing) and SSD GC is gated off (``enable_gc=False``), so the
only behaviors exercised here are:

- below-hit detection (a request's prefix lives on SSD, not HBM),
- incremental store of completed prefill chunks,
- LRU eviction once the SSD capacity (in GPU blocks) is exceeded,
- ``next_stored_chunk_idx`` cursor bookkeeping for chunked prefill.

The DRAM strong-gateway tier (``DramTier``) is deferred to phase 2 per the
design (§2): in phase 1 the SSD tier is the sole below tier, allowing the
admission / store / LRU machinery to be validated in isolation.
"""

from frontier.kv_cache.multi_tier_storage.gc_service_policy import (
    DegradedBandwidthPolicy,
    FullBlockPolicy,
    GcServicePolicy,
)
from frontier.kv_cache.multi_tier_storage.ssd_tier import SSDTier
from frontier.kv_cache.multi_tier_storage.tier_latency import TierLatencyCalculator

__all__ = [
    "SSDTier",
    "TierLatencyCalculator",
    "GcServicePolicy",
    "FullBlockPolicy",
    "DegradedBandwidthPolicy",
]
