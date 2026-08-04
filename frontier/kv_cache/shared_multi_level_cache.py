"""Replica-shared multi-level KV cache context.

In the shared-domain MoE architecture every DP/EP lane owns a replica
scheduler instance. Lower-tier KV cache managers must be shared across all
lanes of the same replica: a prefix block written through to CPU/SSD by one
lane must be visible to every other lane of that replica, otherwise repeated
requests that move across lanes would never observe CPU/SSD hits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

from frontier.config import ReplicaConfig
from frontier.kv_cache.tiered_cache_manager import KVCacheTier, TieredCacheManager
from frontier.kv_cache.rps_pool import RpsPoolState, rps_num_blocks, rps_tier_enabled
from frontier.kv_cache_transfer.analytical_tier_transfer_predictor import (
    AnalyticalTierTransferPredictor,
)
from frontier.kv_cache_transfer.bandwidth_ledger import TransferBandwidthLedger
from frontier.kv_cache_transfer.gds_io_budget import GdsIoBudget
from frontier.kv_cache_transfer.rps_io_budget import RpsIoBudget
from frontier.kv_cache_transfer.ssd_gc_state import SsdGcState
from frontier.scheduler.utils.memory_planner import MemoryPlanner
from frontier.types import ClusterType, MultiLevelCacheType


@dataclass
class SharedMultiLevelCacheContext:
    """Per-replica lower-tier cache infrastructure shared by all DP/EP lanes."""

    config: object
    tier_transfer_predictor: AnalyticalTierTransferPredictor
    domains: Dict[int, TieredCacheManager]
    ledgers: Dict[int, TransferBandwidthLedger] = field(default_factory=dict)
    gds_budgets: Dict[int, GdsIoBudget] = field(default_factory=dict)
    ssd_gc_states: Dict[int, SsdGcState] = field(default_factory=dict)
    rps_pool: Optional[RpsPoolState] = None
    rps_io_mode: str = "staged"
    rps_ranks_per_node: int = 1
    rps_io_budgets: Dict[int, RpsIoBudget] = field(default_factory=dict)
    async_load: bool = True
    ssd_io_mode: str = "staged"
    gds_supported: bool = True


def build_shared_multi_level_cache_context(
    *,
    replica_config: ReplicaConfig,
    replica: object,
    cluster_type: ClusterType,
    multi_level_cache_config: Optional[object],
    block_size: int,
) -> Optional[SharedMultiLevelCacheContext]:
    """Build one lower-tier cache context shared by all lanes of a replica.

    Returns None when multi-level caching is disabled, not analytical, not
    monolithic, or both lower tiers have zero capacity.
    """
    if multi_level_cache_config is None:
        return None
    config_type = getattr(
        multi_level_cache_config, "get_type", lambda: None
    )()
    if config_type != MultiLevelCacheType.ANALYTICAL:
        return None
    if cluster_type != ClusterType.MONOLITHIC:
        return None

    memory_planner = MemoryPlanner(
        replica_config=replica_config,
        replica=replica,
        cluster_type=cluster_type,
    )
    bytes_per_block = memory_planner.get_kv_cache_bytes_per_block(
        int(block_size)
    )
    if bytes_per_block <= 0:
        return None
    num_cpu_blocks = int(
        float(multi_level_cache_config.cpu_capacity_gb)
        * (1024**3)
        // bytes_per_block
    )
    num_ssd_blocks = int(
        float(multi_level_cache_config.ssd_capacity_gb)
        * (1024**3)
        // bytes_per_block
    )
    rps_enabled = rps_tier_enabled(multi_level_cache_config)
    if num_cpu_blocks <= 0 and num_ssd_blocks <= 0 and not rps_enabled:
        return None

    domains: Dict[int, TieredCacheManager] = {}
    ledgers: Dict[int, TransferBandwidthLedger] = {}
    gds_budgets: Dict[int, GdsIoBudget] = {}
    ssd_gc_states: Dict[int, SsdGcState] = {}
    rps_pool: Optional[RpsPoolState] = None
    rps_io_budgets: Dict[int, RpsIoBudget] = {}
    num_domains = int(multi_level_cache_config.cache_domains_per_replica)
    for domain_id in range(num_domains):
        domains[domain_id] = TieredCacheManager(
            config=multi_level_cache_config,
            num_cpu_blocks=num_cpu_blocks,
            num_ssd_blocks=num_ssd_blocks,
            bytes_per_block=bytes_per_block,
        )
        ledgers[domain_id] = TransferBandwidthLedger()
        gds_budgets[domain_id] = GdsIoBudget(
            pool_bytes=int(
                float(multi_level_cache_config.gds_buffer_pool_mb)
                * (1024 * 1024)
            )
        )
        ssd_gc_states[domain_id] = SsdGcState(
            multi_level_cache_config,
            capacity_bytes=(num_ssd_blocks * bytes_per_block),
            domain_id=domain_id,
            usage_fn=(
                lambda domain_id=domain_id: domains[domain_id].usage(
                    KVCacheTier.SSD
                )
            ),
        )

    if rps_enabled:
        num_rps_blocks = rps_num_blocks(
            multi_level_cache_config, bytes_per_block
        )
        rps_io_budgets = {
            domain_id: RpsIoBudget(
                pool_bytes=int(
                    float(
                        getattr(
                            multi_level_cache_config,
                            "rps_buffer_pool_mb",
                            128.0,
                        )
                        or 128.0
                    )
                    * (1024 * 1024)
                )
            )
            for domain_id in range(num_domains)
        }
        rps_pool = RpsPoolState(
            config=multi_level_cache_config,
            num_rps_blocks=num_rps_blocks,
            bytes_per_block=bytes_per_block,
            num_servers=int(
                getattr(multi_level_cache_config, "rps_num_servers", 1) or 1
            ),
        )

    # A' byte accounting: ranks-per-node from the replica topology
    # (equivalent to world_size // (num_replicas x domains), since
    # replica_config.world_size is already per-replica).
    ranks_per_node = 1
    if rps_enabled:
        world = int(getattr(replica_config, "world_size", 0) or 0)
        num_domains = int(
            getattr(multi_level_cache_config, "cache_domains_per_replica", 1)
            or 1
        )
        if world > 0 and num_domains > 0 and world % num_domains == 0:
            ranks_per_node = max(world // num_domains, 1)
        else:
            ranks_per_node = max(
                int(
                    getattr(
                        replica_config,
                        "attn_tensor_parallel_size",
                        1,
                    )
                    or 1
                ),
                1,
            )

    return SharedMultiLevelCacheContext(
        config=multi_level_cache_config,
        tier_transfer_predictor=AnalyticalTierTransferPredictor(
            multi_level_cache_config
        ),
        domains=domains,
        ledgers=ledgers,
        gds_budgets=gds_budgets,
        ssd_gc_states=ssd_gc_states,
        async_load=bool(multi_level_cache_config.enable_async_load),
        ssd_io_mode=str(
            getattr(multi_level_cache_config, "ssd_io_mode", "staged")
        ),
        gds_supported=bool(
            getattr(multi_level_cache_config, "gds_supported", True)
        ),
        rps_pool=rps_pool,
        rps_io_mode=str(
            getattr(multi_level_cache_config, "rps_io_mode", "staged")
        ),
        rps_ranks_per_node=ranks_per_node,
        rps_io_budgets=rps_io_budgets,
    )
