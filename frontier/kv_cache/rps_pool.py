from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

from frontier.kv_cache.domain_resolver import resolve_rps_server_id
from frontier.kv_cache.tiered_cache_manager import KVCacheTier, TieredCacheManager
from frontier.kv_cache_transfer.bandwidth_ledger import TransferBandwidthLedger
from frontier.kv_cache_transfer.ssd_gc_state import SsdGcState

if TYPE_CHECKING:
    from frontier.entities.request import Request


class RpsPoolState:
    """Cross-domain shared remote pooled storage (RPS) tier state.

    One pool per replica scheduler: ``num_servers`` storage servers, each an
    independent :class:`TieredCacheManager` holding tier=RPS copies, plus
    per-server pool bandwidth ledgers and one cluster-wide L1 switch ledger.
    Request->server routing follows ``rps_server_assignment``.
    """

    def __init__(
        self,
        config: object,
        num_rps_blocks: int,
        bytes_per_block: int,
        num_servers: int = 1,
    ) -> None:
        self._config = config
        self._num_servers = max(int(num_servers), 1)
        self.servers: Dict[int, TieredCacheManager] = {
            server_id: TieredCacheManager(
                config=config,
                num_cpu_blocks=0,
                num_ssd_blocks=0,
                num_rps_blocks=int(num_rps_blocks),
                bytes_per_block=int(bytes_per_block),
            )
            for server_id in range(self._num_servers)
        }
        self.server_ledgers: Dict[int, TransferBandwidthLedger] = {
            server_id: TransferBandwidthLedger()
            for server_id in range(self._num_servers)
        }
        self.switch_ledger = TransferBandwidthLedger()
        # Filled by later milestones: rdma registered-buffer budgets (M2) and
        # per-server GC state machines (M4).
        self.io_budgets: Dict[int, object] = {}
        self.gc_states: Dict[int, object] = {}
        if bool(getattr(config, "enable_rps_gc", False)):
            for server_id, manager in self.servers.items():
                self.gc_states[server_id] = SsdGcState(
                    config,
                    capacity_bytes=(
                        int(num_rps_blocks) * int(bytes_per_block)
                    ),
                    domain_id=server_id,
                    enable_gc_override=bool(
                        getattr(config, "enable_rps_gc", False)
                    ),
                    usage_fn=(
                        lambda server_id=server_id: self.servers[
                            server_id
                        ].usage(KVCacheTier.RPS)
                    ),
                )

    @property
    def enabled(self) -> bool:
        return bool(self.servers)

    @property
    def num_servers(self) -> int:
        return self._num_servers

    def resolve_server_id(self, request: "Request") -> int:
        return resolve_rps_server_id(
            str(getattr(self._config, "rps_server_assignment", "domain")),
            domain_id=int(getattr(request, "cache_domain_id", 0) or 0),
            session_id=getattr(request, "session_id", None),
            request_id=getattr(request, "id", None),
            num_servers=self._num_servers,
        )

    def server(self, server_id: int) -> Optional[TieredCacheManager]:
        return self.servers.get(int(server_id))

    def server_ledger(self, server_id: int) -> Optional[TransferBandwidthLedger]:
        return self.server_ledgers.get(int(server_id))

    def budget(self, server_id: int) -> Optional[object]:
        return self.io_budgets.get(int(server_id))

    def gc_state(self, server_id: int) -> Optional[object]:
        return self.gc_states.get(int(server_id))

    def make_stats(self) -> Dict[str, object]:
        servers = []
        for server_id, manager in sorted(self.servers.items()):
            entry = dict(manager.make_stats())
            entry["server_id"] = int(server_id)
            ledger = self.server_ledgers.get(server_id)
            if ledger is not None:
                entry["bandwidth_contention_peak"] = ledger.make_stats()
            budget = self.io_budgets.get(server_id)
            if budget is not None:
                make_stats = getattr(budget, "make_stats", None)
                if make_stats is not None:
                    entry["rps_io_budget"] = make_stats()
            gc_state = self.gc_states.get(server_id)
            if gc_state is not None and getattr(gc_state, "enable_gc", False):
                make_stats = getattr(gc_state, "make_stats", None)
                if make_stats is not None:
                    entry["rps_gc"] = make_stats()
            servers.append(entry)
        return {
            "num_servers": self._num_servers,
            "switch_bandwidth_contention_peak": self.switch_ledger.make_stats(),
            "servers": servers,
        }


def rps_tier_enabled(config: object) -> bool:
    """Whether the analytical multi-level cache config enables the RPS tier."""
    return int(getattr(config, "rps_ssds_per_server", 0) or 0) > 0


def rps_num_blocks(config: object, bytes_per_block: int) -> int:
    """Per-server RPS block count = N SSDs x per-SSD capacity / block bytes."""
    if not rps_tier_enabled(config) or int(bytes_per_block) <= 0:
        return 0
    capacity_bytes = (
        int(getattr(config, "rps_ssds_per_server", 0) or 0)
        * float(getattr(config, "rps_per_ssd_capacity_gb", 0.0) or 0.0)
        * (1024**3)
    )
    return int(capacity_bytes // int(bytes_per_block))
