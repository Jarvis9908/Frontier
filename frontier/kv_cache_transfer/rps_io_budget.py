from __future__ import annotations

from typing import Dict

from frontier.kv_cache_transfer.gds_io_budget import GdsIoBudget


class RpsIoBudget(GdsIoBudget):
    """Per-domain in-flight byte budget for RPS rdma-mode transfers.

    RDMA direct reads/writes require a registered buffer pool on the compute
    side (``rps_buffer_pool_mb``, LMCache/Mooncake style). The budget caps
    the total bytes in flight per cache domain: transfers larger than the
    pool are chunked serially by the predictor, so a transfer only reserves
    ``min(size, pool)`` bytes. When exhausted, the scheduler defers issuance
    and retries on the next schedule event.

    This is orthogonal to the server-pool / L1-switch bandwidth ledgers:
    the ledgers divide bandwidth among admitted transfers; this budget gates
    admission itself.
    """

    def make_stats(self) -> Dict[str, object]:
        base = super().make_stats()
        return {f"rps_{key}": value for key, value in base.items()}
