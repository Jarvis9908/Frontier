from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class LayerwiseLoadPlan:
    """Per-request layerwise lower-tier KV load progress.

    The plan is created when a request is admitted with CPU/SSD prefix hits
    and ``enable_layerwise_load=True``. Layer ``i`` of every external block is
    transferred separately; ``loaded_upto`` tracks the highest CPU->GPU layer
    completed so prefill compute can start as soon as layer 0 is ready and
    gate each following layer on the load chain.

    Both segments are layerwise: ``ssd_loaded_upto`` tracks the SSD->CPU
    chain and ``loaded_upto`` tracks the CPU->GPU chain. The CPU->GPU layer
    ``i`` starts only after SSD->CPU layer ``i`` completes, which gives
    cross-link pipelining (SSD reads overlap PCIe copies).
    """

    request_id: int
    cpu_hashes: List[object]
    ssd_hashes: List[object]
    domain_id: int
    num_layers: int
    num_new_tokens: int
    prefix_cached_tokens: int = 0
    pipeline_depth: int = 2
    registered_at: float = 0.0

    loaded_upto: int = -1
    next_cpu_load_layer: int = 0
    ssd_loaded_upto: int = -1
    next_ssd_load_layer: int = 0
    admitted: bool = False

    # Diagnostics / metrics.
    load_bytes: int = 0
    load_time_s: float = 0.0
    first_layer_ready_at: float = field(default=0.0, init=False)

    @property
    def is_complete(self) -> bool:
        return self.loaded_upto >= self.num_layers - 1

    @property
    def has_pending_layers(self) -> bool:
        return self.loaded_upto < self.num_layers - 1
