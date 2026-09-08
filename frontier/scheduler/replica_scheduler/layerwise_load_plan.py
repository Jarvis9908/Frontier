from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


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
    transport: str = "staged"  # "staged" (SSD->CPU->GPU) | "gds" (direct)
    rps_io_mode: str = "staged"  # "staged" | "rdma" (used when rps_hashes set)
    rps_hashes: List[object] = field(default_factory=list)
    server_id: int = -1

    loaded_upto: int = -1
    next_cpu_load_layer: int = 0
    ssd_loaded_upto: int = -1
    next_ssd_load_layer: int = 0
    rps_loaded_upto: int = -1
    next_rps_load_layer: int = 0
    admitted: bool = False
    gds_in_flight_layers: int = 0
    rps_in_flight_layers: int = 0
    aborted: bool = False

    # Analytical one-layer-ahead policy state.  A layer marked RECOMPUTE is
    # logically ready once its preceding layer has completed; the scheduler
    # charges ``recompute_ms`` before the normal layer compute starts.  Keeping
    # this state on the plan lets the existing layerwise readiness gate remain
    # the single source of truth for both LOAD and RECOMPUTE paths.
    layer_decisions: Dict[int, str] = field(default_factory=dict)
    recompute_ms: Dict[int, float] = field(default_factory=dict)
    last_actual_window_ms: float = 0.0

    # Hashes that currently have a usable CPU copy for the CPU->GPU chain.
    # Initialized with the statically known CPU-tier hits and extended as
    # SSD->CPU promotions complete (SSD below-hits have no static cpu_hashes).
    promoted_hashes: List[object] = field(default_factory=list)

    # Diagnostics / metrics.
    load_bytes: int = 0
    load_time_s: float = 0.0
    first_layer_ready_at: float = field(default=0.0, init=False)

    @property
    def is_complete(self) -> bool:
        return self.ready_upto() >= self.num_layers - 1

    @property
    def has_pending_layers(self) -> bool:
        return self.ready_upto() < self.num_layers - 1

    def ready_upto(self) -> int:
        """Highest layer whose KV is fully resident in GPU memory.

        Staged plans gate compute on the CPU->GPU chain (``loaded_upto``).
        GDS plans with SSD hits gate compute on the direct-read chain
        (``ssd_loaded_upto``) when there are no CPU hits; mixed
        CPU+GDS plans still gate on ``loaded_upto`` because the CPU->GPU
        chain is the lagging GPU-side writer (it is gated on
        ``ssd_loaded_upto`` by the scheduler, mirroring staged semantics).
        RPS rdma-only plans gate on ``rps_loaded_upto`` (direct read chain).
        """
        if self.is_gds and not self.cpu_hashes:
            loaded_upto = self.ssd_loaded_upto
        elif self.is_rps_rdma and not self.cpu_hashes:
            loaded_upto = self.rps_loaded_upto
        else:
            loaded_upto = self.loaded_upto

        # A source load counter is contiguous for the normal pipeline, while
        # RECOMPUTE layers create holes in that counter.  Advance through the
        # union of source-loaded layers and logically-ready recompute layers.
        # This also handles a later LOAD after one or more skipped layers.
        ready = -1
        for layer_id in range(max(int(self.num_layers), 1)):
            if layer_id <= loaded_upto or layer_id in self.recompute_ms:
                ready = layer_id
                continue
            break
        return ready

    def mark_recompute_ready(self, layer_id: int, delay_ms: float) -> None:
        """Mark a layer as logically ready without issuing a source load.

        Analytical layerwise scheduling can replace an RPS read with local
        recompute.  The source cursor must advance past that layer as well;
        otherwise the next LOAD is rejected as non-contiguous even though the
        recomputed layer is already part of the ready prefix.
        """
        layer = int(layer_id)
        self.recompute_ms[layer] = float(delay_ms)
        if self.rps_hashes:
            self.next_rps_load_layer = max(
                int(self.next_rps_load_layer), layer + 1
            )

    def __post_init__(self) -> None:
        # CPU-tier hits always stage through host memory (CPU->GPU chain)
        # regardless of the SSD transport; GDS only changes SSD->GPU reads.
        if not self.promoted_hashes and self.cpu_hashes:
            self.promoted_hashes = list(self.cpu_hashes)

    @property
    def is_gds(self) -> bool:
        return self.transport == "gds"

    @property
    def is_rps_rdma(self) -> bool:
        return self.transport == "rps_rdma" and bool(self.rps_hashes)

    @property
    def is_rps_staged(self) -> bool:
        return self.transport == "rps_staged" and bool(self.rps_hashes)

    @property
    def rps_source_ready_upto(self) -> int:
        """RPS source-chain progress for CPU->GPU gating.

        Plans without RPS hashes treat the RPS source chain as fully ready
        (``num_layers - 1``), so the gate is inert for CPU/SSD-only plans.
        """
        if not self.rps_hashes:
            return self.num_layers - 1
        return self.rps_loaded_upto

    def add_promoted(self, hashes: List[object]) -> None:
        """Record hashes whose CPU copies became available for CPU->GPU."""
        for block_hash in hashes:
            if block_hash not in self.promoted_hashes:
                self.promoted_hashes.append(block_hash)

    def drop_failed_ssd_hashes(self, failed: List[object]) -> None:
        """Remove hashes whose SSD->CPU promotion failed from the SSD chain."""
        if not failed:
            return
        failed_set = set(failed)
        self.ssd_hashes = [
            block_hash
            for block_hash in self.ssd_hashes
            if block_hash not in failed_set
        ]

    def drop_failed_rps_hashes(self, failed: List[object]) -> None:
        """Remove hashes whose RPS->CPU promotion failed from the RPS chain."""
        if not failed:
            return
        failed_set = set(failed)
        self.rps_hashes = [
            block_hash
            for block_hash in self.rps_hashes
            if block_hash not in failed_set
        ]
