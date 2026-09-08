from dataclasses import dataclass, field
import math
from typing import Optional

from frontier.config.base_poly_config import BasePolyConfig
from frontier.types import MultiLevelCacheType


def _require_positive(value: float | int, field_name: str) -> None:
    if value <= 0:
        raise ValueError(f"{field_name} must be > 0, got {value}")


def _require_non_negative(value: float | int, field_name: str) -> None:
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")


def _require_at_least_one(value: float, field_name: str) -> None:
    if value < 1.0:
        raise ValueError(f"{field_name} must be >= 1.0, got {value}")


@dataclass
class BaseMultiLevelCacheConfig(BasePolyConfig):
    """Base configuration for multi-level KV cache (CPU/SSD tiers)."""


@dataclass
class NoneMultiLevelCacheConfig(BaseMultiLevelCacheConfig):
    """Disabled multi-level KV cache (default)."""

    @classmethod
    def get_type(cls) -> MultiLevelCacheType:
        return MultiLevelCacheType.NONE


@dataclass
class AnalyticalMultiLevelCacheConfig(BaseMultiLevelCacheConfig):
    """Analytical multi-level KV cache configuration.

    Each enabled lower tier holds independent copies of prefix-cache blocks
    (write-through fan-out on store, ordered lookup + promotion on read).
    A capacity of 0 disables the corresponding tier.
    """

    cpu_capacity_gb: float = field(
        default=0.0,
        metadata={"help": "CPU tier capacity in GiB. 0 disables the CPU tier."},
    )
    ssd_capacity_gb: float = field(
        default=0.0,
        metadata={"help": "SSD tier capacity in GiB. 0 disables the SSD tier."},
    )
    eviction_policy: str = field(
        default="lru",
        metadata={
            "help": "Per-tier eviction policy. Currently only 'lru' is supported.",
            "choices": ["lru"],
        },
    )
    enable_async_load: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether lower-tier loads are asynchronous (request waits for "
                "transfer completion). False approximates load latency "
                "synchronously during admission."
            )
        },
    )
    enable_layerwise_load: bool = field(
        default=False,
        metadata={
            "help": (
                "Load lower-tier KV cache layer-by-layer and overlap it with "
                "prefill compute (requires enable_async_load=True)."
            )
        },
    )
    load_pipeline_depth: int = field(
        default=2,
        metadata={
            "help": (
                "Number of layers to prefetch ahead of prefill compute "
                "(LMCache double-buffer equivalent is 2)."
            )
        },
    )
    load_compute_interference_factor: float = field(
        default=0.0,
        metadata={
            "help": (
                "Simple hardware-interference model: while any layerwise KV "
                "load is still in flight, per-layer prefill compute time is "
                "scaled by (1 + factor). 0.0 disables the model."
            )
        },
    )
    enable_bandwidth_contention: bool = field(
        default=True,
        metadata={
            "help": (
                "Model bandwidth sharing between concurrent transfers on the "
                "same link (PCIe / SSD read / SSD write). Default True."
            )
        },
    )
    cache_domains_per_replica: int = field(
        default=1,
        metadata={
            "help": (
                "Number of node-local cache domains (machines) inside each "
                "replica. 1 keeps the current per-replica semantics; >1 models "
                "a single engine spanning multiple machines."
            )
        },
    )
    cache_domain_assignment: str = field(
        default="replica",
        metadata={
            "help": (
                "How requests map to cache domains: 'replica' (domain 0; "
                "requires cache_domains_per_replica=1), 'session_hash' "
                "(session_id % domains), or 'round_robin' (request_id % domains)."
            ),
            "choices": ["replica", "session_hash", "round_robin"],
        },
    )
    bandwidth_efficiency: float = field(
        default=0.8,
        metadata={
            "help": (
                "Effective-bandwidth factor applied to theoretical peak "
                "bandwidth (0, 1]. 1.0 means the hardware reaches its peak."
            )
        },
    )
    store_threshold: int = field(
        default=1,
        metadata={
            "help": "Minimum lookup count before a block is written through to lower tiers (write-amplification filter)."
        },
    )
    blocks_per_transfer: int = field(
        default=1,
        metadata={"help": "Number of KV blocks coalesced into one store/load transfer."},
    )
    gpu_to_cpu_bandwidth_gbps: float = field(
        default=64.0,
        metadata={"help": "GPU -> CPU (PCIe) bandwidth in Gbps for store/load."},
    )
    gpu_to_cpu_latency_ms: float = field(
        default=0.05,
        metadata={"help": "GPU -> CPU (PCIe) fixed latency in milliseconds."},
    )
    gpu_to_ssd_bandwidth_gbps: float = field(
        default=7.0,
        metadata={"help": "GPU -> SSD effective bandwidth in Gbps for store."},
    )
    gpu_to_ssd_latency_ms: float = field(
        default=0.1,
        metadata={"help": "GPU -> SSD fixed latency in milliseconds."},
    )
    cpu_to_ssd_bandwidth_gbps: float = field(
        default=7.0,
        metadata={"help": "CPU <-> SSD bandwidth in Gbps for SSD load segment 1."},
    )
    cpu_to_ssd_latency_ms: float = field(
        default=0.1,
        metadata={"help": "CPU <-> SSD fixed latency in milliseconds."},
    )
    # ------------------------------------------------------------------
    # SSD I/O transport mode: "staged" (current behavior; SSD data always
    # stages through host memory / page cache) or "gds" (GPUDirect Storage;
    # NVMe DMA straight to/from GPU memory, single-segment loads). See
    # docs/roadmap/gds-multi-level-cache-design.md.
    # ------------------------------------------------------------------
    ssd_io_mode: str = field(
        default="staged",
        metadata={
            "help": (
                "SSD tier I/O transport: 'staged' (SSD->CPU->GPU two-segment "
                "loads, current behavior) or 'gds' (GPUDirect Storage direct "
                "single-segment SSD<->GPU DMA; requires ssd_capacity_gb > 0 "
                "and enable_async_load=True)."
            ),
            "choices": ["staged", "gds"],
        },
    )
    gds_read_bandwidth_gbps: float = field(
        default=56.0,
        metadata={
            "help": (
                "GDS NVMe->GPU direct-read theoretical peak bandwidth in "
                "Gbps (NVMe Gen4-class default; calibrate per deployment)."
            )
        },
    )
    gds_write_bandwidth_gbps: float = field(
        default=28.0,
        metadata={
            "help": (
                "GDS GPU->NVMe direct-write theoretical peak bandwidth in "
                "Gbps (calibrate per deployment)."
            )
        },
    )
    gds_read_latency_ms: float = field(
        default=0.02,
        metadata={"help": "GDS direct-read fixed latency in milliseconds."},
    )
    gds_write_latency_ms: float = field(
        default=0.05,
        metadata={"help": "GDS direct-write fixed latency in milliseconds."},
    )
    gds_alignment_bytes: int = field(
        default=4096,
        metadata={
            "help": (
                "O_DIRECT alignment for GDS transfers; transfer sizes are "
                "quantized up to this multiple for duration modeling only "
                "(does not affect capacity accounting)."
            )
        },
    )
    gds_buffer_pool_mb: float = field(
        default=128.0,
        metadata={
            "help": (
                "Per-domain registered GPU buffer pool size in MiB "
                "(LMCache gds_buffer_size default 128). Caps concurrent "
                "in-flight GDS bytes; transfers larger than the pool are "
                "modeled as serial chunks."
            )
        },
    )
    gds_chunk_size_mb: float = field(
        default=0.0,
        metadata={
            "help": (
                "Explicit GDS transfer chunk size in MiB. 0 = no explicit "
                "chunking (transfers larger than gds_buffer_pool_mb are "
                "chunked at the pool size)."
            )
        },
    )
    gds_fallback_to_staged: bool = field(
        default=True,
        metadata={
            "help": (
                "When gds_supported=False, fall back to the staged two-"
                "segment SSD path instead of failing. Fallback transfers are "
                "counted in gds_fallback_count."
            )
        },
    )
    gds_supported: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether the cache filesystem supports GDS (nvidia-fs; "
                "ext4/xfs). False forces the staged fallback in gds mode."
            )
        },
    )
    gds_share_pcie_with_cpu: bool = field(
        default=False,
        metadata={
            "help": (
                "Model GDS DMA and GPU<->CPU transfers as sharing one PCIe "
                "link budget (gds_read/gds_write contend with the 'cpu' "
                "ledger link). Default False keeps staged/GDS links separate "
                "(optimistic)."
            )
        },
    )
    enable_compression: bool = field(
        default=False,
        metadata={"help": "Whether to apply compression to lower-tier transfers."},
    )
    compression_ratio: float = field(
        default=1.0,
        metadata={
            "help": "Compression ratio for lower-tier transfers (1.0 = no compression)."
        },
    )
    # ------------------------------------------------------------------
    # SSD GC long-tail latency simulation (default off; see
    # docs/roadmap/ssd-gc-long-tail-latency-design.md).
    # ------------------------------------------------------------------
    enable_ssd_gc: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable SSD garbage-collection long-tail latency simulation. "
                "Requires ssd_capacity_gb > 0 and enable_async_load=True. "
                "False keeps current behavior byte-identical."
            )
        },
    )
    gc_trigger_mode: str = field(
        default="write_volume",
        metadata={
            "help": (
                "GC trigger mode: 'write_volume' (physical write threshold), "
                "'periodic' (fixed simulation-time interval), or 'off'."
            ),
            "choices": ["write_volume", "periodic", "off"],
        },
    )
    overprovisioning_ratio: float = field(
        default=0.2,
        metadata={
            "help": (
                "SSD over-provisioning space ratio (0, 1). Used to derive the "
                "write-volume GC trigger threshold: threshold = "
                "overprovisioning_bytes * write_amplification."
            )
        },
    )
    write_amplification: float = field(
        default=0.0,
        metadata={
            "help": (
                "SSD write amplification factor. <= 0 derives it from "
                "over-provisioning via WA = 1/(1-u), u = 1 - "
                "overprovisioning_ratio."
            )
        },
    )
    gc_trigger_write_gb: float = field(
        default=0.0,
        metadata={
            "help": (
                "Absolute host-write interval between GC passes in GiB. "
                "When > 0 it overrides the over-provisioning derivation; "
                "use it for large SSDs in short simulations."
            )
        },
    )
    gc_interval_sec: float = field(
        default=0.0,
        metadata={
            "help": "GC trigger interval in seconds for gc_trigger_mode='periodic'."
        },
    )
    gc_phase_offset: float = field(
        default=0.0,
        metadata={
            "help": (
                "Initial periodic-GC phase in [0, 1) of the interval; staggers "
                "multiple cache domains so they do not all GC at the same time."
            )
        },
    )
    gc_service_policy: str = field(
        default="degraded_bandwidth",
        metadata={
            "help": (
                "How SSD I/O is served during a GC pass: 'degraded_bandwidth' "
                "serves I/O at reduced bandwidth; 'full_block' queues all I/O "
                "until the GC pass ends."
            ),
            "choices": ["degraded_bandwidth", "full_block"],
        },
    )
    gc_degraded_bandwidth_ratio: float = field(
        default=0.5,
        metadata={
            "help": (
                "Effective-to-nominal bandwidth ratio r in (0, 1] during GC "
                "under 'degraded_bandwidth'; transfer time scales by 1/r."
            )
        },
    )
    gc_priority_policy: str = field(
        default="reads_first",
        metadata={
            "help": (
                "Queue ordering during full_block GC: 'reads_first' releases "
                "loads before stores; 'fifo' releases in arrival order."
            ),
            "choices": ["reads_first", "fifo"],
        },
    )
    gc_stall_mode: str = field(
        default="structured_jitter",
        metadata={
            "help": (
                "GC stall sampling: 'structured_jitter' derives a base stall "
                "from valid bytes / copy bandwidth plus a lognormal jitter "
                "centered at 1; 'lognormal' samples the lognormal directly; "
                "'mixture' keeps normal passes on the structured base and, "
                "with probability gc_extreme_probability, serves a single "
                "load I/O with total stall gc_extreme_stall_ms."
            ),
            "choices": ["structured_jitter", "lognormal", "mixture"],
        },
    )
    gc_copy_bandwidth_gbps: float = field(
        default=2.0,
        metadata={
            "help": "GC copy bandwidth in Gbps for 'structured_jitter' stall mode."
        },
    )
    gc_fixed_overhead_ms: float = field(
        default=0.0,
        metadata={"help": "Fixed per-pass overhead in ms for structured stall mode."},
    )
    gc_valid_ratio: float = field(
        default=0.0,
        metadata={
            "help": (
                "Fraction of SSD capacity copied per GC pass. <= 0 derives it "
                "as 1 - overprovisioning_ratio."
            )
        },
    )
    gc_lognormal_mu: float = field(
        default=math.log(5.0),
        metadata={
            "help": (
                "Lognormal GC stall mu in log-space ms; median single stall = "
                "exp(mu) ms. Inert while enable_ssd_gc=False."
            )
        },
    )
    gc_lognormal_sigma: float = field(
        default=1.0,
        metadata={
            "help": (
                "Lognormal GC stall sigma in log-space ms; tail-thickness knob. "
                "Inert while enable_ssd_gc=False."
            )
        },
    )
    gc_extreme_stall_ms: float = field(
        default=0.0,
        metadata={
            "help": (
                "Extreme (long-tail) stall magnitude M in ms for "
                "gc_stall_mode='mixture': with probability "
                "gc_extreme_probability, a single load I/O is served with "
                "total stall M (includes the normal stall). Inert unless "
                "gc_stall_mode='mixture'."
            )
        },
    )
    gc_extreme_probability: float = field(
        default=0.0,
        metadata={
            "help": (
                "Probability p in (0, 1) that a single load I/O encounters "
                "the extreme stall M under gc_stall_mode='mixture' (SSD "
                "p99.95 long-tail semantics). GC pass frequency is "
                "controlled separately by gc_trigger_mode. Inert unless "
                "gc_stall_mode='mixture'."
            )
        },
    )
    gc_random_seed: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "RNG seed for GC stall sampling. None uses a fixed default "
                "(42 + domain_id) so runs are reproducible by default."
            )
        },
    )
    gc_max_consecutive_passes: int = field(
        default=0,
        metadata={
            "help": (
                "Upper bound on consecutive (chained) GC passes. 0 = unlimited "
                "(defensive knob against runaway chained fire)."
            )
        },
    )
    # ------------------------------------------------------------------
    # SSD GC theory parameter source (M4; default off keeps the explicit
    # path byte-identical. See docs/roadmap/ssd-gc-theory-mode-design.md).
    # ------------------------------------------------------------------
    gc_parameter_source: str = field(
        default="explicit",
        metadata={
            "help": (
                "GC parameter source: 'explicit' uses the gc_* fields as "
                "given; 'theory' derives threshold/stall/degraded-ratio from "
                "SSD capacity, theoretical peak bandwidth and the gc_theory_* "
                "assumptions (see docs/roadmap/ssd-gc-theory-mode-design.md)."
            ),
            "choices": ["explicit", "theory"],
        },
    )
    gc_theory_fill_ratio: float = field(
        default=0.8,
        metadata={
            "help": (
                "Theory-mode cache-region fill ratio u in (0, 1) (valid KV "
                "bytes / SSD capacity). Drives WA = 1/(1-u) when "
                "write_amplification is not configured."
            )
        },
    )
    gc_theory_gc_bandwidth_fraction: float = field(
        default=0.35,
        metadata={
            "help": (
                "Theory-mode fraction c in (0, 1] of effective SSD bandwidth "
                "consumed by GC copy while a pass is active; degraded-ratio "
                "r = max(1-c, 0.01) is derived from it."
            )
        },
    )
    gc_theory_pass_budget_mib: float = field(
        default=64.0,
        metadata={
            "help": (
                "Theory-mode per-pass copy budget B_gc in MiB for "
                "write_volume/periodic triggers; stall base = B_gc / copy_bw."
            )
        },
    )
    gc_occupancy_high_watermark: float = field(
        default=0.8,
        metadata={
            "help": (
                "Occupancy trigger high watermark in (0, 1): a GC pass fires "
                "when the cache-domain SSD usage reaches this ratio."
            )
        },
    )
    gc_occupancy_low_watermark: float = field(
        default=0.5,
        metadata={
            "help": (
                "Occupancy trigger low watermark in (0, high): per-pass "
                "reclaim budget B_gc = (high - low) x capacity; the pass "
                "re-arms after B_gc bytes of new stores."
            )
        },
    )
    # ------------------------------------------------------------------
    # RPS (remote pooled storage) tier: a cross-domain shared storage pool
    # behind an L1 switch. Each server aggregates N SSDs; transfers traverse
    # the server pool and the switch as serial resources (dual ledgers).
    # See docs/roadmap/rps-multi-level-cache-design.md.
    # ------------------------------------------------------------------
    rps_ssds_per_server: int = field(
        default=0,
        metadata={
            "help": (
                "SSDs per storage server. > 0 enables the RPS tier "
                "(0 = disabled, default)."
            )
        },
    )
    rps_num_servers: int = field(
        default=1,
        metadata={
            "help": "Number of storage servers in the shared RPS pool."
        },
    )
    rps_per_ssd_capacity_gb: float = field(
        default=65536.0,
        metadata={
            "help": (
                "Per-SSD capacity in GiB (default 65536.0 = 64 TB). Server "
                "capacity = rps_ssds_per_server x per-SSD capacity; cluster "
                "total = rps_num_servers x server capacity."
            )
        },
    )
    rps_per_ssd_read_bandwidth_gbps: float = field(
        default=320.0,
        metadata={
            "help": (
                "Per-SSD theoretical read bandwidth in Gbps "
                "(default 320.0 = 40 GB/s; note B, not b)."
            )
        },
    )
    rps_per_ssd_write_bandwidth_gbps: float = field(
        default=160.0,
        metadata={
            "help": (
                "Per-SSD theoretical write bandwidth in Gbps "
                "(default 160.0 = 20 GB/s)."
            )
        },
    )
    rps_per_ssd_read_latency_ms: float = field(
        default=0.2,
        metadata={"help": "Per-SSD read fixed latency in milliseconds."},
    )
    rps_per_ssd_write_latency_ms: float = field(
        default=0.2,
        metadata={"help": "Per-SSD write fixed latency in milliseconds."},
    )
    rps_pooling_efficiency: float = field(
        default=1.0,
        metadata={
            "help": (
                "Aggregated-pool bandwidth factor in (0, 1] applied to "
                "'SSDs x per-SSD bandwidth' (1.0 = linear aggregation)."
            )
        },
    )
    rps_io_mode: str = field(
        default="staged",
        metadata={
            "help": (
                "RPS I/O transport: 'staged' (RPS->CPU->GPU loads with CPU "
                "copy promotion, default) or 'rdma' (single-segment direct "
                "reads/writes, no CPU copy; requires enable_async_load=True)."
            ),
            "choices": ["staged", "rdma"],
        },
    )
    rps_server_assignment: str = field(
        default="domain",
        metadata={
            "help": (
                "Request->RPS server policy: 'domain' (default; domain_id % "
                "num_servers), 'session_hash', or 'round_robin'."
            ),
            "choices": ["domain", "session_hash", "round_robin"],
        },
    )
    rps_network_latency_ms: float = field(
        default=0.05,
        metadata={
            "help": "Fixed network latency per RPS network segment in ms."
        },
    )
    l1_switch_bandwidth_gbps: float = field(
        default=30000.0,
        metadata={
            "help": (
                "L1 switch aggregate theoretical bandwidth in Gbps (default "
                "30000.0; keep >= server-pool read aggregate for balanced "
                "configs)."
            )
        },
    )
    l1_switch_efficiency: float = field(
        default=0.8,
        metadata={
            "help": (
                "Switch effective-bandwidth factor in (0, 1] applied on top "
                "of the global bandwidth_efficiency."
            )
        },
    )
    rps_buffer_pool_mb: float = field(
        default=128.0,
        metadata={
            "help": (
                "Per-domain RDMA registered buffer pool in MiB (default "
                "128); caps concurrent in-flight RPS bytes in rdma mode, "
                "larger transfers are chunked serially."
            )
        },
    )
    rps_chunk_size_mb: float = field(
        default=0.0,
        metadata={
            "help": (
                "Explicit RPS rdma chunk size in MiB. 0 = chunk at "
                "rps_buffer_pool_mb."
            )
        },
    )
    rps_alignment_bytes: int = field(
        default=4096,
        metadata={
            "help": (
                "RPS rdma alignment (power of two >= 512); quantizes "
                "transfer size for duration modeling only."
            )
        },
    )
    enable_rps_gc: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable per-server RPS GC long-tail latency simulation "
                "(reuses the gc_* parameter family). Requires RPS enabled "
                "and enable_async_load=True."
            )
        },
    )
    # ------------------------------------------------------------------
    # Analytical layerwise LOAD / RECOMPUTE experiment controls.
    #
    # These fields are deliberately separate from the legacy ``enable_rps_gc``
    # service model.  The experiment model uses a deterministic per-request /
    # per-layer Bernoulli sequence and applies the GC arm on top of the
    # normal per-RDMA-chunk fixed latency.  The analytical experiment enables
    # per-chunk charging so a larger layer payload exposes more tail I/Os.
    # ------------------------------------------------------------------
    rps_analytic_gc_enabled: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable the analytical per-layer RPS GC sequence used by the "
                "layerwise LOAD/RECOMPUTE experiment."
            )
        },
    )
    rps_analytic_gc_probability: float = field(
        default=0.0,
        metadata={
            "help": "True-GC probability for each request/layer in the analytical experiment.",
        },
    )
    rps_analytic_gc_latency_ms: float = field(
        default=0.065,
        metadata={
            "help": "SSD tail latency arm in milliseconds (the normal arm is rps_per_ssd_read_latency_ms).",
        },
    )
    rps_analytic_predictor_recall: float = field(
        default=0.68,
        metadata={
            "help": "Probability that the analytical predictor recognizes a true GC layer.",
        },
    )
    rps_analytic_gc_seed: int = field(
        default=0,
        metadata={
            "help": "Seed for the deterministic true-GC request/layer sequence.",
        },
    )
    rps_analytic_predictor_seed: int = field(
        default=0,
        metadata={
            "help": "Independent seed for the analytical predictor recognition sequence.",
        },
    )
    rps_analytic_fixed_latency_per_chunk: bool = field(
        default=False,
        metadata={
            "help": (
                "Charge normal RPS fixed latency and analytical GC tail "
                "latency once per registered RDMA chunk in the analytical "
                "layerwise path."
            )
        },
    )

    def __post_init__(self) -> None:
        _require_non_negative(self.cpu_capacity_gb, "cpu_capacity_gb")
        _require_non_negative(self.ssd_capacity_gb, "ssd_capacity_gb")
        if self.eviction_policy not in ("lru",):
            raise ValueError(
                f"eviction_policy must be one of ('lru',), got {self.eviction_policy!r}"
            )
        _require_positive(self.store_threshold, "store_threshold")
        _require_positive(self.blocks_per_transfer, "blocks_per_transfer")
        _require_positive(self.load_pipeline_depth, "load_pipeline_depth")
        if self.load_compute_interference_factor < 0.0 or (
            self.load_compute_interference_factor > 1.0
        ):
            raise ValueError(
                "load_compute_interference_factor must be in [0, 1], "
                f"got {self.load_compute_interference_factor}"
            )
        if self.enable_layerwise_load and not self.enable_async_load:
            raise ValueError(
                "enable_layerwise_load=True requires enable_async_load=True"
            )
        _require_positive(self.gpu_to_cpu_bandwidth_gbps, "gpu_to_cpu_bandwidth_gbps")
        _require_non_negative(self.gpu_to_cpu_latency_ms, "gpu_to_cpu_latency_ms")
        _require_positive(self.gpu_to_ssd_bandwidth_gbps, "gpu_to_ssd_bandwidth_gbps")
        _require_non_negative(self.gpu_to_ssd_latency_ms, "gpu_to_ssd_latency_ms")
        _require_positive(self.cpu_to_ssd_bandwidth_gbps, "cpu_to_ssd_bandwidth_gbps")
        _require_non_negative(self.cpu_to_ssd_latency_ms, "cpu_to_ssd_latency_ms")
        if self.ssd_io_mode not in ("staged", "gds"):
            raise ValueError(
                "ssd_io_mode must be one of ('staged', 'gds'), "
                f"got {self.ssd_io_mode!r}"
            )
        if self.ssd_io_mode == "gds":
            if self.ssd_capacity_gb <= 0:
                raise ValueError(
                    "ssd_io_mode='gds' requires ssd_capacity_gb > 0 "
                    "(GDS is a transport mode of the SSD tier); "
                    f"got ssd_capacity_gb={self.ssd_capacity_gb}"
                )
            if not self.enable_async_load:
                raise ValueError(
                    "ssd_io_mode='gds' requires enable_async_load=True "
                    "(GDS is modeled on the event-driven async path)"
                )
            if not self.gds_supported and not self.gds_fallback_to_staged:
                raise ValueError(
                    "ssd_io_mode='gds' with gds_supported=False requires "
                    "gds_fallback_to_staged=True (no fallback path)"
                )
        _require_positive(self.gds_read_bandwidth_gbps, "gds_read_bandwidth_gbps")
        _require_positive(self.gds_write_bandwidth_gbps, "gds_write_bandwidth_gbps")
        _require_non_negative(self.gds_read_latency_ms, "gds_read_latency_ms")
        _require_non_negative(self.gds_write_latency_ms, "gds_write_latency_ms")
        if (
            self.gds_alignment_bytes < 512
            or (self.gds_alignment_bytes & (self.gds_alignment_bytes - 1)) != 0
        ):
            raise ValueError(
                "gds_alignment_bytes must be a power of two >= 512, "
                f"got {self.gds_alignment_bytes}"
            )
        _require_positive(self.gds_buffer_pool_mb, "gds_buffer_pool_mb")
        _require_non_negative(self.gds_chunk_size_mb, "gds_chunk_size_mb")
        _require_at_least_one(self.compression_ratio, "compression_ratio")
        _require_positive(self.cache_domains_per_replica, "cache_domains_per_replica")
        if self.cache_domain_assignment not in (
            "replica",
            "session_hash",
            "round_robin",
        ):
            raise ValueError(
                "cache_domain_assignment must be one of "
                "('replica', 'session_hash', 'round_robin'), "
                f"got {self.cache_domain_assignment!r}"
            )
        if (
            self.cache_domain_assignment == "replica"
            and self.cache_domains_per_replica != 1
        ):
            raise ValueError(
                "cache_domain_assignment='replica' requires "
                "cache_domains_per_replica=1 (one domain per replica); "
                f"got cache_domains_per_replica={self.cache_domains_per_replica}"
            )
        if self.bandwidth_efficiency <= 0 or self.bandwidth_efficiency > 1.0:
            raise ValueError(
                "bandwidth_efficiency must be in (0, 1], "
                f"got {self.bandwidth_efficiency}"
            )
        if self.enable_ssd_gc:
            if self.ssd_capacity_gb <= 0:
                raise ValueError(
                    "enable_ssd_gc=True requires ssd_capacity_gb > 0"
                )
            if not self.enable_async_load:
                raise ValueError(
                    "enable_ssd_gc=True requires enable_async_load=True "
                    "(GC is modeled on the event-driven async path)"
                )
        if self.gc_trigger_mode not in (
            "write_volume",
            "periodic",
            "occupancy",
            "off",
        ):
            raise ValueError(
                "gc_trigger_mode must be one of ('write_volume', 'periodic', "
                f"'occupancy', 'off'), got {self.gc_trigger_mode!r}"
            )
        if self.gc_trigger_mode == "periodic" and self.gc_interval_sec <= 0:
            raise ValueError(
                "gc_trigger_mode='periodic' requires gc_interval_sec > 0"
            )
        _require_non_negative(self.gc_trigger_write_gb, "gc_trigger_write_gb")
        _require_non_negative(self.overprovisioning_ratio, "overprovisioning_ratio")
        _require_non_negative(self.write_amplification, "write_amplification")
        if self.gc_service_policy not in ("degraded_bandwidth", "full_block"):
            raise ValueError(
                "gc_service_policy must be one of ('degraded_bandwidth', "
                f"'full_block'), got {self.gc_service_policy!r}"
            )
        if self.gc_degraded_bandwidth_ratio <= 0 or (
            self.gc_degraded_bandwidth_ratio > 1.0
        ):
            raise ValueError(
                "gc_degraded_bandwidth_ratio must be in (0, 1], "
                f"got {self.gc_degraded_bandwidth_ratio}"
            )
        if self.gc_priority_policy not in ("reads_first", "fifo"):
            raise ValueError(
                "gc_priority_policy must be one of ('reads_first', 'fifo'), "
                f"got {self.gc_priority_policy!r}"
            )
        if self.gc_stall_mode not in (
            "structured_jitter",
            "lognormal",
            "mixture",
        ):
            raise ValueError(
                "gc_stall_mode must be one of ('structured_jitter', "
                f"'lognormal', 'mixture'), got {self.gc_stall_mode!r}"
            )
        if self.gc_stall_mode == "structured_jitter" and (
            self.gc_copy_bandwidth_gbps <= 0
        ):
            raise ValueError(
                "gc_stall_mode='structured_jitter' requires "
                "gc_copy_bandwidth_gbps > 0"
            )
        _require_non_negative(self.gc_copy_bandwidth_gbps, "gc_copy_bandwidth_gbps")
        _require_non_negative(self.gc_fixed_overhead_ms, "gc_fixed_overhead_ms")
        _require_non_negative(self.gc_valid_ratio, "gc_valid_ratio")
        _require_non_negative(self.gc_extreme_stall_ms, "gc_extreme_stall_ms")
        _require_non_negative(
            self.gc_extreme_probability, "gc_extreme_probability"
        )
        if self.gc_stall_mode == "mixture":
            if self.gc_extreme_stall_ms <= 0:
                raise ValueError(
                    "gc_stall_mode='mixture' requires "
                    "gc_extreme_stall_ms > 0"
                )
            if not 0.0 < self.gc_extreme_probability < 1.0:
                raise ValueError(
                    "gc_stall_mode='mixture' requires "
                    "0 < gc_extreme_probability < 1"
                )
        if self.gc_lognormal_sigma <= 0:
            raise ValueError(
                "gc_lognormal_sigma must be > 0, "
                f"got {self.gc_lognormal_sigma}"
            )
        if not 0.0 <= self.gc_phase_offset < 1.0:
            raise ValueError(
                "gc_phase_offset must be in [0, 1), "
                f"got {self.gc_phase_offset}"
            )
        _require_non_negative(
            self.gc_max_consecutive_passes, "gc_max_consecutive_passes"
        )
        if self.gc_parameter_source not in ("explicit", "theory"):
            raise ValueError(
                "gc_parameter_source must be one of ('explicit', 'theory'), "
                f"got {self.gc_parameter_source!r}"
            )
        if not 0.0 < self.gc_theory_fill_ratio < 1.0:
            raise ValueError(
                "gc_theory_fill_ratio must be in (0, 1), "
                f"got {self.gc_theory_fill_ratio}"
            )
        if self.gc_theory_gc_bandwidth_fraction <= 0.0 or (
            self.gc_theory_gc_bandwidth_fraction > 1.0
        ):
            raise ValueError(
                "gc_theory_gc_bandwidth_fraction must be in (0, 1], "
                f"got {self.gc_theory_gc_bandwidth_fraction}"
            )
        _require_positive(
            self.gc_theory_pass_budget_mib, "gc_theory_pass_budget_mib"
        )
        if not 0.0 < self.gc_occupancy_low_watermark < 1.0:
            raise ValueError(
                "gc_occupancy_low_watermark must be in (0, 1), "
                f"got {self.gc_occupancy_low_watermark}"
            )
        if not (
            self.gc_occupancy_low_watermark
            < self.gc_occupancy_high_watermark
            < 1.0
        ):
            raise ValueError(
                "gc_occupancy_high_watermark must satisfy "
                "low < high < 1, got high="
                f"{self.gc_occupancy_high_watermark}, low="
                f"{self.gc_occupancy_low_watermark}"
            )
        # ------------------------------------------------------------------
        # RPS (remote pooled storage) tier validation.
        # ------------------------------------------------------------------
        _require_non_negative(self.rps_ssds_per_server, "rps_ssds_per_server")
        _require_positive(self.rps_num_servers, "rps_num_servers")
        _require_positive(
            self.rps_per_ssd_capacity_gb, "rps_per_ssd_capacity_gb"
        )
        _require_positive(
            self.rps_per_ssd_read_bandwidth_gbps,
            "rps_per_ssd_read_bandwidth_gbps",
        )
        _require_positive(
            self.rps_per_ssd_write_bandwidth_gbps,
            "rps_per_ssd_write_bandwidth_gbps",
        )
        _require_non_negative(
            self.rps_per_ssd_read_latency_ms, "rps_per_ssd_read_latency_ms"
        )
        _require_non_negative(
            self.rps_per_ssd_write_latency_ms, "rps_per_ssd_write_latency_ms"
        )
        if not 0.0 < self.rps_pooling_efficiency <= 1.0:
            raise ValueError(
                "rps_pooling_efficiency must be in (0, 1], "
                f"got {self.rps_pooling_efficiency}"
            )
        if self.rps_io_mode not in ("staged", "rdma"):
            raise ValueError(
                "rps_io_mode must be one of ('staged', 'rdma'), "
                f"got {self.rps_io_mode!r}"
            )
        if self.rps_server_assignment not in (
            "domain",
            "session_hash",
            "round_robin",
        ):
            raise ValueError(
                "rps_server_assignment must be one of "
                "('domain', 'session_hash', 'round_robin'), "
                f"got {self.rps_server_assignment!r}"
            )
        _require_non_negative(
            self.rps_network_latency_ms, "rps_network_latency_ms"
        )
        _require_positive(
            self.l1_switch_bandwidth_gbps, "l1_switch_bandwidth_gbps"
        )
        if not 0.0 < self.l1_switch_efficiency <= 1.0:
            raise ValueError(
                "l1_switch_efficiency must be in (0, 1], "
                f"got {self.l1_switch_efficiency}"
            )
        _require_positive(self.rps_buffer_pool_mb, "rps_buffer_pool_mb")
        _require_non_negative(self.rps_chunk_size_mb, "rps_chunk_size_mb")
        _require_non_negative(
            self.rps_analytic_gc_probability,
            "rps_analytic_gc_probability",
        )
        if self.rps_analytic_gc_probability > 1.0:
            raise ValueError(
                "rps_analytic_gc_probability must be in [0, 1], "
                f"got {self.rps_analytic_gc_probability}"
            )
        _require_non_negative(
            self.rps_analytic_gc_latency_ms,
            "rps_analytic_gc_latency_ms",
        )
        if not 0.0 <= self.rps_analytic_predictor_recall <= 1.0:
            raise ValueError(
                "rps_analytic_predictor_recall must be in [0, 1], "
                f"got {self.rps_analytic_predictor_recall}"
            )
        if (
            self.rps_alignment_bytes < 512
            or (self.rps_alignment_bytes & (self.rps_alignment_bytes - 1)) != 0
        ):
            raise ValueError(
                "rps_alignment_bytes must be a power of two >= 512, "
                f"got {self.rps_alignment_bytes}"
            )
        rps_enabled = self.rps_ssds_per_server > 0
        if self.rps_io_mode == "rdma":
            if not rps_enabled:
                raise ValueError(
                    "rps_io_mode='rdma' requires rps_ssds_per_server > 0 "
                    "(rdma is a transport mode of the RPS tier)"
                )
            if not self.enable_async_load:
                raise ValueError(
                    "rps_io_mode='rdma' requires enable_async_load=True "
                    "(rdma is modeled on the event-driven async path)"
                )
        if self.enable_rps_gc:
            if not rps_enabled:
                raise ValueError(
                    "enable_rps_gc=True requires rps_ssds_per_server > 0"
                )
            if not self.enable_async_load:
                raise ValueError(
                    "enable_rps_gc=True requires enable_async_load=True "
                    "(GC is modeled on the event-driven async path)"
                )

    @classmethod
    def get_type(cls) -> MultiLevelCacheType:
        return MultiLevelCacheType.ANALYTICAL
