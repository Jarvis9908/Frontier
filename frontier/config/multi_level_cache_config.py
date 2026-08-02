from dataclasses import dataclass, field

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

    @classmethod
    def get_type(cls) -> MultiLevelCacheType:
        return MultiLevelCacheType.ANALYTICAL
