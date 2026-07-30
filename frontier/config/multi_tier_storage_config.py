from dataclasses import dataclass, field
from typing import Optional


def _require_positive(value: float | int, field_name: str) -> None:
    if value <= 0:
        raise ValueError(f"{field_name} must be > 0, got {value}")


def _require_non_negative(value: float | int, field_name: str) -> None:
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")


def _require_optional_non_negative(value: Optional[int], field_name: str) -> None:
    if value is not None and value < 0:
        raise ValueError(f"{field_name} must be >= 0 when set, got {value}")


class MultiTierTopology:
    """Multi-tier storage topology constants (string-enum, validated in __post_init__).

    Mirrors the prefix_caching_hash_algo validation style (plain string field + post_init
    check) rather than a BasePolyConfig polymorphism: topology only toggles which tier
    capacity fields are in effect (data switch), not which implementation to dispatch to.
    The true polymorphic dispatch point is gc_service_policy_type (B6), registered in phase 3.

    HBM_DRAM_SSD: three tiers, DRAM acts as the strong gateway between GPU and SSD (C1).
    HBM_SSD: two tiers direct, DRAM tier disabled (dram_capacity_gb must be 0).
    """
    HBM_DRAM_SSD = "hbm_dram_ssd"
    HBM_SSD = "hbm_ssd"
    ALL = (HBM_DRAM_SSD, HBM_SSD)

    # GC service policy constants (B6). Full implementations registered in phase 3.
    GC_SERVICE_FULL_BLOCK = "full_block"
    GC_SERVICE_DEGRADED_BANDWIDTH = "degraded_bandwidth"
    GC_SERVICE_ALL = (GC_SERVICE_FULL_BLOCK, GC_SERVICE_DEGRADED_BANDWIDTH)


# Phase 3 empirical defaults for gc_lognormal_mu/sigma (note #4). mu/sigma are
# log-space ms parameters of the lognormal GC stall distribution. The defaults
# (mu=ln(5), sigma=1.0) are an empirical starting value drawn from public NVMe
# SSD GC stall-latency measurement literature — the median single-stall of
# exp(mu)=5 ms with sigma=1.0 (tail to tens of ms) matches the measured GC
# pause distribution reported in FAST 2013 "Linux Block IO" and Wang et al.'s
# SSD GC latency characterization. They are NOT consumed while enable_gc=False
# (phase 0-2), so the change from the phase-0 placeholders is inert for phase
# 0-2 regression. Phase 3 experiments sweep mu/sigma as mitigation knob (b).
# TODO(calibration): host_link_bandwidth_gbps / *_bandwidth_gbps / capacity values are
# placeholders pending hardware data. Calibrate before phase 2 transport-latency runs.

import math as _math


@dataclass
class MultiTierStorageConfig:
    """Configuration for multi-tier KV cache storage (HBM/DRAM/SSD) + SSD GC simulation.

    Phase 0 models only the configuration schema; no runtime logic. When enable_gc=False
    (the phase 0-2 default), simulation behavior is byte-level identical to the existing
    single-tier GPU KV cache (the regression exit criterion for phase 0). GC / mitigation
    fields are placeholders and are NOT consumed while enable_gc=False (see P0.2).

    See docs/AGENTS.md and memory project-kv-offload-gc-sim-decisions for the full
    decision tree each field maps to (cited inline as (C1)/(B3)/...).
    """

    # --- Tier structure & granularity (C1 / D1) ---
    topology: str = field(
        default=MultiTierTopology.HBM_DRAM_SSD,
        metadata={"help": "Multi-tier topology: 'hbm_dram_ssd' (3-tier, DRAM as strong gateway, C1) "
                          "or 'hbm_ssd' (2-tier direct, DRAM disabled)."},
    )
    blocks_per_chunk: int = field(
        default=1,
        metadata={"help": "Offload chunk size in GPU blocks (D1). A chunk = N gpu blocks; default 1 "
                          "aligns with vLLM offload. Larger chunk reduces bookkeeping but coarsens "
                          "lookup/GC write granularity."},
    )
    kv_cache_dtype_size_bytes: int = field(
        default=2,
        metadata={
            "help": "KV-cache element width used to size HBM/SSD logical blocks. "
            "Use 2 for BF16/FP16 KV and 1 for FP8 KV. This is independent of "
            "the model weight quantization format."
        },
    )

    # --- Per-tier capacity (C2) ---
    dram_capacity_gb: float = field(
        default=0.0,
        metadata={"help": "DRAM (host memory) tier capacity in GB. 0 disables the DRAM tier "
                          "(forces hbm_ssd topology semantics). See C2."},
    )
    ssd_capacity_gb: float = field(
        default=0.0,
        metadata={"help": "SSD tier capacity in GB. 0 disables the SSD tier entirely (no offload). "
                          "SSD GC requires ssd_capacity_gb > 0 and enable_gc=True. See C2."},
    )

    # --- Inter-tier bandwidth (H1.1: DRAM<->SSD segment; HBM<->DRAM segment lives on device SKU) ---
    dram_to_ssd_write_bandwidth_gbps: float = field(
        default=0.0,
        metadata={"help": "DRAM->SSD write bandwidth (NVMe) in GB/s for the store path second "
                          "segment (GPU->DRAM->SSD). Placeholder pending calibration. See H1.1."},
    )
    dram_to_ssd_read_bandwidth_gbps: float = field(
        default=0.0,
        metadata={"help": "SSD->DRAM read bandwidth (NVMe) in GB/s for the load path first segment "
                          "under strong-gateway (C1). Placeholder pending calibration. See H1.1."},
    )
    host_link_bandwidth_gbps_override: float = field(
        default=0.0,
        metadata={"help": "HBM<->DRAM (GPU<->host) DMA bandwidth override in GB/s (H1.1). The "
                          "primary source is the device SKU's host_link_bandwidth_gbps, which is "
                          "a placeholder (0.0) pending hardware calibration and is NOT exposed as "
                          "a CLI flag (SKU-internal). This override lets experiments supply a real "
                          "host-link value via CLI without editing SKU sources: >0 takes "
                          "precedence over the SKU value; <=0 falls back to the SKU value. Without "
                          "this, the store path and non-GDS load path short-circuit to 0 latency "
                          "(host_link=0 -> is_active=False), which would deaden phase-3/4 store-"
                          "driven GC->TPOT experiments."},
    )

    # --- GDS direct path option (P5.4; consumed in phase 2, placeholder in phase 0) ---
    gds_enabled: bool = field(
        default=False,
        metadata={"help": "GDS direct path: load goes SSD->GPU as a single segment (bypassing the "
                          "DRAM gateway). SSD physical path spec, NOT a GC-mitigation knob (P5.4). "
                          "Consumed in phase 2; phase 0: placeholder only."},
    )
    ssd_direct_bandwidth_gbps: float = field(
        default=0.0,
        metadata={"help": "GDS direct SSD<->GPU bandwidth in GB/s, used when gds_enabled=True "
                          "(single-segment load). Placeholder pending calibration. See P5.4."},
    )

    # --- store/load semantics switches (E1 / L1) ---
    offload_prompt_only: bool = field(
        default=True,
        metadata={"help": "Only store prefill KV (vLLM/LMCache default). False also stores decode "
                          "KV so decode-step store can hit GC -> tail hits TPOT (L1). Experiment "
                          "design requires True/False as a control-group dimension."},
    )

    # --- GC segment (B3 / B4 / G1; consumed in phase 3, placeholder in phase 0) ---
    enable_gc: bool = field(
        default=False,
        metadata={"help": "Enable SSD GC tail-latency injection. Phase 0-2 keep False (deterministic "
                          "baseline); phase 3 turns it on. See B1 / B6."},
    )
    gc_op_factor: float = field(
        default=1.0,
        metadata={"help": "Write-threshold factor: threshold = ssd_capacity_gb * gc_op_factor (B3). "
                          "Mitigation knob (a) (P5.3): higher -> lower GC trigger frequency. Phase 0: "
                          "placeholder (controlled via phase3 switches)."},
    )
    ssd_num_devices: int = field(
        default=1,
        metadata={"help": "Number of independent physical SSDs represented by the logical tier."},
    )
    npu_shards_per_ssd: int = field(
        default=1,
        metadata={"help": "Number of accelerator KV shards sharing each physical SSD."},
    )
    ssd_devices_per_dp_group: int = field(
        default=1,
        metadata={"help": "Physical SSDs local to one data-parallel group/node."},
    )
    serialize_ssd_io: bool = field(
        default=False,
        metadata={"help": "Serialize transfers through each SSD's shared media bandwidth."},
    )
    gc_trigger_write_gb: float = field(
        default=0.0,
        metadata={
            "help": "Optional absolute host-write interval between GC passes, in GB. "
            "When >0 this overrides capacity*gc_op_factor. Use this for large "
            "production SSDs where a short simulation cannot write a meaningful "
            "fraction of physical capacity. Must be calibrated from device traces; "
            "0 keeps the legacy capacity-relative threshold."
        },
    )
    gc_lognormal_mu: float = field(
        default=_math.log(5.0),
        metadata={"help": "Lognormal GC stall distribution mu (B4, log-space ms). Median single "
                          "stall = exp(mu) ms. Mitigation knob (b) (P5.3): lower mu -> shorter "
                          "single stall. Default ln(5) (~1.609) -> 5 ms median, drawn from public "
                          "NVMe SSD GC stall-latency measurements (FAST 2013 Linux Block IO; Wang "
                          "et al. SSD GC latency), single-stall typical 1-20 ms with tail tens of "
                          "ms. Inert while enable_gc=False."},
    )
    gc_lognormal_sigma: float = field(
        default=1.0,
        metadata={"help": "Lognormal GC stall distribution sigma (B4) = tail-thickness knob. Higher "
                          "sigma -> fatter tail; sweep sigma to plot tail-vs-degradation. Default "
                          "1.0 from public NVMe SSD GC stall-latency measurements (FAST 2013 Linux "
                          "Block IO; Wang et al. SSD GC latency). Inert while enable_gc=False."},
    )
    gc_random_seed: Optional[int] = field(
        default=None,
        metadata={"help": "RNG seed for GC stall sampling (G1). None -> simulator-default seed. Given "
                          "a seed: bit-level reproducible; vary seed for distribution sampling. Phase 0: "
                          "placeholder (controlled via phase3 switches)."},
    )
    gc_service_policy_type: str = field(
        default=MultiTierTopology.GC_SERVICE_FULL_BLOCK,
        metadata={"help": "GC service policy (B6): 'full_block' (phase-1 default, full blocking) or "
                          "'degraded_bandwidth' (phase-2 upgrade, r = effective/nominal bw). Phase 0: "
                          "placeholder; policy subclasses registered in phase 3."},
    )
    gc_degraded_bandwidth_ratio: float = field(
        default=0.0,
        metadata={"help": "Degraded-bandwidth ratio r for 'degraded_bandwidth' policy (B6 upgrade). "
                          "GC-period effective bw = r * nominal; r=0 is equivalent to full_block. Derived "
                          "from bandwidth data (sweep rate vs nominal). Phase 0: placeholder."},
    )

    # --- Mitigation switches (F1-b/c; consumed in phase 5, placeholder in phase 0) ---
    enable_async_load: bool = field(
        default=False,
        metadata={"help": "Async cross-step KV load (F1-b mitigation). Phase 5. Phase 0: placeholder."},
    )
    enable_store_deferred: bool = field(
        default=False,
        metadata={"help": "Defer store submit to next step (vLLM prepare_store_kv, F1.1 mitigation). "
                          "Phase 5. Phase 0: placeholder."},
    )
    enable_layerwise_load: bool = field(
        default=False,
        metadata={"help": "Layer-wise load/compute overlap (LMCache retrieve_layer, F1-c). "
                          "Reduces effective KV load latency via analytical pipeline model. "
                          "Set layerwise_per_layer_compute_ms > 0 to enable the benefit. "
                          "Phase 5 optional."},
    )
    layerwise_num_layers_override: int = field(
        default=0,
        metadata={"help": "Override layer count for the layerwise overlap formula (F1-c). "
                          "0 = use model_config.num_layers // num_pipeline_stages "
                          "(per-stage layer count, NOT total model layers). "
                          "Set to a positive value for sensitivity experiments or "
                          "to model full-model overlap. "
                          "Phase 5 optional."},
    )
    layerwise_per_layer_compute_ms: float = field(
        default=0.0,
        metadata={"help": "Per-layer compute time in ms for the layerwise overlap pipeline "
                          "(F1-c). Set to the model's single-layer prefill compute latency "
                          "(e.g., total_prefill_ms / num_layers). Typical values: 1-10 ms "
                          "per layer for small models with dummy predictor. "
                          "0 = no overlap benefit (falls back to raw bandwidth latency). "
                          "Sweep this parameter for sensitivity analysis against the "
                          "execution-time predictor's stage duration. "
                          "Phase 5 optional."},
    )
    layerwise_overlap_efficiency: float = field(
        default=1.0,
        metadata={"help": "Pipeline overlap efficiency for layerwise load (F1-c). "
                          "Range [0.0, 1.0]. 1.0 = perfect overlap (backward-compatible "
                          "with the analytical pipeline formula). 0.0 = no overlap "
                          "(equivalent to raw bandwidth-only latency). "
                          "effective = max(per_layer_load, "
                          "total_load - efficiency * (L-1) * min(per_layer_load, per_layer_compute))."},
    )
    disk_io_parallelism: int = field(
        default=1,
        metadata={"help": "Disk concurrent chunk read (LMCache disk_io_threads, P2.1 upgrade). N chunks "
                          "read ~ ceil(N/parallelism) * per-chunk. Phase 5. Phase 0: placeholder."},
    )

    def __post_init__(self) -> None:
        # Topology membership
        if self.topology not in MultiTierTopology.ALL:
            raise ValueError(
                f"MultiTierStorageConfig.topology must be one of {MultiTierTopology.ALL}, "
                f"got {self.topology!r}"
            )
        # GC service policy membership
        if self.gc_service_policy_type not in MultiTierTopology.GC_SERVICE_ALL:
            raise ValueError(
                f"MultiTierStorageConfig.gc_service_policy_type must be one of "
                f"{MultiTierTopology.GC_SERVICE_ALL}, got {self.gc_service_policy_type!r}"
            )
        # Non-negative checks
        _require_non_negative(self.blocks_per_chunk, "blocks_per_chunk")  # 0 = no offload
        _require_positive(
            self.kv_cache_dtype_size_bytes, "kv_cache_dtype_size_bytes"
        )
        _require_non_negative(self.dram_capacity_gb, "dram_capacity_gb")
        _require_non_negative(self.ssd_capacity_gb, "ssd_capacity_gb")
        _require_positive(self.ssd_num_devices, "ssd_num_devices")
        _require_positive(self.npu_shards_per_ssd, "npu_shards_per_ssd")
        _require_positive(
            self.ssd_devices_per_dp_group, "ssd_devices_per_dp_group"
        )
        if self.ssd_num_devices % self.ssd_devices_per_dp_group != 0:
            raise ValueError(
                "ssd_num_devices must be divisible by ssd_devices_per_dp_group"
            )
        _require_non_negative(self.dram_to_ssd_write_bandwidth_gbps, "dram_to_ssd_write_bandwidth_gbps")
        _require_non_negative(self.dram_to_ssd_read_bandwidth_gbps, "dram_to_ssd_read_bandwidth_gbps")
        _require_non_negative(self.host_link_bandwidth_gbps_override, "host_link_bandwidth_gbps_override")
        _require_non_negative(self.ssd_direct_bandwidth_gbps, "ssd_direct_bandwidth_gbps")
        _require_non_negative(self.gc_op_factor, "gc_op_factor")
        _require_non_negative(self.gc_trigger_write_gb, "gc_trigger_write_gb")
        _require_non_negative(self.gc_lognormal_sigma, "gc_lognormal_sigma")
        _require_non_negative(self.gc_degraded_bandwidth_ratio, "gc_degraded_bandwidth_ratio")
        _require_optional_non_negative(self.gc_random_seed, "gc_random_seed")
        if self.disk_io_parallelism < 1:
            raise ValueError(
                f"MultiTierStorageConfig.disk_io_parallelism must be >= 1, got {self.disk_io_parallelism}"
            )
        _require_non_negative(self.layerwise_num_layers_override, "layerwise_num_layers_override")
        _require_non_negative(self.layerwise_per_layer_compute_ms, "layerwise_per_layer_compute_ms")
        # Topology <-> capacity consistency (enforceable in phase 0, deterministic)
        if self.topology == MultiTierTopology.HBM_SSD and self.dram_capacity_gb > 0:
            raise ValueError(
                "MultiTierStorageConfig: hbm_ssd topology requires dram_capacity_gb == 0 "
                "(DRAM tier disabled)"
            )
        # Degraded-bandwidth ratio range
        if self.gc_degraded_bandwidth_ratio > 1.0:
            raise ValueError(
                "MultiTierStorageConfig.gc_degraded_bandwidth_ratio must be in [0, 1], "
                f"got {self.gc_degraded_bandwidth_ratio}"
            )
        # enable_gc prerequisites (phase 0 placeholder guard; phase 3 turns on)
        if self.enable_gc and self.ssd_capacity_gb <= 0:
            raise ValueError(
                "MultiTierStorageConfig.enable_gc=True requires ssd_capacity_gb > 0 "
                "(GC is driven by SSD writes)"
            )
        # layerwise_overlap_efficiency range (phase 5 optional)
        if not (0.0 <= self.layerwise_overlap_efficiency <= 1.0):
            raise ValueError(
                "MultiTierStorageConfig.layerwise_overlap_efficiency must be in [0.0, 1.0], "
                f"got {self.layerwise_overlap_efficiency}"
            )
