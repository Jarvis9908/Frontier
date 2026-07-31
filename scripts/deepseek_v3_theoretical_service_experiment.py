#!/usr/bin/env python3
"""Theory-only DeepSeek-V3 SSD/GC service experiment.

This is deliberately a transparent analytical DES, not a replacement for a
hardware profile.  It combines the checked-in DeepSeek-V3 shape, peak NPU/HBM
and fabric bandwidth, a roofline compute bound, per-drive FIFO IO, asynchronous
KV stores, and stochastic GC.  It produces *conditional* service-level results
for the question this repository is studying: can GC destroy layer-wise KV-load
overlap, and under what assumptions does SSD-A help compared with SSD-B?
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "data/config/models/deepseek-v3.json"
TOPOLOGY_PATH = REPO_ROOT / "data/config/hardware/npu_8node_ssd_topology.json"


@dataclass(frozen=True)
class Efficiency:
    """Explicit sustained/peak ratios; they are assumptions, not measurements."""

    name: str
    tensor: float
    hbm: float
    fabric: float
    ssd: float
    host: float


EFFICIENCIES = {
    "pessimistic": Efficiency("pessimistic", 0.30, 0.40, 0.30, 0.50, 0.30),
    "base": Efficiency("base", 0.50, 0.60, 0.50, 0.70, 0.50),
    "optimistic": Efficiency("optimistic", 0.70, 0.80, 0.70, 0.90, 0.70),
}

EP_CAPACITY_MODES = ("independent", "shared_fcfs")


@dataclass(frozen=True)
class StorageProfile:
    name: str
    media: str
    gds: bool
    read_gbps_per_npu: float
    write_gbps_per_npu: float
    gc_write_interval_gb: float
    gc_median_ms: float
    gc_sigma: float


SSD_A = StorageProfile("a_native", "A", True, 20.0, 10.0, 4.0, 1.0, 0.5)
SSD_B = StorageProfile("b_native", "B", False, 7.0, 5.0, 1.0, 5.0, 1.5)


def scenario_profiles() -> dict[str, StorageProfile]:
    """Balanced media × GDS × GC-profile scenarios for attribution."""

    return {
        "a_native": SSD_A,
        "a_no_gds": StorageProfile("a_no_gds", "A", False, 20.0, 10.0, 4.0, 1.0, 0.5),
        "a_with_b_gc": StorageProfile("a_with_b_gc", "A", True, 20.0, 10.0, 1.0, 5.0, 1.5),
        "a_no_gds_with_b_gc": StorageProfile("a_no_gds_with_b_gc", "A", False, 20.0, 10.0, 1.0, 5.0, 1.5),
        "b_native": SSD_B,
        "b_with_gds": StorageProfile("b_with_gds", "B", True, 7.0, 5.0, 1.0, 5.0, 1.5),
        "b_with_a_gc": StorageProfile("b_with_a_gc", "B", False, 7.0, 5.0, 4.0, 1.0, 0.5),
        "b_with_gds_with_a_gc": StorageProfile("b_with_gds_with_a_gc", "B", True, 7.0, 5.0, 4.0, 1.0, 0.5),
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance() -> dict[str, object]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--short"], cwd=REPO_ROOT, text=True).splitlines()
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", ["git metadata unavailable"]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": bool(dirty),
        "git_status_short": dirty,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "invocation": [sys.executable, *sys.argv],
    }


class RooflineDeepSeekV3:
    """Per-NPU DeepSeek-V3 lower-bound model with configurable efficiencies."""

    fp8_tflops = 1890.0
    hbm_gbps = 8000.0
    fabric_gbps = 56.0
    dtype_bytes = 2
    layers = 61
    dense_layers = 3
    attn_tp = 8
    moe_ep = 64

    def __init__(self, efficiency: Efficiency) -> None:
        cfg = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        self.efficiency = efficiency
        self.hidden = int(cfg["hidden_size"])
        self.q_lora = int(cfg["q_lora_rank"])
        self.kv_lora = int(cfg["kv_lora_rank"])
        self.qk_dim = int(cfg["qk_nope_head_dim"]) + int(cfg["qk_rope_head_dim"])
        self.v_dim = int(cfg["v_head_dim"])
        self.heads = int(cfg["num_attention_heads"])
        self.moe_intermediate = int(cfg["moe_intermediate_size"])
        self.dense_intermediate = int(cfg["intermediate_size"])
        self.topk = int(cfg["num_experts_per_tok"])

    @property
    def kv_bytes_per_token(self) -> int:
        # MLA latent + RoPE key per layer; one TP-rank cache head is materialized.
        return self.layers * (self.kv_lora + int(self.qk_dim - 128)) * self.dtype_bytes

    def _roofline_ms(self, flops: float, hbm_bytes: float) -> float:
        tensor = self.fp8_tflops * self.efficiency.tensor * 1e12
        hbm = self.hbm_gbps * self.efficiency.hbm * 1e9
        return max(flops / tensor, hbm_bytes / hbm) * 1000.0

    def _fabric_ms(self, bytes_: float, participants: int) -> float:
        if participants <= 1 or bytes_ <= 0:
            return 0.0
        # Ring-equivalent traffic lower bound. No launch latency is invented.
        ring_factor = 2.0 * (participants - 1) / participants
        return ring_factor * bytes_ / (self.fabric_gbps * self.efficiency.fabric * 1e9) * 1000.0

    def attention_layer_ms(self, new_tokens: int, context_tokens: int) -> float:
        tokens = max(1, int(new_tokens))
        context = max(tokens, int(context_tokens))
        q_out = self.heads * self.qk_dim
        kv_out = self.heads * (self.qk_dim + self.v_dim)
        projection_weights = self.hidden * self.q_lora + self.q_lora * q_out + self.hidden * self.kv_lora + self.kv_lora * kv_out + self.heads * self.v_dim * self.hidden
        projection_flops = 2.0 * tokens * projection_weights / self.attn_tp
        # Causal attention is quadratic over the prefill chunk/context.  MLA
        # attention uses the compressed KV latent plus the RoPE component.
        attention_flops = 2.0 * tokens * context * self.heads * (self.kv_lora + int(self.qk_dim - 128)) / self.attn_tp
        weights = projection_weights * self.dtype_bytes / self.attn_tp
        activations = tokens * self.hidden * self.dtype_bytes * 8.0 / self.attn_tp
        tp_bytes = tokens * self.hidden * self.dtype_bytes
        return self._roofline_ms(projection_flops + attention_flops, weights + activations) + self._fabric_ms(tp_bytes, self.attn_tp)

    def ffn_layer_ms(self, new_tokens: int, *, moe: bool) -> float:
        tokens = max(1, int(new_tokens))
        if not moe:
            weights = 3.0 * self.hidden * self.dense_intermediate
            flops = 2.0 * tokens * weights / self.attn_tp
            return self._roofline_ms(flops, weights * self.dtype_bytes / self.attn_tp)

        # One NPU's expected routed-expert work is top-k / EP.  The shared
        # expert is replicated in this simplified TP=1 configuration.
        routed_tokens = tokens * self.topk / self.moe_ep
        routed_weights = 3.0 * self.hidden * self.moe_intermediate
        shared_weights = 3.0 * self.hidden * self.moe_intermediate
        flops = 2.0 * routed_tokens * routed_weights + 2.0 * tokens * shared_weights
        hbm_bytes = (routed_weights + shared_weights) * self.dtype_bytes
        ep_bytes = 2.0 * tokens * self.hidden * self.dtype_bytes
        return self._roofline_ms(flops, hbm_bytes) + self._fabric_ms(ep_bytes, self.moe_ep)

    def layer_windows_ms(self, new_tokens: int, context_tokens: int) -> list[float]:
        attn = self.attention_layer_ms(new_tokens, context_tokens)
        return [attn + self.ffn_layer_ms(new_tokens, moe=index >= self.dense_layers) for index in range(self.layers)]

    def shared_ep_service_ms(self, new_tokens: int) -> float:
        """Aggregate EP64 expert service demand for one request.

        This excludes attention and the first three dense FFN layers.  It is
        used by the ``shared_fcfs`` capacity envelope to prevent eight
        attention-DP groups from each consuming a full EP64 domain
        independently.
        """

        moe_layers = self.layers - self.dense_layers
        return moe_layers * self.ffn_layer_ms(new_tokens, moe=True)


class Drive:
    """One physical SSD: FIFO media serialization plus post-write GC windows."""

    def __init__(self, profile: StorageProfile, efficiency: Efficiency, seed: int, gc_enabled: bool) -> None:
        self.profile = profile
        self.efficiency = efficiency
        self.gc_enabled = gc_enabled
        self.rng = np.random.default_rng(seed)
        self.free_at_ms = 0.0
        self.written_bytes = 0.0
        self.next_gc_bytes = profile.gc_write_interval_gb * 1e9
        self.gc_passes = 0
        self.gc_windows: list[tuple[float, float]] = []

    def _service_ms(self, bytes_: float, *, write: bool) -> float:
        bw = self.profile.write_gbps_per_npu if write else self.profile.read_gbps_per_npu
        eta = self.efficiency.ssd
        if not self.profile.gds:
            # CPU staging is serial for this path; its own bandwidth is a
            # second service segment, not an unmeasured fixed penalty.
            host_ms = bytes_ / (56.0 * self.efficiency.host * 1e9) * 1000.0
        else:
            host_ms = 0.0
        return bytes_ / (bw * eta * 1e9) * 1000.0 + host_ms

    def issue(self, at_ms: float, bytes_: float, *, write: bool) -> tuple[float, float, float, float]:
        start = max(at_ms, self.free_at_ms)
        queue_wait = max(0.0, self.free_at_ms - at_ms)
        service = self._service_ms(bytes_, write=write)
        end = start + service
        self.free_at_ms = end
        # Attribute only the part of waiting that overlaps an actual GC window;
        # regular FIFO wait stays in queue_wait but is not mislabeled as GC.
        gc_wait = sum(
            max(0.0, min(start, gc_end) - max(at_ms, gc_start))
            for gc_start, gc_end in self.gc_windows
        )
        return end, queue_wait, service, gc_wait

    def record_completed_write(self, at_ms: float, physical_bytes: float) -> None:
        if not self.gc_enabled:
            return
        self.written_bytes += physical_bytes
        while self.written_bytes >= self.next_gc_bytes:
            # A write has completed, so a full-block GC pass occupies the media
            # after all previously queued IO.  This is intentionally explicit.
            start = max(at_ms, self.free_at_ms)
            stall = float(self.rng.lognormal(math.log(self.profile.gc_median_ms), self.profile.gc_sigma))
            self.free_at_ms = start + stall
            self.gc_windows.append((start, self.free_at_ms))
            self.next_gc_bytes += self.profile.gc_write_interval_gb * 1e9
            self.gc_passes += 1


def percentile(values: Iterable[float], q: float) -> float:
    values = list(values)
    return float(np.quantile(values, q)) if values else 0.0


def generate_workload(*, qps: float, requests: int, seed: int, below_hit_rate: float) -> list[dict[str, int | float]]:
    """Matched-seed Poisson workload with short/medium/long cached prefixes."""

    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1.0 / qps, size=requests)) * 1000.0
    shapes = ((4096, 512, 32, 0.50), (65536, 1024, 64, 0.40), (262144, 2048, 64, 0.10))
    choices = rng.choice(len(shapes), size=requests, p=[shape[3] for shape in shapes])
    rows: list[dict[str, int | float]] = []
    for index, choice in enumerate(choices):
        cached, new, decode, _ = shapes[int(choice)]
        rows.append({
            "request_id": index,
            "arrived_at_ms": float(arrivals[index]),
            "cached_tokens": cached if rng.random() < below_hit_rate else 0,
            "new_prefill_tokens": new,
            "decode_tokens": decode,
            "dp_group": index % 8,
        })
    return rows


def simulate(
    *,
    profile: StorageProfile,
    efficiency: Efficiency,
    qps: float,
    requests: int,
    seed: int,
    layerwise: bool,
    gc_enabled: bool,
    below_hit_rate: float,
    ep_capacity_mode: str = "independent",
) -> tuple[pd.DataFrame, dict[str, object]]:
    if ep_capacity_mode not in EP_CAPACITY_MODES:
        raise ValueError(
            f"unsupported ep_capacity_mode={ep_capacity_mode!r}; "
            f"expected one of {EP_CAPACITY_MODES}"
        )
    model = RooflineDeepSeekV3(efficiency)
    drives = [[Drive(profile, efficiency, seed * 1000 + group * 10 + drive, gc_enabled) for drive in range(4)] for group in range(8)]
    npu_free = [0.0] * 8
    shared_ep_free_ms = 0.0
    rows: list[dict[str, object]] = []
    for request in generate_workload(qps=qps, requests=requests, seed=seed, below_hit_rate=below_hit_rate):
        group = int(request["dp_group"])
        arrival = float(request["arrived_at_ms"])
        cached = int(request["cached_tokens"])
        new = int(request["new_prefill_tokens"])
        # The storage tier stores complete per-NPU KV.  A logical shard is
        # striped across four drives; each drive owns two NPU shards, so its
        # physical traffic is 2× the logical bytes but its 40/14 GB/s media
        # maps exactly to the checked-in 20/7 GB/s per-NPU equivalent.
        per_layer_kv = cached * model.kv_bytes_per_token / model.layers
        compute_windows = model.layer_windows_ms(new, cached + new)
        local_compute_ready = max(arrival, npu_free[group])
        ep_service_ms = model.shared_ep_service_ms(new)
        ep_queue_ms = 0.0
        if ep_capacity_mode == "shared_fcfs":
            # Capacity envelope, not a cycle-accurate layer scheduler: each
            # request contributes its aggregate 58-layer expert demand to one
            # arrival-ordered FCFS EP64 server. Using request arrival as the
            # queue timestamp avoids reserving future EP slots out of
            # ready-time order. Attention TP8 work remains DP-local.
            ep_queue_ms = max(0.0, shared_ep_free_ms - arrival)
            ep_service_start = arrival + ep_queue_ms
            shared_ep_free_ms = ep_service_start + ep_service_ms
        compute_start = local_compute_ready + ep_queue_ms
        cursor = compute_start
        raw_io = queue_wait = exposed = hidden = 0.0
        gc_wait = 0.0
        mask_failures = 0
        if not layerwise and cached:
            # No layer-wise prefetch: all KV must arrive before layer 0 begins.
            # Issue per-layer reads at the admission point so physical drive
            # serialization and GC queueing still apply, but no compute window
            # can hide their completion.
            preload_end = arrival
            for _ in compute_windows:
                completions = [drive.issue(arrival, per_layer_kv, write=False) for drive in drives[group]]
                preload_end = max(preload_end, *(value[0] for value in completions))
                raw_io += max(value[2] for value in completions)
                queue_wait += max(value[1] for value in completions)
                gc_wait += max(value[3] for value in completions)
            cursor = max(compute_start, preload_end)
            exposed = max(0.0, preload_end - compute_start)
            mask_failures = len(compute_windows) if exposed > 0.0 else 0
        if layerwise:
            # Layer 0 is loaded at admission.  While layer l computes, layer
            # l+1 is prefetched; a late prefetch gates only the next layer.
            if cached:
                first = [drive.issue(arrival, per_layer_kv, write=False) for drive in drives[group]]
                pending_end = max(value[0] for value in first)
                raw_io += max(value[2] for value in first)
                queue_wait += max(value[1] for value in first)
                gc_wait += max(value[3] for value in first)
            else:
                pending_end = arrival
            cursor = max(compute_start, pending_end)
            exposed += max(0.0, pending_end - compute_start)
            if pending_end > compute_start + 1e-9:
                mask_failures += 1
            for layer, compute_ms in enumerate(compute_windows):
                compute_begin = cursor
                compute_end = compute_begin + compute_ms
                if cached and layer + 1 < len(compute_windows):
                    next_values = [drive.issue(compute_begin, per_layer_kv, write=False) for drive in drives[group]]
                    next_end = max(value[0] for value in next_values)
                    next_service = max(value[2] for value in next_values)
                    raw_io += next_service
                    queue_wait += max(value[1] for value in next_values)
                    gc_wait += max(value[3] for value in next_values)
                    # Only actual transfer overlapping the compute interval is
                    # counted as hidden.  Queue/GC time is never credited.
                    service_start = next_end - next_service
                    hidden += max(0.0, min(compute_end, next_end) - max(compute_begin, service_start))
                    layer_exposed = max(0.0, next_end - compute_end)
                    exposed += layer_exposed
                    if layer_exposed > 1e-9:
                        mask_failures += 1
                    cursor = max(compute_end, next_end)
                else:
                    cursor = compute_end
        else:
            cursor += sum(compute_windows)
        npu_free[group] = cursor
        # Async store begins at prefill completion and never blocks NPU compute.
        write_bytes = new * model.kv_bytes_per_token
        write_completions = [drive.issue(cursor, write_bytes, write=True) for drive in drives[group]]
        for drive, completion in zip(drives[group], write_completions):
            drive.record_completed_write(completion[0], write_bytes * 2.0)
        ttft = cursor - arrival
        rows.append({
            **request,
            "scenario": profile.name,
            "media": profile.media,
            "gds": int(profile.gds),
            "efficiency_case": efficiency.name,
            "gc_enabled": int(gc_enabled),
            "layerwise": int(layerwise),
            "ep_capacity_mode": ep_capacity_mode,
            "ttft_ms": ttft,
            "npu_queue_ms": max(0.0, local_compute_ready - arrival),
            "ep_queue_ms": ep_queue_ms,
            "ep_service_ms": ep_service_ms,
            "compute_ms": sum(compute_windows),
            "raw_io_ms": raw_io,
            "io_queue_wait_ms": queue_wait,
            "gc_blocked_ms": gc_wait,
            "layerwise_hidden_ms": hidden if layerwise else 0.0,
            "exposed_io_ms": exposed if layerwise else raw_io + queue_wait,
            "layerwise_mask_failures": mask_failures,
            "layerwise_mask_failure_rate": mask_failures / model.layers,
            "completed_at_ms": cursor,
        })
    result = pd.DataFrame(rows)
    metadata = {
        "model": {"name": "deepseek-v3", "layers": model.layers, "kv_bytes_per_token_per_npu": model.kv_bytes_per_token},
        "efficiency": asdict(efficiency),
        "storage_profile": asdict(profile),
        "ep_capacity_mode": ep_capacity_mode,
        "ep_capacity_model": (
            "eight independent DP-local compute timelines"
            if ep_capacity_mode == "independent"
            else "single FCFS server for aggregate 58-layer EP64 expert demand"
        ),
        "gc_passes_total": sum(drive.gc_passes for group in drives for drive in group),
    }
    return result, metadata


def summarize(frame: pd.DataFrame) -> dict[str, object]:
    duration_ms = float(frame["completed_at_ms"].max() - frame["arrived_at_ms"].min())
    return {
        "requests": len(frame),
        "ttft_p50_ms": percentile(frame["ttft_ms"], 0.50),
        "ttft_p95_ms": percentile(frame["ttft_ms"], 0.95),
        "ttft_p99_ms": percentile(frame["ttft_ms"], 0.99),
        "ttft_p999_ms": percentile(frame["ttft_ms"], 0.999),
        "throughput_requests_per_second": len(frame) / max(duration_ms / 1000.0, 1e-9),
        "mean_ep_queue_ms": float(frame["ep_queue_ms"].mean()),
        "mean_ep_service_ms": float(frame["ep_service_ms"].mean()),
        "shared_ep_capacity_requests_per_second": (
            1000.0 / max(float(frame["ep_service_ms"].mean()), 1e-9)
        ),
        "ep_queue_request_rate": float((frame["ep_queue_ms"] > 0.0).mean()),
        "mean_exposed_io_ms": float(frame["exposed_io_ms"].mean()),
        "mean_gc_blocked_ms": float(frame["gc_blocked_ms"].mean()),
        "mask_failure_request_rate": float((frame["layerwise_mask_failures"] > 0).mean()),
        "mask_failure_layer_rate": float(frame["layerwise_mask_failure_rate"].mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/deepseek_v3_theoretical_service")
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--qps", default="0.1,0.2,0.4,0.8")
    parser.add_argument("--efficiencies", default="pessimistic,base,optimistic")
    parser.add_argument("--scenarios", default="a_native,b_native")
    parser.add_argument("--layerwise-modes", default="0,1")
    parser.add_argument("--gc-modes", default="0,1")
    parser.add_argument(
        "--ep-capacity-modes",
        default="independent",
        help="Comma-separated capacity envelopes: independent,shared_fcfs.",
    )
    parser.add_argument("--below-hit-rate", type=float, default=0.50)
    parser.add_argument("--gc-stall-scale", type=float, default=1.0)
    parser.add_argument("--gc-write-interval-scale", type=float, default=1.0)
    args = parser.parse_args()
    if args.requests < 100:
        raise SystemExit("--requests must be >= 100 for tail metrics")
    if not 0.0 <= args.below_hit_rate <= 1.0:
        raise SystemExit("--below-hit-rate must be in [0, 1]")
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    qps_values = [float(value) for value in args.qps.split(",") if value.strip()]
    selected_efficiencies = [EFFICIENCIES[value.strip()] for value in args.efficiencies.split(",") if value.strip()]
    profiles = scenario_profiles()
    selected_profiles = [profiles[value.strip()] for value in args.scenarios.split(",") if value.strip()]
    if args.gc_stall_scale <= 0.0 or args.gc_write_interval_scale <= 0.0:
        raise SystemExit("GC scales must be > 0")
    selected_profiles = [
        replace(
            item,
            gc_median_ms=item.gc_median_ms * args.gc_stall_scale,
            gc_write_interval_gb=item.gc_write_interval_gb * args.gc_write_interval_scale,
        )
        for item in selected_profiles
    ]
    layerwise_modes = [bool(int(value)) for value in args.layerwise_modes.split(",") if value.strip()]
    gc_modes = [bool(int(value)) for value in args.gc_modes.split(",") if value.strip()]
    ep_capacity_modes = [
        value.strip()
        for value in args.ep_capacity_modes.split(",")
        if value.strip()
    ]
    invalid_ep_modes = sorted(set(ep_capacity_modes) - set(EP_CAPACITY_MODES))
    if invalid_ep_modes:
        raise SystemExit(
            f"unsupported --ep-capacity-modes values: {invalid_ep_modes}; "
            f"expected {EP_CAPACITY_MODES}"
        )
    if (
        not seeds
        or not qps_values
        or not selected_efficiencies
        or not selected_profiles
        or not ep_capacity_modes
    ):
        raise SystemExit(
            "seeds, qps, efficiencies, scenarios and ep capacity modes "
            "must not be empty"
        )

    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    for efficiency in selected_efficiencies:
        for profile in selected_profiles:
            for gc_enabled in gc_modes:
                for layerwise in layerwise_modes:
                    for qps in qps_values:
                        for seed in seeds:
                            for ep_capacity_mode in ep_capacity_modes:
                                requests_frame, extra = simulate(
                                    profile=profile,
                                    efficiency=efficiency,
                                    qps=qps,
                                    requests=args.requests,
                                    seed=seed,
                                    layerwise=layerwise,
                                    gc_enabled=gc_enabled,
                                    below_hit_rate=args.below_hit_rate,
                                    ep_capacity_mode=ep_capacity_mode,
                                )
                                run_id = (
                                    f"{efficiency.name}_{profile.name}_"
                                    f"ep_{ep_capacity_mode}_gc{int(gc_enabled)}_"
                                    f"lw{int(layerwise)}_qps{qps:g}_seed{seed}"
                                )
                                requests_frame.to_csv(
                                    root / f"{run_id}_requests.csv", index=False
                                )
                                summaries.append({
                                    "run_id": run_id,
                                    "qps": qps,
                                    "seed": seed,
                                    "efficiency_case": efficiency.name,
                                    "scenario": profile.name,
                                    "media": profile.media,
                                    "gds": int(profile.gds),
                                    "gc_enabled": int(gc_enabled),
                                    "layerwise": int(layerwise),
                                    "ep_capacity_mode": ep_capacity_mode,
                                    **extra,
                                    **summarize(requests_frame),
                                })
    summary = pd.DataFrame(summaries)
    summary.to_csv(root / "service_summary.csv", index=False)
    metadata = {
        "status": "theory-only-conditional",
        "ep_capacity_modes": ep_capacity_modes,
        "provenance": provenance(),
        "inputs": {"model": {"path": str(MODEL_PATH), "sha256": sha256(MODEL_PATH)}, "topology": {"path": str(TOPOLOGY_PATH), "sha256": sha256(TOPOLOGY_PATH)}},
        "parameters": {"requests": args.requests, "seeds": seeds, "qps": qps_values, "efficiencies": [item.name for item in selected_efficiencies], "scenarios": [item.name for item in selected_profiles], "layerwise": layerwise_modes, "gc": gc_modes, "below_hit_rate": args.below_hit_rate, "gc_stall_scale": args.gc_stall_scale, "gc_write_interval_scale": args.gc_write_interval_scale},
        "assumption_boundary": "No NPU, fabric, CPU-staging, or SSD-GC measurement was available. All efficiencies and GC profiles are sensitivity assumptions.",
        "artifacts": {"service_summary.csv": sha256(root / "service_summary.csv")},
    }
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        summary.groupby(
            [
                "efficiency_case",
                "scenario",
                "ep_capacity_mode",
                "gc_enabled",
                "layerwise",
                "qps",
            ],
            as_index=False,
        )[
            [
                "ttft_p99_ms",
                "throughput_requests_per_second",
                "mask_failure_layer_rate",
            ]
        ]
        .mean()
        .to_string(index=False)
    )
    print(f"Wrote {len(summary)} runs to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
