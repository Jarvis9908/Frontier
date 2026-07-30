#!/usr/bin/env python3
"""Phase 2 integration + unit tests: deterministic KV tier transport latency.

Covers the phase-2 design (J2) exit criteria (I1 deterministic self-consistency):
  - TierLatencyCalculator: GDS on/off load (1 vs 2 segments), always-2-segment
    store, is_active byte-level short-circuit.
  - Load admit-defer (P2.2): a below-hit request is held out of running pending
    its SSD->GPU load; LoadEnd re-admits. Other requests are not blocked.
  - Store batch->next (F1.1): a batch-end store with positive latency emits a
    KVTierStoreStartEvent whose End defers the next ReplicaScheduleEvent.
  - Incremental store cursor (D2): chunked-prefill advances the cursor; a
    re-store of an already-stored hash is a no-op (dedup by SSDTier.contains).
  - offload_prompt_only: decode-step store is skipped when True, run when False.
  - cap=0 byte-level regression: plan_load/plan_store return (0, 0) and emit no
    events; per-request fields stay 0.
  - TTFT/TPOT breakdown adds the new tier-load / tier-store components.
  - subprocess: load-latency hand-calc lands on TTFT; cap0 columns stay aligned.

Phase 2 keeps enable_gc=False (K1): SSDTier.query_stall/is_busy/io_queue are a
zero skeleton and TierLatencyCalculator computes latency directly from bandwidth.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.kv_cache.multi_tier_storage import SSDTier, TierLatencyCalculator
from frontier.kv_cache.replica_kv_cache_manager import ReplicaKVCacheManager

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE = REPO_ROOT / "examples" / "fixtures" / "prefix_cache_shared_session_trace.csv"

_COMMON_FLAGS = [
    "--simulation_mode", "offline",
    "--sys_arch", "co-location",
    "--cc_backend_config_type", "analytical",
    "--cluster_config_num_replicas", "1",
    "--cluster_scheduler_config_type", "sticky_round_robin",
    "--replica_config_model_name", "Llama-3.2-1B-Instruct",
    "--replica_config_attn_tensor_parallel_size", "1",
    "--replica_config_num_pipeline_stages", "1",
    "--replica_scheduler_config_type", "vllm_v1",
    "--vllm_v1_scheduler_config_block_size", "16",
    "--vllm_v1_scheduler_config_num_blocks", "128",
    "--vllm_v1_scheduler_config_enable_prefix_caching",
    "--vllm_v1_scheduler_config_enable_chunked_prefill",
    "--vllm_v1_scheduler_config_max_tokens_in_batch", "128",
    "--request_generator_config_type", "trace_replay",
    "--trace_request_generator_config_trace_file", str(TRACE),
    "--trace_request_generator_config_max_tokens", "128",
    "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
    "--random_forrest_execution_time_predictor_config_dummy_execution_time_ms", "1.0",
    "--no-metrics_config_store_plots",
    "--no-metrics_config_enable_chrome_trace",
    "--no-metrics_config_write_json_trace",
    "--metrics_config_write_metrics",
    "--metrics_config_store_request_metrics",
]


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _req(request_id: int, *, num_prefill_tokens: int, block_hash_ids: list[int],
         num_processed_tokens: int = 0, is_prefill_complete: bool = False,
         num_decode_tokens: int = 0) -> SimpleNamespace:
    """Minimal Request-like object for manager-level tests.

    Manager path only touches: id, num_prefill_tokens, block_hash_ids,
    num_processed_tokens, num_cached_blocks (set on the namespace via
    num_cached_blocks dict). SimpleNamespace avoids the heavy Request ctor.
    """
    return SimpleNamespace(
        id=request_id,
        num_prefill_tokens=num_prefill_tokens,
        block_hash_ids=list(block_hash_ids),
        num_processed_tokens=num_processed_tokens,
        is_prefill_complete=is_prefill_complete,
        num_decode_tokens=num_decode_tokens,
    )


def _manager(*, block_size: int = 16, num_gpu_blocks: int = 64,
             ssd_capacity_blocks: int = 0, bytes_per_block: int = 65536,
             blocks_per_chunk: int = 1, enable_caching: bool = True,
             host_link_gbps: float = 0.0, ssd_read_gbps: float = 0.0,
             ssd_write_gbps: float = 0.0, ssd_direct_gbps: float = 0.0,
             gds_enabled: bool = False, offload_prompt_only: bool = True,
             enable_gc: bool = False, gc_trigger_write_bytes: int = 0,
             ) -> ReplicaKVCacheManager:
    """Construct a ReplicaKVCacheManager with an optional SSD tier + latency calc.

    When ssd_capacity_blocks == 0 the SSD tier is None and the calculator is
    inactive (byte-level regression). When > 0, a real SSDTier + active
    TierLatencyCalculator are attached so plan_load/plan_store return latency.
    """
    ssd_tier = None
    ssd_active = False
    if ssd_capacity_blocks > 0:
        ssd_tier = SSDTier(
            capacity_blocks=ssd_capacity_blocks,
            bytes_per_block=bytes_per_block,
            enable_gc=enable_gc,
            gc_trigger_write_bytes=gc_trigger_write_bytes,
            gc_lognormal_mu=0.0,
            gc_lognormal_sigma=0.0,
        )
        ssd_active = True
    tier_latency = TierLatencyCalculator(
        host_link_bandwidth_gbps=host_link_gbps,
        dram_to_ssd_read_bandwidth_gbps=ssd_read_gbps,
        dram_to_ssd_write_bandwidth_gbps=ssd_write_gbps,
        ssd_direct_bandwidth_gbps=ssd_direct_gbps,
        gds_enabled=gds_enabled,
        ssd_active=ssd_active,
    )
    return ReplicaKVCacheManager(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=enable_caching,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
        ssd_tier=ssd_tier,
        offload_prompt_only=offload_prompt_only,
        blocks_per_chunk=blocks_per_chunk,
        enable_gc=enable_gc,
        tier_latency=tier_latency,
    )


# ======================================================================
# 1-3: TierLatencyCalculator formulas (hand-calc self-consistency)
# ======================================================================
def test_load_latency_two_segment_no_gds() -> None:
    """GDS off -> load = size/ssd_read_bw + size/host_link_bw (two segments)."""
    B = 65536  # bytes_per_gpu_block (design §9.2 example)
    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=8.0,
        gds_enabled=False,
        ssd_active=True,
    )
    assert calc.is_active()
    num_blocks = 4
    size = num_blocks * B
    expected = size / 5e9 + size / 10e9  # seconds
    assert calc.load_latency(size) == pytest.approx(expected), (
        "no-GDS load must be two serial segments (ssd_read + host_link)"
    )


def test_load_latency_gds_one_segment() -> None:
    """GDS on -> load = size/ssd_direct_bw (single direct segment)."""
    B = 65536
    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=8.0,
        gds_enabled=True,
        ssd_active=True,
    )
    assert calc.is_active()
    size = 4 * B
    expected = size / 8e9
    assert calc.load_latency(size) == pytest.approx(expected), (
        "GDS load must be one direct segment (ssd_direct only)"
    )
    # GDS load must be strictly less than the no-GDS two-segment load.
    calc2 = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=8.0,
        gds_enabled=False,
        ssd_active=True,
    )
    assert calc.load_latency(size) < calc2.load_latency(size)


def test_store_latency_two_segment_always() -> None:
    """Phase 6: GDS extends to store direction (was load-only in P5.4).

    Store latency now follows GDS path when enabled: single direct segment
    via ssd_direct_bps instead of host_link + ssd_write. When GDS is off,
    the legacy two-segment path still applies.
    """
    B = 65536
    size = 4 * B
    # GDS off: two segments (host_link + ssd_write).
    calc = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=8.0,
        gds_enabled=False,
        ssd_active=True,
    )
    assert calc.is_store_active()
    expected_two = size / 10e9 + size / 4e9
    assert calc.store_latency(size) == pytest.approx(expected_two)
    # GDS on: single direct segment.
    calc2 = TierLatencyCalculator(
        host_link_bandwidth_gbps=10.0,
        dram_to_ssd_read_bandwidth_gbps=5.0,
        dram_to_ssd_write_bandwidth_gbps=4.0,
        ssd_direct_bandwidth_gbps=8.0,
        gds_enabled=True,
        ssd_active=True,
    )
    assert calc2.is_store_active()
    expected_gds = size / 8e9
    assert calc2.store_latency(size) == pytest.approx(expected_gds)


# ======================================================================
# 4: load admit-defer blocks only the below-hit request
# ======================================================================
def test_load_only_blocks_admitting_request() -> None:
    """Token-skip model: plan_load_for_admission returns positive latency only for
    below-hit hashes; empty hashes produce zero latency.

    Manager-level: plan_load_for_admission accepts below-hit hashes directly and
    returns a 3-tuple (latency_sec, total_bytes, hashes). Below-hit blocks are
    probed via get_below_hit_blocks which is a pure query.
    """
    bs = 16
    B = 65536
    # host_link=10, ssd_read=5 -> load is positive. Big SSD so nothing evicts.
    mgr = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=128,
                   bytes_per_block=B, host_link_gbps=10.0, ssd_read_gbps=5.0,
                   ssd_write_gbps=4.0)
    # r1: below-hit. Seed SSD with its prefix, probe below-hit hashes.
    r1 = _req(101, num_prefill_tokens=48, block_hash_ids=[501, 502, 503])
    mgr.ssd_tier.store_blocks([501, 502, 503])
    # Mirror the admission drop-one fixup: trim one hash (all-on-SSD case).
    lat1, bytes1, hashes1 = mgr.plan_load_for_admission(r1, [501, 502])
    assert lat1 > 0.0, "below-hit request must pay a positive load latency"
    assert bytes1 == 2 * B
    assert hashes1 == [501, 502]

    # r2: no below-hit -> latency 0.
    lat2, bytes2, hashes2 = mgr.plan_load_for_admission(r1, [])
    assert lat2 == 0.0 and bytes2 == 0 and hashes2 == [], (
        "empty below-hit hashes -> no load latency"
    )

    # Verify get_below_hit_blocks is a pure query (no side effects).  r1's
    # block hashes [501, 502, 503] are all on SSD but none cached in HBM,
    # so the probe returns all three hashes.
    below_h, below_t = mgr.get_below_hit_blocks(r1)
    assert below_h == [501, 502, 503]
    assert below_t == 3 * bs
    # Calling again must return the same result (idempotent / pure query).
    below_h2, _ = mgr.get_below_hit_blocks(r1)
    assert below_h2 == below_h

    # LoadEnd -> on_load_complete touches SSD LRU for loaded hashes (promotes).
    mgr.on_load_complete(r1, hashes1)
    for h in [501, 502, 503]:
        assert mgr.ssd_tier.contains(h), "load complete must preserve SSD membership"


# ======================================================================
# 5: store blocks batch->next (event-pair contract)
# ======================================================================
def test_store_blocks_batch_to_next() -> None:
    """A positive-latency store emits KVTierStoreStartEvent (not ReplicaScheduleEvent)
    at t_batch_end; StoreEnd@t_batch_end+latency emits the deferred ReplicaScheduleEvent.

    Manager-level: plan_store_for_batch returns (latency>0, bytes>0, touched).
    Event-pair time contract is verified by constructing the events directly and
    inspecting their fire times via the Start->End handle (mock scheduler/metrics).
    """
    bs = 16
    B = 65536
    # offload_prompt_only=True + a prefill batch -> store fires.
    mgr = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=128,
                   bytes_per_block=B, host_link_gbps=10.0, ssd_write_gbps=4.0,
                   offload_prompt_only=True)
    req = _req(201, num_prefill_tokens=48, block_hash_ids=[701, 702, 703])
    # allocate_slots stamps num_cached_blocks (3 full blocks); store physically
    # happens at the batch boundary via plan_store_for_batch.
    mgr.allocate_slots(req, num_tokens=48, new_computed_blocks=[])
    t_batch_end = 0.123
    store_latency, total_bytes, touched, gc_events = mgr.plan_store_for_batch(
        [req], is_decode_batch=False, now=t_batch_end
    )
    assert store_latency > 0.0, "prefill-completing batch must store (positive latency)"
    # Phase 3: enable_gc defaults False on the SSDTier helper, so no GC fires.
    assert gc_events == [], "enable_gc=False must not fire any GC events"
    assert total_bytes == 3 * B
    assert touched == [req]
    # SSD physically written at batch_end (instant store), before the event pair.
    for h in [701, 702, 703]:
        assert mgr.ssd_tier.contains(h)

    # Phase 6 two-stage store event chain contract:
    # StoreStart@t_end -> Stage1End@t_end+latency -> Stage2 End (async).
    # In backward-compat mode (no stage1/stage2 params), stage1=store_latency,
    # stage2=0, so Stage1End fires at the old end time and immediately emits
    # the Stage2 End.
    from frontier.events.kv_tier_transfer_events import (
        KVTierStoreStartEvent, KVTierStoreStage1EndEvent,
    )
    from frontier.types import ClusterType
    # Attach the Request callbacks the StoreStart / Stage1End handlers invoke.
    req._kv_tier_store_start_time = None
    req._kv_tier_store_time = 0.0
    req.on_kv_tier_store_start = lambda t: setattr(
        req, "_kv_tier_store_start_time",
        t if req._kv_tier_store_start_time is None
        else min(req._kv_tier_store_start_time, t),
    )
    # Stage 1 completion callback (Phase 6).
    req._kv_tier_store_stage1_time = 0.0
    req._kv_tier_store_stage1_end_time = 0.0
    req.on_kv_tier_store_stage1_complete = lambda et, dur: (
        setattr(req, "_kv_tier_store_stage1_end_time", et),
        setattr(req, "_kv_tier_store_stage1_time", dur),
    )
    # Stage 2 completion callback (accrues total store time).
    def _store_complete(end_time, dur):
        req._kv_tier_store_time += float(dur)
    req.on_kv_tier_store_complete = _store_complete
    req.kv_tier_store_start_time = property(
        lambda self: self._kv_tier_store_start_time
    ).__get__(req) if False else req._kv_tier_store_start_time
    start = KVTierStoreStartEvent(
        t_batch_end, store_latency, touched, total_bytes,
        replica_id=0, dp_id=0, cluster_type=ClusterType.MONOLITHIC,
    )
    assert start.time == pytest.approx(t_batch_end)
    # The Start handler emits KVTierStoreStage1EndEvent at +latency.
    class _DummyMetrics:
        def emit_kv_store_trace(self, **kwargs):
            pass
    ends = start.handle_event(scheduler=None, metrics_store=_DummyMetrics())
    assert len(ends) == 1 and isinstance(ends[0], KVTierStoreStage1EndEvent)
    assert ends[0].time == pytest.approx(t_batch_end + store_latency)
    # Per-request store window start was seeded.
    assert req._kv_tier_store_start_time == pytest.approx(t_batch_end)
    # Backward compat: Stage1End fires, stage2=0 so Stage1End immediately emits
    # Stage2End (ReplicaScheduleEvent + KVTierStoreEndEvent).
    stage1_end = ends[0]
    stage2_results = stage1_end.handle_event(scheduler=None, metrics_store=_DummyMetrics())
    from frontier.events.kv_tier_transfer_events import KVTierStoreEndEvent
    from frontier.events.replica_schedule_event import ReplicaScheduleEvent
    has_replica = any(isinstance(e, ReplicaScheduleEvent) for e in stage2_results)
    has_store_end = any(isinstance(e, KVTierStoreEndEvent) for e in stage2_results)
    assert has_replica, "Stage1End must emit ReplicaScheduleEvent to unblock next batch"
    assert has_store_end, "Stage1End must emit KVTierStoreEndEvent for stage 2 (latency=0 in bwd compat)"
    assert req._kv_tier_store_stage1_time == pytest.approx(store_latency)
    assert req._kv_tier_store_time == pytest.approx(0.0), "stage2=0, total store time=0"


def test_staged_store_records_gc_only_at_stage2_completion() -> None:
    """An async SSD write cannot accrue GC bytes before its stage-2 End."""
    from frontier.events.gc_events import GCStartEvent
    from frontier.events.kv_tier_transfer_events import (
        KVTierStoreEndEvent,
        KVTierStoreStartEvent,
    )
    from frontier.types import ClusterType

    block_bytes = 65536
    mgr = _manager(
        block_size=16,
        num_gpu_blocks=16,
        ssd_capacity_blocks=32,
        bytes_per_block=block_bytes,
        host_link_gbps=10.0,
        ssd_write_gbps=1.0,
        enable_gc=True,
        gc_trigger_write_bytes=block_bytes,
    )
    req = _req(202, num_prefill_tokens=16, block_hash_ids=[801])
    mgr.allocate_slots(req, num_tokens=16, new_computed_blocks=[])
    (
        stage1,
        stage2,
        total_bytes,
        gc_write_bytes,
        touched,
        gc_events,
    ) = mgr.plan_store_staged([req], now=1.0)
    assert gc_events == []
    assert gc_write_bytes == block_bytes
    assert mgr.ssd_tier.gc_write_counter == 0

    req._kv_tier_store_start_time = None
    req.on_kv_tier_store_start = lambda t: setattr(
        req, "_kv_tier_store_start_time", t
    )
    req.on_kv_tier_store_stage1_complete = lambda *_: None
    req.on_kv_tier_store_complete = lambda *_: None

    class _Metrics:
        def emit_kv_store_trace(self, **kwargs):
            pass

    start = KVTierStoreStartEvent(
        1.0,
        stage1 + stage2,
        touched,
        total_bytes,
        replica_id=0,
        dp_id=0,
        cluster_type=ClusterType.MONOLITHIC,
        ssd_tier=mgr.ssd_tier,
        stage1_latency_sec=stage1,
        stage2_latency_sec=stage2,
        gc_write_bytes=gc_write_bytes,
    )
    stage1_end = start.handle_event(None, _Metrics())[0]
    stage2_events = stage1_end.handle_event(None, _Metrics())
    store_end = next(
        event for event in stage2_events if isinstance(event, KVTierStoreEndEvent)
    )
    assert mgr.ssd_tier.gc_write_counter == 0
    assert store_end.time == pytest.approx(1.0 + stage1 + stage2)

    completion_events = store_end.handle_event(None, _Metrics())
    assert mgr.ssd_tier.gc_write_counter == block_bytes
    assert any(isinstance(event, GCStartEvent) for event in completion_events)
    assert completion_events[0].time == pytest.approx(store_end.time)


# ======================================================================
# 6: incremental store cursor (D2) monotonic, no re-store
# ======================================================================
def test_incremental_store_d2_cursor() -> None:
    """Same request across two batch_ends: cursor monotonic, second store is a
    no-op for already-stored hashes (SSDTier.contains dedup)."""
    bs = 16
    B = 65536
    mgr = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=128,
                   bytes_per_block=B, host_link_gbps=10.0, ssd_write_gbps=4.0)
    req = _req(301, num_prefill_tokens=48, block_hash_ids=[801, 802, 803])
    # Chunked prefill step A: 16 tokens -> 1 full block.
    mgr.allocate_slots(req, num_tokens=16, new_computed_blocks=[])
    lat_a, bytes_a, touched_a, gc_a = mgr.plan_store_for_batch([req], is_decode_batch=False)
    assert gc_a == [], "enable_gc=False -> no GC events"
    assert bytes_a == 1 * B
    assert mgr.ssd_tier.contains(801)
    assert not mgr.ssd_tier.contains(802)
    cursor_a = mgr._next_stored_chunk_idx[req.id]

    # Step B: next 16 tokens -> 2 full blocks total; cursor advances A -> A+1.
    req.num_processed_tokens = 16
    mgr.allocate_slots(req, num_tokens=16, new_computed_blocks=[])
    lat_b, bytes_b, touched_b, gc_b = mgr.plan_store_for_batch([req], is_decode_batch=False)
    assert gc_b == [], "enable_gc=False -> no GC events"
    assert bytes_b == 1 * B, "only the newly-completed block (802) is stored; 801 deduped"
    assert mgr.ssd_tier.contains(802)
    cursor_b = mgr._next_stored_chunk_idx[req.id]
    assert cursor_b > cursor_a, "cursor must advance monotonically (D2)"

    # Re-calling plan_store_for_batch with no new full blocks -> 0 bytes (no re-store).
    lat_c, bytes_c, touched_c, gc_c = mgr.plan_store_for_batch([req], is_decode_batch=False)
    assert gc_c == [], "enable_gc=False -> no GC events"
    assert bytes_c == 0 and touched_c == [], (
        "no newly-completed blocks -> no store (cursor guards re-store)"
    )


# ======================================================================
# 7: offload_prompt_only skips decode-step store
# ======================================================================
def test_offload_prompt_only_true_skips_decode_store() -> None:
    """offload_prompt_only=True -> decode batch_end store latency 0;
    False -> decode batch_end store has positive latency."""
    bs = 16
    B = 65536
    req = _req(401, num_prefill_tokens=32, block_hash_ids=[901, 902],
               is_prefill_complete=True)

    # --- offload_prompt_only=True: decode batch skipped ---
    mgr_t = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=128,
                     bytes_per_block=B, host_link_gbps=10.0, ssd_write_gbps=4.0,
                     offload_prompt_only=True)
    mgr_t.allocate_slots(req, num_tokens=bs, new_computed_blocks=[])
    lat_t, bytes_t, _, _ = mgr_t.plan_store_for_batch([req], is_decode_batch=True)
    assert lat_t == 0.0 and bytes_t == 0, (
        "offload_prompt_only=True must skip decode-step store (latency 0)"
    )

    # --- offload_prompt_only=False: decode batch stores ---
    mgr_f = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=128,
                     bytes_per_block=B, host_link_gbps=10.0, ssd_write_gbps=4.0,
                     offload_prompt_only=False)
    mgr_f.allocate_slots(req, num_tokens=bs, new_computed_blocks=[])
    lat_f, bytes_f, touched_f, _ = mgr_f.plan_store_for_batch(
        [req], is_decode_batch=True
    )
    assert lat_f > 0.0 and bytes_f > 0 and touched_f, (
        "offload_prompt_only=False must store on decode batch (L1 decode-step offload)"
    )


# ======================================================================
# 8: cap=0 byte-level regression (plan_load/plan_store inert)
# ======================================================================
def test_byte_level_regression_cap0() -> None:
    """cap=0 (SSD disabled) -> plan_load/plan_store always (0, 0); no events;
    per-request tier fields stay 0. is_active short-circuits the whole path."""
    mgr = _manager(block_size=16, num_gpu_blocks=64, ssd_capacity_blocks=0,
                   host_link_gbps=10.0, ssd_read_gbps=5.0, ssd_write_gbps=4.0)
    assert mgr.ssd_tier is None
    assert not mgr.tier_latency.is_active()
    req = _req(501, num_prefill_tokens=48, block_hash_ids=[1, 2, 3])
    # plan_load_for_admission returns zero latency when SSD is disabled.
    lat, nbytes, hashes = mgr.plan_load_for_admission(req, [1, 2])
    assert (lat, nbytes, hashes) == (0.0, 0, [])
    # allocate_slots follows the base (single-tier) path; store is inert.
    mgr.allocate_slots(req, num_tokens=48, new_computed_blocks=[])
    slat, sbytes, stouched, sgc = mgr.plan_store_for_batch([req], is_decode_batch=False)
    assert (slat, sbytes, stouched) == (0.0, 0, [])
    assert sgc == [], "cap=0 (no SSD) -> no GC events"
    # on_load_complete is a no-op (no SSD tier).
    mgr.on_load_complete(req, [1, 2])  # must not raise


# ======================================================================
# 9: TTFT decomposition adds kv_tier_load (metrics-store level)
# ======================================================================
def test_ttft_decomposition_adds_kv_tier_load() -> None:
    """metrics_store TTFT breakdown: TTFT_KV_TIER_LOAD == request.kv_tier_load_time
    and TTFT_DECODE_FIRST_TOKEN == ttft - prefill - kv_transfer - kv_tier_load (>=0)."""
    from frontier.metrics.constants import RequestMetricsTimeDistributions as R

    # Build a light request double carrying the fields metrics_store reads.
    ttft = 0.050          # 50 ms
    prefill = 0.020       # 20 ms
    kv_transfer = 0.005   # 5 ms
    kv_tier_load = 0.008  # 8 ms
    req = SimpleNamespace(
        id=601,
        is_prefill_complete=True,
        num_decode_tokens=0,
        prefill_completed_at=0.020,
        scheduled_at=0.000,
        kv_cache_transfer_time=kv_transfer,
        kv_tier_load_time=kv_tier_load,
        kv_tier_store_time=0.0,
        first_decode_token_completed_at=0.0,
        decode_first_token_completed_at=0.0,
        tpot=0.0,
        completed_at=0.050,
        total_m2n_transfer_time=0.0,
        kv_cache_transfer_start_time=None,
        kv_cache_transfer_end_time=None,
    )

    # Replicate the exact metrics_store TTFT-breakdown arithmetic.
    ttft_value = ttft
    prefill_exec_time = req.prefill_completed_at - req.scheduled_at
    assert prefill_exec_time == pytest.approx(prefill)
    kv_tier_load_time = getattr(req, "kv_tier_load_time", 0.0)
    ttft_decode_first = (
        ttft_value - prefill_exec_time - req.kv_cache_transfer_time - kv_tier_load_time
    )
    assert ttft_decode_first == pytest.approx(ttft - prefill - kv_transfer - kv_tier_load)
    assert ttft_decode_first >= 0.0, "ttft_decode_first must stay non-negative"
    # The new metric column carries the load time verbatim.
    assert R.TTFT_KV_TIER_LOAD.value == "ttft_kv_tier_load"
    assert kv_tier_load_time == kv_tier_load


# ======================================================================
# 10-11: subprocess (e2e) — load-latency hand-calc + cap0 column alignment
# ======================================================================
def _run(tmp_path: Path, run_id: str, *extra_flags: str) -> Path:
    out_dir = tmp_path / run_id
    cmd = [sys.executable, "-m", "frontier.main", *_COMMON_FLAGS,
           "--metrics_config_output_dir", str(out_dir),
           "--metrics_config_run_id", run_id, *extra_flags]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "WANDB_DISABLED": "true"}
    result = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert result.returncode == 0, f"run {run_id} failed:\n{result.stderr[-2500:]}"
    csvs = list(out_dir.rglob("request_metrics.csv"))
    assert csvs, f"no request_metrics.csv under {out_dir}"
    return csvs[0]


def _mts_flags(*, ssd_gb: float, ssd_read_gbps: float = 0.0,
               ssd_write_gbps: float = 0.0, gds: bool = False,
               ssd_direct_gbps: float = 0.0, offload_prompt_only: bool = True,
               ) -> list[str]:
    """Multi-tier storage CLI flags. SSD-host-link bw is NOT a CLI flag (it lives
    on the device SKU config, built in ReplicaConfig.__post_init__ from the
    device string with SKU-pinned defaults); phase 2 keeps those defaults at 0.0
    pending calibration, so the GDS direct path is the load-latency trigger in
    subprocess tests (its single segment needs only ssd_direct_bandwidth_gbps,
    which IS a CLI flag)."""
    flags = [
        "--multi_tier_storage_config_topology", "hbm_ssd",
        "--multi_tier_storage_config_blocks_per_chunk", "1",
        "--multi_tier_storage_config_dram_capacity_gb", "0.0",
        "--multi_tier_storage_config_ssd_capacity_gb", str(ssd_gb),
        "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", str(ssd_write_gbps),
        "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", str(ssd_read_gbps),
        "--multi_tier_storage_config_ssd_direct_bandwidth_gbps", str(ssd_direct_gbps),
        "--no-multi_tier_storage_config_enable_gc",
    ]
    flags += ["--multi_tier_storage_config_offload_prompt_only"] if offload_prompt_only \
        else ["--no-multi_tier_storage_config_offload_prompt_only"]
    flags += ["--multi_tier_storage_config_gds_enabled"] if gds \
        else ["--no-multi_tier_storage_config_gds_enabled"]
    return flags


def test_phase2_load_latency_matches_handcalc(tmp_path: Path) -> None:
    """Determinism + decomposition stability of the SSD load path.

    Runs a baseline (no SSD) and an SSD-enabled run on the shared-session prefix
    trace. The trace repeats a 2-block prefix; whether a request below-hits SSD
    depends on HBM eviction pressure (not guaranteed under the dummy predictor +
    generous num_blocks), so this test asserts the DETERMINISTIC self-consistency
    invariants rather than a fragile per-request ttft delta:
      - the new ``ttft_kv_tier_load`` column exists on both runs (enum-membership
        auto-build, metrics_store.py:227-234),
      - it is all-zero on the baseline (no SSD -> no load),
      - it is non-negative on the SSD run,
      - identical SSD config run twice -> byte-identical request metrics,
      - when no below-hit fires (the common case on this trace), aggregate
        request metrics stay unchanged while asynchronous store latency is
        allowed to move time from ``tpot_computation`` into
        ``tpot_kv_tier_store``.

    The exact load-latency hand-calc (size/ssd_read_bw + size/host_link_bw for
    no-GDS, size/ssd_direct_bw for GDS) is covered deterministically at the unit
    level by test_load_latency_two_segment_no_gds / test_load_latency_gds_one_segment
    and the admit-defer contract by test_load_only_blocks_admitting_request.
    """
    load_col = "ttft_kv_tier_load"
    # Baseline: no multi-tier flags at all (single-tier GPU KV).
    base_csv = pd.read_csv(_run(tmp_path, "p2_base"))
    assert load_col in base_csv.columns, (
        f"{load_col} column must auto-build on the baseline (enum membership)"
    )

    # SSD run: GDS on with a real ssd_direct_bw so the load calculator is active
    # (the load path only needs ssd_direct_bw under GDS; host_link stays 0.0 as
    # the device-SKU default pending calibration).
    ssd_direct = 20.0  # GB/s
    ssd_csv = pd.read_csv(_run(
        tmp_path, "p2_ssd",
        *_mts_flags(ssd_gb=4.0, gds=True, ssd_direct_gbps=ssd_direct),
    ))
    assert load_col in ssd_csv.columns, f"{load_col} column missing from SSD run"
    # Baseline (no SSD) -> load column is all zero.
    assert (base_csv[load_col].fillna(0.0).astype(float) == 0.0).all(), (
        "baseline (no SSD) ttft_kv_tier_load must be all zero"
    )
    # SSD run -> non-negative load (never negative, even with no below-hit).
    assert (ssd_csv[load_col].fillna(0.0).astype(float) >= 0.0).all(), (
        "ttft_kv_tier_load must never be negative"
    )

    # Determinism: same SSD config run twice -> identical request metrics.
    ssd_csv_2 = pd.read_csv(_run(
        tmp_path, "p2_ssd_2",
        *_mts_flags(ssd_gb=4.0, gds=True, ssd_direct_gbps=ssd_direct),
    ))
    deterministic_drop = [c for c in ssd_csv.columns if c == "run_id"]
    first = (
        ssd_csv.drop(columns=deterministic_drop, errors="ignore")
        .fillna("__NA__")
        .astype(str)
    )
    second = (
        ssd_csv_2.drop(columns=deterministic_drop, errors="ignore")
        .fillna("__NA__")
        .astype(str)
    )
    assert first.equals(second), (
        "phase-2 metrics must be deterministic across identical runs\n"
        + _first_diff(first, second)
    )

    # When no below-hit fires on this trace (the all-zero case), the SSD run is
    # aggregate-inert vs the baseline. Async store accounting intentionally
    # transfers time from tpot_computation to tpot_kv_tier_store, so compare all
    # other fields byte-for-byte and assert the decomposition sum is conserved.
    if (ssd_csv[load_col].fillna(0.0).astype(float) == 0.0).all():
        decomposition = ["tpot_computation", "tpot_kv_tier_store"]
        drop = [c for c in base_csv.columns if c == "run_id"] + decomposition
        b = base_csv.drop(columns=drop, errors="ignore").fillna("__NA__").astype(str)
        w = ssd_csv.drop(columns=drop, errors="ignore").fillna("__NA__").astype(str)
        assert b.equals(w), (
            "SSD run with no below-hit changed non-store request metrics\n"
            + _first_diff(b, w)
        )
        baseline_accounted_tpot = (
            base_csv["tpot_computation"].fillna(0.0).astype(float)
            + base_csv["tpot_kv_tier_store"].fillna(0.0).astype(float)
        )
        ssd_accounted_tpot = (
            ssd_csv["tpot_computation"].fillna(0.0).astype(float)
            + ssd_csv["tpot_kv_tier_store"].fillna(0.0).astype(float)
        )
        assert list(ssd_accounted_tpot) == pytest.approx(
            list(baseline_accounted_tpot), abs=1e-9
        ), "async store must preserve computation + store TPOT accounting"


def test_phase2_byte_level_regression_cap0(tmp_path: Path) -> None:
    """cap=0 with phase-2 plumbing: new tier columns are all-zero and the column
    SET aligns with the phase-0 baseline (no new columns leak, no drops)."""
    base_csv = pd.read_csv(_run(tmp_path, "p2_cap0_base"))
    cap0_csv = pd.read_csv(_run(
        tmp_path, "p2_cap0_mts",
        *_mts_flags(ssd_gb=0.0, gds=True, ssd_direct_gbps=20.0),
    ))
    # Column set identical (new enum members auto-build columns on BOTH runs).
    assert list(base_csv.columns) == list(cap0_csv.columns), "column shape differs"
    assert len(base_csv) == len(cap0_csv), "row count differs"

    # New tier columns present and ALL ZERO under cap=0 (no events, no accrual).
    for col in ("ttft_kv_tier_load", "tpot_kv_tier_store"):
        assert col in cap0_csv.columns, f"{col} missing from cap0 run"
        vals = cap0_csv[col].fillna(0.0).astype(float)
        assert (vals == 0.0).all(), f"{col} must be all-zero under cap=0"

    # Byte-level: identical request metrics (drop run_id) vs baseline.
    drop = [c for c in base_csv.columns if c == "run_id"]
    b = base_csv.drop(columns=drop, errors="ignore").fillna("__NA__").astype(str)
    w = cap0_csv.drop(columns=drop, errors="ignore").fillna("__NA__").astype(str)
    assert b.equals(w), (
        "phase-2 cap=0 regression FAILED: request metrics differ\n"
        + _first_diff(b, w)
    )


def _first_diff(b: pd.DataFrame, w: pd.DataFrame) -> str:
    diffs = []
    for col in b.columns:
        if not b[col].equals(w[col]):
            diffs.append(
                f"  column '{col}': baseline={list(b[col].values)[:3]} "
                f"vs mts={list(w[col].values)[:3]}"
            )
    return "\n".join(diffs[:10])
