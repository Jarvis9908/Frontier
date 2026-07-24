#!/usr/bin/env python3
"""Phase 1 integration + unit tests: multi-tier (SSD) KV cache storage backend.

Covers the five revision points of the phase-1 design (v2):
  - 修订点1: below-hit full-admit (num_new_tokens=0 downstream path fix).
  - 修订点2: no double incr_ref on carry blocks (ref_cnt lifecycle leak fix).
  - 修订点3: store chunk increment (next_stored_chunk_idx monotonic, no dup).
  - 修订点4: bytes_per_gpu_block real derivation -> LRU eviction on tiny SSD.
  - 修订点5: prefix_cache_stats.below_hits isolation (hits stays HBM-only).

Phase 1 scope (design §edges): transport latency is zero; enable_gc=False;
MemoryPlanner untouched; no transfer events; metrics_store untouched.

The byte-level cap=0 regression (test_cap0_byte_identity) reuses the phase-0
subprocess harness: a simulation run with multi-tier flags but
``ssd_capacity_gb=0`` must produce byte-level identical request_metrics to a
baseline run with no multi-tier flags (SSDTier is None -> all multi-tier paths
short-circuit in ReplicaKVCacheManager).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.kv_cache.multi_tier_storage import SSDTier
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

_MTS_FLAGS_OFF = [
    "--multi_tier_storage_config_topology", "hbm_dram_ssd",
    "--multi_tier_storage_config_blocks_per_chunk", "1",
    "--multi_tier_storage_config_dram_capacity_gb", "0.0",
    "--multi_tier_storage_config_ssd_capacity_gb", "0.0",
    "--multi_tier_storage_config_dram_to_ssd_write_bandwidth_gbps", "0.0",
    "--multi_tier_storage_config_dram_to_ssd_read_bandwidth_gbps", "0.0",
    "--multi_tier_storage_config_offload_prompt_only",
    "--no-multi_tier_storage_config_enable_gc",
]


# ----------------------------------------------------------------------
# Test helpers: lightweight Request stand-in + manager construction
# ----------------------------------------------------------------------
def _req(request_id: int, *, num_prefill_tokens: int, block_hash_ids: list[int],
         num_processed_tokens: int = 0) -> SimpleNamespace:
    """Build a minimal Request-like object the manager can consume.

    KVCacheManager only touches: id, num_prefill_tokens, block_hash_ids,
    num_processed_tokens. SimpleNamespace is sufficient and avoids the heavy
    Request constructor (which requires a full scheduling context).
    """
    return SimpleNamespace(
        id=request_id,
        num_prefill_tokens=num_prefill_tokens,
        block_hash_ids=list(block_hash_ids),
        num_processed_tokens=num_processed_tokens,
        is_prefill_complete=False,
    )


def _manager(*, block_size: int = 16, num_gpu_blocks: int = 64,
             ssd_capacity_blocks: int = 0, bytes_per_block: int = 65536,
             blocks_per_chunk: int = 1, enable_caching: bool = True) -> ReplicaKVCacheManager:
    """Construct a ReplicaKVCacheManager with an optional SSD tier.

    By default no SSD tier (cap=0) -> behavior is byte-identical to base
    KVCacheManager. When ssd_capacity_blocks > 0, an SSDTier sized in GPU blocks
    is attached (capacity_blocks directly, bypassing the GB->blocks derivation
    so unit tests are deterministic and independent of model layout).
    """
    ssd_tier = None
    if ssd_capacity_blocks > 0:
        ssd_tier = SSDTier(
            capacity_blocks=ssd_capacity_blocks,
            bytes_per_block=bytes_per_block,
        )
    return ReplicaKVCacheManager(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=enable_caching,
        caching_hash_algo="builtin",
        num_preallocate_tokens=0,
        ssd_tier=ssd_tier,
        blocks_per_chunk=blocks_per_chunk,
    )


def _seed_ssd_then_evict_hbm(mgr: ReplicaKVCacheManager, hashes: list[int],
                             *, bs: int = 16) -> None:
    """Seed SSD with ``hashes`` then evict them from HBM (the D-scenario setup).

    HBM's BlockPool keeps cached hash entries after ``free()``; a hash only
    leaves HBM when a fresh allocation reuses that physical block and
    ``get_new_blocks`` calls ``_maybe_evict_cached_block``. To produce the
    below-hit condition ("hash on SSD, not in HBM") we:

    1. Run a seeder request that stores the hashes to SSD via allocate_slots.
    2. Free the seeder (HBM blocks return to free pool; hashes stay cached).
    3. Allocate a padding request with distinct hashes sized to force the
       seeder hashes' physical blocks to be reused -> LRU evict from HBM.

    IMPORTANT: the padding request also stores its own hashes to SSD. For the
    seeder hashes to survive on SSD (so the below-hit probe finds them), the
    SSD capacity must exceed (len(hashes) + num_gpu_blocks). Callers must size
    ``ssd_capacity_blocks`` accordingly when constructing the manager. The
    padding's throwaway hashes remain on SSD (phase 1 does not model SSD GC of
    discarded prefixes), but the below-hit probe only inspects the seeder
    hashes, so their presence is inconsequential for these tests.
    """
    num_blocks = len(hashes)
    seeder = _req(
        request_id=9_000_000,
        num_prefill_tokens=num_blocks * bs,
        block_hash_ids=hashes,
    )
    assert mgr.allocate_slots(seeder, num_tokens=num_blocks * bs,
                             new_computed_blocks=[]) is not None
    # Phase 2 store-hook migration (修订点3): the incremental SSD store no
    # longer fires from allocate_slots; it is batch-boundary driven via
    # plan_store_for_batch. Drive it here to materialize the SSD writes that
    # phase 1 asserted happened inside allocate_slots.
    mgr.plan_store_for_batch([seeder], is_decode_batch=False)
    for h in hashes:
        assert mgr.ssd_tier.contains(h), f"seeder did not store hash {h} to SSD"
    mgr.free(seeder)

    # Force HBM eviction of the seeder hashes: allocate a padding request whose
    # distinct hashes occupy every GPU block, reusing the seeder's physical
    # blocks and triggering _maybe_evict_cached_block on each.
    pad_hashes = list(range(8_000_000, 8_000_000 + mgr.num_gpu_blocks))
    pad_hashes = pad_hashes[: mgr.num_gpu_blocks]
    pad = _req(
        request_id=8_000_001,
        num_prefill_tokens=len(pad_hashes) * bs,
        block_hash_ids=pad_hashes,
    )
    mgr.allocate_slots(pad, num_tokens=len(pad_hashes) * bs,
                      new_computed_blocks=[])
    mgr.free(pad)
    # Confirm HBM eviction happened for every seeder hash.
    for h in hashes:
        assert mgr.block_pool.get_cached_block(h) is None, (
            f"hash {h} still in HBM after eviction; below-hit setup is invalid"
        )
    # Confirm the seeder hashes survived on SSD (requires the manager's SSD
    # capacity to have accommodated both the seeder and the padding stores).
    for h in hashes:
        assert mgr.ssd_tier.contains(h), (
            f"seeder hash {h} was LRU-evicted from SSD by the padding store; "
            f"increase ssd_capacity_blocks in the test manager"
        )


# ----------------------------------------------------------------------
# 修订点4 + 修订点3: SSDTier LRU eviction + chunk-increment store
# ----------------------------------------------------------------------
def test_lru_eviction_real_bytes() -> None:
    """Real bytes_per_gpu_block + tiny SSD: store N+1 evicts LRU h0.

    Design §9.2 example: block_size=16, 1 layer, 8 kv_heads, head_dim=128,
    fp16 -> bytes_per_gpu_block = 2*16*2*8*128 = 65536. SSD cap = 3 blocks
    fits exactly 3 blocks; storing the 4th evicts the LRU (first inserted).
    """
    tier = SSDTier(capacity_blocks=3, bytes_per_block=65536)
    assert tier.capacity_bytes == 3 * 65536
    # Store 3 distinct hashes -> all fit, all newly inserted.
    new, evicted = tier.store_blocks([1010, 2020, 3030])
    assert tuple(new) == (1010, 2020, 3030)
    assert evicted == []
    assert tier.num_stored_blocks == 3
    assert tier.contains(1010) and tier.contains(2020) and tier.contains(3030)
    # Store a 4th -> LRU (1010) evicted; 4th newly inserted.
    new4, evicted4 = tier.store_blocks([4040])
    assert tuple(new4) == (4040,)
    assert tuple(evicted4) == (1010,), "LRU h0 should have been evicted"
    assert not tier.contains(1010), "LRU h0 should have been evicted"
    assert tier.contains(2020) and tier.contains(3030) and tier.contains(4040)
    assert tier.num_stored_blocks == 3


def test_ssd_tier_contains_is_read_only_probe() -> None:
    """contains() must NOT touch LRU order (below-hit admission is read-only)."""
    tier = SSDTier(capacity_blocks=2, bytes_per_block=64)
    tier.store_blocks([1, 2])
    # Probe 1 repeatedly; it must stay LRU.
    assert tier.contains(1)
    assert tier.contains(1)
    tier.store_blocks([3])  # evict LRU
    assert not tier.contains(1), "probing via contains() must not promote LRU"
    assert tier.contains(2) and tier.contains(3)
    # Phase 3: store_blocks now returns (newly_inserted, evicted); verify the
    # eviction was reported so the GC write-counter can accrue it (B2).
    new3, evicted3 = tier.store_blocks([1])  # 1 was evicted; re-storing evicts 2
    assert tuple(new3) == (1,)
    assert tuple(evicted3) == (2,)


def test_store_chunk_increment() -> None:
    """修订点3: chunked prefill advances next_stored_chunk_idx monotonically,
    stores each completed hash exactly once (SSD contains dedup)."""
    # block_size=16; a request with 3 full blocks worth of prefill (48 tokens).
    bs = 16
    mgr = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=16,
                   blocks_per_chunk=1)
    req = _req(1, num_prefill_tokens=48, block_hash_ids=[11, 22, 33])
    # First allocate_slots: full prefill of 48 tokens -> num_full_blocks = 3.
    # All 3 newly-completed full blocks are fanned out to SSD at the batch
    # boundary (plan_store_for_batch), NOT inside allocate_slots (phase 2
    # store-hook migration).
    new = mgr.allocate_slots(req, num_tokens=48, new_computed_blocks=[])
    assert new is not None
    mgr.plan_store_for_batch([req], is_decode_batch=False)
    assert mgr.ssd_tier.contains(11)
    assert mgr.ssd_tier.contains(22)
    assert mgr.ssd_tier.contains(33)
    # Cursor advanced past all 3 full blocks.
    assert mgr._next_stored_chunk_idx[req.id] == 3
    # Snapshot store_blocks fan-out via the SSD store directly: re-storing the
    # same hashes must report zero newly-inserted (dedup). Phase 3: store_blocks
    # now returns (newly_inserted, evicted); both are empty for a re-store of
    # existing hashes (no growth, no eviction).
    newly, evicted = mgr.ssd_tier.store_blocks([11, 22, 33])
    assert newly == [], f"re-store should be deduped, got {newly}"
    assert evicted == []
    assert mgr.ssd_tier.num_stored_blocks == 3  # no growth

    # Multi-step incremental prefill: each step completes one more full block;
    # the cursor advances to cover the delta and never re-stores an existing hash.
    mgr2 = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=16,
                    blocks_per_chunk=1)
    r2 = _req(2, num_prefill_tokens=48, block_hash_ids=[111, 222, 333])
    # Step A: first 16 tokens -> 1 full block (cursor 0 -> 1, only 111 stored).
    mgr2.allocate_slots(r2, num_tokens=16, new_computed_blocks=[])
    mgr2.plan_store_for_batch([r2], is_decode_batch=False)
    assert mgr2.ssd_tier.contains(111)
    assert mgr2._next_stored_chunk_idx[r2.id] == 1
    assert not mgr2.ssd_tier.contains(222)
    # Step B: next 16 tokens -> num_processed=16, num_new=16 -> 2 full blocks.
    # Cursor advances 1 -> 2; only 222 is newly stored (111 deduped).
    r2.num_processed_tokens = 16
    mgr2.allocate_slots(r2, num_tokens=16, new_computed_blocks=[])
    mgr2.plan_store_for_batch([r2], is_decode_batch=False)
    assert mgr2.ssd_tier.contains(222)
    assert mgr2._next_stored_chunk_idx[r2.id] == 2
    # Step C: final 16 -> 3 full blocks; cursor 2 -> 3.
    r2.num_processed_tokens = 32
    mgr2.allocate_slots(r2, num_tokens=16, new_computed_blocks=[])
    mgr2.plan_store_for_batch([r2], is_decode_batch=False)
    assert mgr2.ssd_tier.contains(333)
    assert mgr2._next_stored_chunk_idx[r2.id] == 3
    assert mgr2.ssd_tier.num_stored_blocks == 3


# ----------------------------------------------------------------------
# 修订点1: below-hit full admit (core hard gate)
# ----------------------------------------------------------------------
def test_below_hit_full_admit() -> None:
    """D scenario: prefill all-stored to SSD, HBM empty, new request hits.

    Setup: SSD contains the request's prefix hashes; HBM has them evicted. The
    new request must:
    - get_below_hit_blocks returns the full prefix (all hashes, HBM empty).
    - num_new_tokens = block_size > 0 after the drop-one fixup (the all-on-SSD
      branch), so admission doesn't short-circuit at :3140 and doesn't raise
      in _get_num_new_blocks_required.
    - allocate_slots succeeds and allocates carry blocks without ValueError.
    """
    bs = 16
    # SSD capacity > num_gpu_blocks(64) + len(hashes)(3) so the padding store
    # does not LRU-evict the seeder prefix (see _seed_ssd_then_evict_hbm).
    mgr = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=128)
    hashes = [501, 502, 503]
    _seed_ssd_then_evict_hbm(mgr, hashes, bs=bs)

    # New request with the same prefix hashes, HBM evicted -> all below-hit.
    req = _req(11, num_prefill_tokens=48, block_hash_ids=hashes)
    below_hashes, below_tokens = mgr.get_below_hit_blocks(req)
    assert below_hashes == hashes, f"expected full prefix on SSD, got {below_hashes}"
    assert below_tokens == 48

    # Simulate the admission drop-one fixup path for the all-on-SSD case:
    # num_computed_tokens = 0 (HBM) + 48 (below) = 48; num_prefill=48 ->
    # num_new_tokens=0 -> drop-one triggers. No computed_blocks -> drop a below.
    # The scheduler trims one below hash; we mirror that here.
    trimmed = list(below_hashes[:-1])
    mgr.set_pending_below_hit(req, trimmed, len(trimmed) * bs)
    # allocate_slots must succeed and allocate carry blocks for the 2 remaining
    # below hashes (no ValueError, no crash).
    allocated = mgr.allocate_slots(req, num_tokens=bs, new_computed_blocks=[])
    assert allocated is not None, "below-hit full admit must allocate"
    # The 2 carry blocks are allocated from the HBM free pool (no double incr).
    assert len(allocated) >= 2, f"carry blocks missing, got {len(allocated)}"


def test_below_hit_no_double_incr() -> None:
    """修订点2: carry blocks free'd -> ref_cnt back to 0, enters free queue.

    get_new_blocks already incr_ref once; allocate_slots must NOT add a second
    incr_ref loop. After free(), all carry blocks must have ref_cnt==0 and be
    back in the free queue (no leak).
    """
    bs = 16
    # SSD capacity > num_gpu_blocks(64) + len(hashes)(2) so the padding store
    # does not LRU-evict the seeder prefix (see _seed_ssd_then_evict_hbm).
    mgr = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=128)
    hashes = [601, 602]
    _seed_ssd_then_evict_hbm(mgr, hashes, bs=bs)
    # HBM is now free of the seeder hashes; free pool fully available.
    free_before = mgr.block_pool.get_num_free_blocks()

    req = _req(21, num_prefill_tokens=32, block_hash_ids=hashes)
    below_hashes, _ = mgr.get_below_hit_blocks(req)
    assert below_hashes == hashes
    mgr.set_pending_below_hit(req, below_hashes, len(below_hashes) * bs)
    allocated = mgr.allocate_slots(req, num_tokens=bs, new_computed_blocks=[])
    assert allocated is not None
    # Snapshot the carry blocks' ref_cnt before free. The first 2 request blocks
    # are the carry blocks (allocated before the num_new_blocks fresh blocks).
    req_blocks = mgr.req_to_blocks[req.id]
    carry = list(req_blocks[:2])
    for b in carry:
        assert b.ref_cnt == 1, f"carry block ref_cnt should be 1, got {b.ref_cnt}"

    # 2 carry + the num_new_blocks fresh block(s) consumed. For a 32-prefill
    # request with 2 cached + 16 new tokens: num_full_blocks=3, current=0 ->
    # num_new_blocks = 3 - 0 - 2(computed below) = 1 fresh HBM block.
    free_after_alloc = mgr.block_pool.get_num_free_blocks()
    assert free_after_alloc == free_before - (2 + 1), (
        f"expected 3 blocks consumed (2 carry + 1 fresh), got "
        f"{free_before - free_after_alloc}"
    )

    # Free the request: all blocks must return to ref_cnt==0 and re-enter the
    # free queue (no leak from a double incr).
    mgr.free(req)
    for b in carry:
        assert b.ref_cnt == 0, f"carry block leaked ref_cnt={b.ref_cnt} after free"
    assert mgr.block_pool.get_num_free_blocks() == free_before, (
        "free queue leak: carry blocks did not return to free pool"
    )
    # req_to_blocks entry cleared.
    assert req.id not in mgr.req_to_blocks


# ----------------------------------------------------------------------
# 修订点5: prefix_cache_stats.below_hits isolation
# ----------------------------------------------------------------------
def test_stats_below_hits_isolation() -> None:
    """hits stays HBM-only; below_hits records SSD admission hits separately.

    cap=0 (no SSD) -> below_hits is always 0 and hits behaves exactly like the
    base single-tier manager (regression safety for system_metrics path).

    cap>0 -> below_hit is probed separately; hits is unaffected by the below-hit
    probe (the manager's probe is read-only on stats; the scheduler owns the
    below_hits increment/decrement). The snapshot resets both fields.
    """
    bs = 16
    hashes = [701, 702]
    # --- cap=0: below_hits always 0, hits path unchanged (base manager parity) ---
    mgr0 = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=0)
    assert mgr0.ssd_tier is None
    r = _req(30, num_prefill_tokens=32, block_hash_ids=hashes)
    # Seed HBM cache.
    mgr0.allocate_slots(r, num_tokens=32, new_computed_blocks=[])
    mgr0.free(r)
    # Second request same hashes -> HBM hit (hashes persist in HBM after free).
    r2 = _req(31, num_prefill_tokens=32, block_hash_ids=hashes)
    below, below_tok = mgr0.get_below_hit_blocks(r2)
    assert below == [] and below_tok == 0
    computed, hbm_tok = mgr0.get_computed_blocks(r2)
    assert len(computed) == 2 and hbm_tok == 32
    stats0 = mgr0.make_prefix_cache_stats()
    assert stats0.hits == 2, f"HBM hits should be 2, got {stats0.hits}"
    assert stats0.below_hits == 0, (
        f"below_hits must stay 0 with cap=0, got {stats0.below_hits}"
    )

    # --- cap>0: below_hit recorded separately, hits unaffected ---
    # SSD capacity > num_gpu_blocks(64) + len(hashes)(2) so padding store does
    # not LRU-evict the seeder prefix (see _seed_ssd_then_evict_hbm).
    mgr1 = _manager(block_size=bs, num_gpu_blocks=64, ssd_capacity_blocks=128)
    _seed_ssd_then_evict_hbm(mgr1, hashes, bs=bs)  # HBM evicted, SSD keeps hashes
    req = _req(41, num_prefill_tokens=32, block_hash_ids=hashes)
    below, below_tok = mgr1.get_below_hit_blocks(req)
    assert below == hashes and below_tok == 32
    # get_below_hit_blocks does NOT touch hits; only below_hits is incremented
    # by the scheduler's admission path. The manager's probe is read-only on
    # stats. Verify the field exists and is independent from hits.
    stats1 = mgr1.make_prefix_cache_stats()
    assert hasattr(stats1, "below_hits")
    assert stats1.hits == 0  # HBM probe count from below-hit path is 0
    # Explicitly exercise the scheduler's increment/decrement path contract:
    mgr1.prefix_cache_stats.below_hits = 3
    mgr1.prefix_cache_stats.hits = 5
    s = mgr1.make_prefix_cache_stats()
    assert s.below_hits == 3 and s.hits == 5, "snapshot must capture both fields"
    assert mgr1.prefix_cache_stats.below_hits == 0  # reset after snapshot
    assert mgr1.prefix_cache_stats.hits == 0


def test_prefix_cache_stats_below_hits_default_zero() -> None:
    """PrefixCacheStats.below_hits defaults to 0 (backward compat with base)."""
    from frontier.kv_cache.base_kv_cache_manager import PrefixCacheStats
    s = PrefixCacheStats()
    assert s.below_hits == 0
    assert s.hits == 0
    assert s.queries == 0
    assert s.requests == 0
    # Equality of two defaults still holds (used by phase-0 config tests).
    assert PrefixCacheStats() == PrefixCacheStats()


# ----------------------------------------------------------------------
# 修订点1 + 修订点4: cap=0 byte-level regression (subprocess)
# ----------------------------------------------------------------------
def _run(tmp_path: Path, run_id: str, with_mts: bool) -> Path:
    out_dir = tmp_path / run_id
    cmd = [sys.executable, "-m", "frontier.main", *_COMMON_FLAGS,
           "--metrics_config_output_dir", str(out_dir),
           "--metrics_config_run_id", run_id]
    if with_mts:
        cmd += _MTS_FLAGS_OFF
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "WANDB_DISABLED": "true"}
    result = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert result.returncode == 0, f"run {run_id} failed:\n{result.stderr[-2000:]}"
    csvs = list(out_dir.rglob("request_metrics.csv"))
    assert csvs, f"no request_metrics.csv under {out_dir}"
    return csvs[0]


def test_cap0_byte_identity(tmp_path: Path) -> None:
    """cap=0 (SSD disabled) -> byte-level identical request_metrics to baseline.

    This is the phase-1 extension of the phase-0 regression: with the
    ReplicaKVCacheManager now wired in, enabling multi-tier flags with
    ssd_capacity_gb=0 must still be inert (SSDTier is None -> all multi-tier
    paths short-circuit). Confirms scheduler zero-intrusion on the cap=0 path.
    """
    baseline_csv = pd.read_csv(_run(tmp_path, "baseline_p1", with_mts=False))
    mts_csv = pd.read_csv(_run(tmp_path, "mts_cap0_p1", with_mts=True))

    assert list(baseline_csv.columns) == list(mts_csv.columns), "column shape differs"
    assert len(baseline_csv) == len(mts_csv), "row count differs"
    drop = [c for c in baseline_csv.columns if c == "run_id"]
    b = baseline_csv.drop(columns=drop, errors="ignore").fillna("__NA__").astype(str)
    w = mts_csv.drop(columns=drop, errors="ignore").fillna("__NA__").astype(str)
    assert b.equals(w), (
        "phase-1 cap=0 regression FAILED: request metrics differ\n"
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
