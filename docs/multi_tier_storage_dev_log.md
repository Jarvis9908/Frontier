# Multi-Tier KV Storage + SSD GC Simulation — Dev Log

Progress log for the multi-tier KV cache (HBM-DRAM-SSD) + SSD GC tail-latency
simulation feature. One entry per phase, recorded at commit time. Decision tree:
see memory `project-kv-offload-gc-sim-decisions`. Phases: see memory
`project-kv-offload-gc-sim-phases`.

## Convention
- Each phase committed separately with `feat(multi-tier): phase N <summary>`.
- Every phase must pass its phase-N unit tests + byte-level regression (cap=0 /
  enable_gc=False == baseline) before the next phase starts.
- Three-agent workflow: design agent (plan) -> main orchestrator review (with
  injected corrections) -> dev agent (worktree) -> main orchestrator verify+merge.

---

## Phase 0 — config skeleton (commit e3d7e3d, 2026-07-24)
- New `MultiTierStorageConfig` dataclass (topology, per-tier capacity_gb,
  inter-tier bandwidth, blocks_per_chunk, offload_prompt_only, GC/mitigation/
  gds placeholder fields gated by `enable_gc=False`), mounted on
  `VllmV1SchedulerConfig`. 21 CLI flags auto-generated.
- `host_link_bandwidth_gbps` added to `BaseDeviceSKUConfig` + all SKUs
  (placeholder 0.0, calibration TODO before phase 2).
- No runtime logic. enable_gc=False => byte-level identical to single-tier GPU KV.
- Verified: config 26/26, phase0 integration 2/2 (CLI flags + byte-level
  regression), existing tests unchanged.

## Phase 1 — layered storage backend, deterministic, zero-latency (commit df0a836, 2026-07-24)
- `ReplicaKVCacheManager` (was `pass`) now carries `SSDTier` + below-hit probing
  +承接-block allocation + chunk-incremental store (`next_stored_chunk_idx`
  cursor) + ref_cnt-safe free. New `frontier/kv_cache/multi_tier_storage/ssd_tier.py`
  (OrderedDict LRU + capacity eviction + read-only `contains`).
- **Critical P1.1 fix**: below-hit full-hit scenario (prefill all in SSD, HBM
  empty) used to short-circuit at `_schedule_waiting_requests:3140`
  (`num_new_tokens<=0 -> popleft; continue`), so承接 blocks were never
  allocated. Fixed by folding below_hit into num_computed_tokens + extending the
  drop-one-block branch to `(computed_blocks or below_hit_blocks)` + allocating
 承接 blocks independently in `allocate_slots`. Hard-gate test
  `test_below_hit_full_admit`.
- `bytes_per_gpu_block` from real `layout.page_bytes(block_size)` via
  `bind_attention_family` + shared `get_kv_cache_transfer_bytes_per_element()`
  helper (extracted from existing predictor, zero behavior change) — real byte
  sizes for LRU tests.
- `PrefixCacheStats.below_hits` added; `hits` stays HBM-only (byte-level
  regression safe). cap=0 short-circuits via `_ssd_tier is None`.
- Latency still 0 (phase 2); GC off; no metrics_store changes
  (`TTFT_KV_TIER_LOAD` deferred to phase 2). scheduler public interface
  unchanged (J1).
- Verified: phase1 8/8, phase0+config 28/28, existing prefix-cache/kv-transfer
  31/31 unchanged.
- Note: dev worktree started from a baseline without phase-0 commits, so phase-0
  files were carried into the worktree; confirmed main vs worktree identical for
  config.py/device_sku_config.py/multi_tier_storage_config.py before merge.

## Phase 2 — deterministic KV transport latency (commit 3d60fbf, 2026-07-24)
- Load/store sync blocking. Load only blocks admitting request (P2.2, pending-tier-load
  re-admit via KVTierLoadEndEvent); store blocks batch->next (F1.1, global_batch_end_event
  drives plan_store_for_batch). Store migrated from allocate_slots to batch-end boundary
  (修订点3 controlled migration). New event pair KVTierLoad/Store{Start,End};
  TierLatencyCalculator (GDS on=1-seg, off=2-seg serial; store always 2-seg).
  Request gains _kv_tier_load_time (TTFT_KV_TIER_LOAD) / _kv_tier_store_time
  (TPOT_KV_TIER_STORE); latency NOT into ExecutionTime (J2). Gate MONOLITHIC.
- **scheduler-orchestrator fix (host_link)**: added
  host_link_bandwidth_gbps_override CLI flag — the device-SKU host_link is a
  placeholder (0.0) pending calibration and NOT CLI-exposed, so without it the store
  path and non-GDS load path short-circuit to 0 latency (is_active=False), deadening
  phase-3/4 store-driven GC->TPOT experiments. Override >0 takes precedence over SKU.
- Verified: phase2 11/11, phase0+phase1+config+phase2 47/47, existing prefix-cache/
  kv-transfer/pdd/release 35/35. End-to-end: host_link override + small HBM produces
  non-zero tpot_kv_tier_store, confirming store latency reaches TPOT.

## Phase 3 — SSD GC random tail injection (core research layer, commit pending)
- SSDTier GC state machine (K1/B5/B6/B7): busy/idle + write_counter (never reset,
  P3.2) + threshold (capacity*op_factor, B3) + FIFO IO queue + seeded numpy RNG +
  FullBlockPolicy. enable_gc=False short-circuits all (byte-level regression gate).
- fire on write-completion check (P3.1): triggering write not stalled by itself;
  single instance + threshold-slide consecutive fire (B7). Lognormal stall (B4) drawn
  synchronously at fire (P3.3/G1): GCStartEvent@now / GCEndEvent@now+stall are
  deterministic DES events; RNG consumption order = fire order = deterministic event
  order -> bit-level reproducible; vary seed only shifts the sample sequence, fire
  count/timing unchanged.
- GC stall作用于 IO via queue (B5/B6-a): GC-period IOs enqueue (plan_io,
  enqueued=True, no EndEvent); GCEnd FIFO-releases each -> EndEvent@(gc_end+bw_lat).
  EndEvent time = max(emit_at, gc_free_at) + bw_latency; GC off -> gc_free_at=-inf ->
  degenerates to phase-2 (regression safe). Physical write stays synchronous at
  plan_store_for_batch (orchestrator decision: don't defer); GC stall only on transport.
- Mitigation knobs a/b (P5.3=c): gc_op_factor (a, frequency) & gc_lognormal_mu/sigma
  (b, amplitude); run a alone / b alone / combined. GcServicePolicy ABC + FullBlockPolicy
  (impl) + DegradedBandwidthPolicy (stub, phase 5); factory dispatch, no BasePolyConfig.
- mu/sigma defaults calibrated to empirical ln(5)ms / 1.0 (median 5ms, tail tens of ms)
  per FAST'13 Linux Block IO + Wang et al. SSD GC latency; help text cites source;
  inert while enable_gc=False.
- Verified: phase3 7/7 (KS-test lognormal distribution multi-seed / causal
  stall->TTFT-via-load / stall->TPOT-via-store / consecutive-fire B7 / fire-count-
  seed-independent / bit-level reproducible / enable_gc=False byte-level), phase0-3
  54/54, existing regression 35/35. No stall cap (lognormal unbounded, σ is the knob).

## Next: Phase 4 — two-SSD comparison experiment matrix (terminal deliverable)

### Workload-probe findings (pre-phase-4, 2026-07-24)
- **bytes_per_gpu_block is large** (Llama-3.2-1B @ block_size=16: 8 kv_heads × 64
  head_dim × kv_factor 2 × 2B = 32768 B = 32 KiB/block). SSD capacity must be sized
  in blocks, not naive GB — `ssd_capacity_gb=0.0001` (100KB) holds only ~3 blocks,
  which LRU-evicts the very prefixes a later below-hit needs. Use ≥ enough blocks to
  retain all distinct trace prefixes.
- **Unit-level below_hit path verified end-to-end**: store 5 distinct prefixes →
  SSD retains them → 6th request replaying prefix #0 with HBM freed returns
  `below_hit_blocks=[100,101]`, `plan_load_for_admission` latency = 65536/5e9 +
  65536/10e9 (non-zero). The modeling is correct; phase-3 causal unit tests already
  prove GC stall -> TTFT/TPOT propagation.
- **End-to-end below_hit=0 under naive trace replay** is a scheduling/timing artifact
  (HBM still holding the replayed prefix at request-6 arrival, or store/free timing),
  NOT a modeling bug. It demands a *stable, controllable workload* (serial arrival,
  ample HBM for one request but not all prefixes, SSD sized in blocks, GC threshold
  via small op_factor) — this is phase-4 experiment-engineering work, not new
  modeling. Consider synthetic generator with fixed seed + controlled prefix sharing,
  or a purpose-built serial trace, rather than hand-tuned fragile traces.
- dummy_mode TTFT for Llama-3.2-1B ≈ 232ms (16 layers × dummy_execution_time_ms ×
  coefficient) — normal baseline, not a bug.
- load/store sync blocking, incremental store (D2), offload_prompt_only switch
  (L1), GDS on=1-seg / off=2-seg serial (P2.1), load blocks only the requesting
  admission (P2.2), store blocks batch->next (F1.1), local transfer event pair
  + `_kv_tier_load_time` + metrics `TTFT_KV_TIER_LOAD`, NOT into ExecutionTime
  (J2). Hooks: load=_prepare_prefix_cache_admission post-probe;
  store=global_batch_end_event prefill_completed_this_call.
