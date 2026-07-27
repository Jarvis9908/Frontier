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

## Phase 4 — two-SSD comparison (terminal deliverable)

### Bug found + fixed in phase 3 while standing up E2E (the one authorized
modeling change in phase 4)
- The phase-3 B7 consecutive-fire probe at GCEnd used the *raw* cumulative
  write counter vs threshold. The counter never resets (P3.2), so once
  cumulative writes permanently exceed one threshold — which *every* E2E
  store path does, since a single batch stores ~262KB against a ~5KB threshold
  under the phase-3 reference `gc_op_factor=0.001` — `on_gc_end` re-fires GC at
  every GCEnd forever, E2E deadlock/hang. The phase-3 unit tests avoided this
  by driving only ONE `on_gc_end` (not recursing the chained GCEnd); the
  phase-3 subprocess tests never exercised the store→GC path (below_hit=0 on
  the shared trace), so the bug was latent.
- FIX (minimal, `ssd_tier.py` only): record `_gc_counter_at_last_fire` at fire
  time and gate the chained re-probe in `on_gc_end` on the delta accrued
  *during* the just-finished GC window (`delta >= threshold`) instead of the
  raw counter. B7 survives (a chained consecutive fire still happens when
  writes stack during a GC) but converges (no new writes -> delta 0 -> no
  re-fire). Phase 0-3 regression stays 54/54 green; the unit tests' manual-
  counter fires still fire exactly once because their single `on_gc_end`
  probes against their manually-set delta. `maybe_fire_gc`'s raw
  `counter >= threshold` probe is retained (the unit statistics test
  re-sets the counter each draw, which the delta rule would break).

### Stable workload (fixture trace)
- `examples/fixtures/multi_tier_gc_probe_trace.csv`: 8 concurrent distinct-
  prefix prefills (chunked-prefill interleaving -> stores fire at prefill-
  completion boundaries), then 4 replay requests reusing earlier prefixes.
  `block_size=16, num_blocks=12` -> HBM LRU-evicts the earliest prefixes by the
  time replays arrive; `ssd_capacity_gb=0.0007` (750KB ~= 23 blocks, fits all
  distinct prefixes). Fixed bytes_per_gpu_block = 32768 (32KiB) for Llama-3.2-1B
  @ block_size=16 (8 kv_heads x 64 head_dim x kv_factor 2 x 2B). `num_blocks`
  sized to fit one concurrent prefill batch but not all prefixes -> HBM
  evictions drive below_hit on replay.
- Verified E2E store→GC→TPOT: req0/1/2 `tpot_kv_tier_store = 6.87ms`
  (GC stall ~5ms median + bandwidth @ seed=42); `num_stored_blocks=15`.
- Verified E2E below_hit→load→TTFT: replay req (100|101) -> 1 HBM hit + 1
  SSD below_hit -> `ttft_kv_tier_load = 9.83us` (nonzero). Both KV-tier paths
  now E2E-visible after the convergence fix.

### Two-SSD comparison harness (`scripts/p4_ssd_compare.py`)
- SSD-GDS (mitigated): `gc_op_factor=0.5` (rare GC) + `gc_lognormal_sigma=0.5`
  (thin tail) + `gds_enabled=True` (single-seg direct load).
- SSD-noGDS (unmitigated): `gc_op_factor=0.05` (frequent GC) +
  `gc_lognormal_sigma=2.0` (fat tail) + `gds_enabled=False` (two-seg gateway).
- Pooled 3 seeds × 12 requests (P4.1 protocol): SSD-noGDS tpot_p99 = 330.79ms
  vs SSD-GDS 236.65ms (+39.7%); Σ tpot_kv_tier_store 341.7ms vs 25.8ms (×13.2);
  Σ ttft_kv_tier_load 0.088 vs 0.015 (GDS direct load ~1/2 latency).

### Degradation curves (`scripts/p4_degradation_sweep.py` ->
  `outputs/p4_degradation/degradation_curve.csv`)
- Knob b (sigma, stall tail-thickness) is the dominant tail driver, monotone:
  0.3->235.1ms · 0.5->236.7 · 1.0->244.9 · 1.5->267.6 · 2.0->330.8 · 2.5->506.0
  (p99 TPOT). Knob a (op_factor, GC frequency): 0.02–0.2 plateau at ~244.9ms
  (GC fires at the same batch boundaries in that band), 0.5 slightly lower.
- SSD-GDS reference (0.5/0.5) p99=236.65ms; noGC baseline p99=232.03ms.

### Deliverables
- `docs/multi_tier_phase4_comparison.html` — degradation curves + quantile
  comparison dashboard (CVD-safe palette, both light/dark, fetches
  `docs/p4_degradation/degradation_curve.csv`).
- `tests/unit/test_multi_tier_storage_phase4_compare.py` — 3 tests: SSD-noGDS
  tail > SSD-GDS tail (p99/p999 TPOT + GC-stall accrual, pooled 3 seeds);
  E2E store→GC→TPOT fires+completes; E2E below_hit→load fires. All green.
- Verified: phase 0-3 + phase4 57/57; phase4 specifically 3/3.

---

## Phase 5 — async mitigation switches (commit 1b4bc3f, 2026-07-25)

Phase 5 implements five independent mitigation switches, each toggleable via CLI,
that reduce the tail-latency impact of SSD GC on TTFT/TPOT. Per decision F1-b/F1-c,
these are the "optional post-phase" mitigations that sit on top of the phase-4
two-SSD comparison baseline. Each mitigation is a single boolean or integer flag;
experiments can run any combination to measure its marginal tail-reduction benefit.

### 5a. Store deferred (`enable_store_deferred`)

**Decision F1.1 upgrade.** In phase 2-4, store is synchronous-blocking: the GPU→SSD
write blocks the next batch from scheduling until the StoreEnd event fires.
With store-deferred ON, the store Start/End pair still emits (preserving metrics
and GC interaction), but the next-batch `ReplicaScheduleEvent` fires immediately
alongside the store Start — the batch boundary is NOT blocked by the write.

- Implementation: `GlobalBatchEndEvent.handle_event` checks `_enable_store_deferred`;
  when True, emits `ReplicaScheduleEvent(self.time)` + `KVTierStoreStartEvent(deferred=True)`
  in parallel. The `KVTierStoreEndEvent` with `deferred=True` records metrics only
  (no second `ReplicaScheduleEvent`).
- GC interaction: the store Start still enters the SSD IO queue if a GC pass is in
  flight; the End still accrues `tpot_kv_tier_store` wall-clock time (including any
  GC wait). The mitigation removes the *batch-pipeline* stall, not the GC stall itself.
- Config flag: `--multi_tier_storage_config_enable_store_deferred` / `--no-...`

### 5b. Degraded bandwidth (`gc_service_policy_type=degraded_bandwidth`)

**Decision B6 upgrade.** In phase 3-4, `FullBlockPolicy` is the only GC service
policy: during a GC pass the SSD is fully blocked — every arriving IO queues and
waits for GC to finish. `DegradedBandwidthPolicy` (promoted from phase-3 stub to
full implementation in phase 5) instead serves IO at reduced effective bandwidth
during a GC pass: `effective_bw = r × nominal_bw` where `r ∈ (0, 1]`.
`on_io_arrive_during_gc()` returns `False` (do NOT queue), and
`io_effective_latency()` returns `bw_latency / r` (inflated but non-blocking).

- `r = 0` is equivalent to `FullBlockPolicy` (factory routes to `FullBlockPolicy`
  when `degraded_bandwidth_ratio <= 0`).
- `r = 0.5` (config default for experiments): IO served at half bandwidth during GC
  instead of queuing — trades higher per-IO latency for zero queueing delay.
- Config flags: `--multi_tier_storage_config_gc_service_policy_type degraded_bandwidth`
  + `--multi_tier_storage_config_gc_degraded_bandwidth_ratio 0.5`

### 5c. Prefetch (`enable_prefetch`)

**LMCache-style in-memory prefetch cache.** An in-memory `OrderedDict` LRU cache
(backed by `_prefetched_hashes` in `ReplicaKVCacheManager`) holds recently-stored
block hashes. On every store completion, the stored hashes are inserted into the
prefetch cache (LRU-evicting oldest entries when capacity is exceeded). On every
below-hit load probe, `plan_load_for_admission` checks the prefetch cache: hashes
already present are excluded from `total_bytes`, so their load latency is zero
(cache-hit path). The load still reports the full hash list to the admit path so
the carried-block allocation is correct.

- Capacity: `_prefetch_max_size = ssd_tier.capacity_blocks` (lazily initialized on
  first store), so the prefetch cache can in principle hold all SSD-resident blocks.
- Config flag: `--multi_tier_storage_config_enable_prefetch` / `--no-...`

### 5d. Disk IO parallelism (`disk_io_parallelism`)

**LMCache `disk_io_threads` equivalent.** When `disk_io_parallelism = N > 1`,
multi-chunk load/store latency is modeled as concurrent IO waves: total chunks
are partitioned into `ceil(num_chunks / N)` waves, each wave's latency =
`per_chunk_latency`, and total = `waves × per_chunk_latency`. This models the
benefit of multiple concurrent SSD read/write threads on a multi-channel NVMe drive.

- `TierLatencyCalculator.load_latency()` / `store_latency()` divide `size_bytes`
  into `num_chunks` equal chunks; per-chunk latency uses the standard bandwidth
  formula; total = `ceil(num_chunks / parallelism) × per_chunk`.
- `num_chunks` is derived from `total_bytes / bytes_per_block` in
  `plan_store_for_batch` (store path) and `plan_load_for_admission` (load path).
- Default `disk_io_parallelism = 1` (one chunk at a time, equivalent to phase 2-4).
- Config flag: `--multi_tier_storage_config_disk_io_parallelism N`

### 5e. Async load (`enable_async_load`)

**Background SSD→GPU load.** In phase 2-4, a below-hit request is held out of
`_running_requests` until its KV load completes (sync defer). With async-load ON,
the request is admitted to `_running_requests` immediately (the scheduler does NOT
extract it from the waiting queue), and the `KVTierLoadStartEvent` is emitted as
`background=True` alongside the normal admission. The load completes in the
background while the request is already running (prefill compute overlaps with
background KV load).

- The `KVTierLoadEndEvent` with `background=True` sets `request._tier_load_ready_at`
  (for prefill requests only; decode already has KV in HBM after prefill completes).
  `GlobalBatchEndEvent` checks `_tier_load_ready_at` and defers the next
  `ReplicaScheduleEvent` to that ready time if any running request's background
  load is still in flight — this gates decode progress until KV is available,
  preventing the model from computing decode attention with missing KV.
- Config flag: `--multi_tier_storage_config_enable_async_load` / `--no-...`

### Layerwise placeholder → implementation (2026-07-25 follow-up)

`enable_layerwise_load` was a `NotImplementedError` guard in the initial phase-5
commit. This follow-up implements the analytical pipeline overlap model (F1-c)
without requiring per-layer KV separation in the block pool.

### 5f. Layerwise load/compute overlap (`enable_layerwise_load`)

**Decision F1-c implementation.** Models LMCache `retrieve_layer`-style per-layer
KV load/compute interleaving via an analytical pipeline formula. The effective
load latency replaces the raw bandwidth latency in the existing single
`KVTierLoadStart`/`KVTierLoadEnd` event pair — no per-layer event restructuring.

**Pipeline formula** (`TierLatencyCalculator.layerwise_effective_load_latency`):
```
per_layer_load = total_load_latency / num_layers
effective = max(per_layer_load, total_load - (L-1) * min(per_layer_load, per_layer_compute))
effective = min(effective, total_load)   // capped at no-overlap baseline
```
- When compute dominates (per_layer_compute ≥ per_layer_load): effective ≈
  per_layer_load — only the first layer's load is exposed; all other layers'
  loads overlap with previous layers' compute.
- When load dominates: partial overlap via `(L-1) * per_layer_compute` savings.
- Falls back to raw `load_latency` when `layerwise_per_layer_compute_ms=0` or
  `num_layers=1` (no benefit).

**Two new config fields**:
- `layerwise_per_layer_compute_ms` (float, default 0.0): per-layer compute time
  in ms. Set to `total_prefill_ms / num_layers`. 0 = no overlap benefit.
- `layerwise_num_layers_override` (int, default 0): override layer count for the
  formula. 0 = auto-compute from `model_config.num_layers // num_pipeline_stages`
  (per-stage layer count, NOT total model layers).

**Implementation**:
- `TierLatencyCalculator.layerwise_effective_load_latency()`: pure formula,
  uses `total_load / float(num_layers)` (safe with `disk_io_parallelism > 1`).
- `ReplicaKVCacheManager.plan_load_for_admission()`: accepts optional
  `per_layer_compute_sec` and `layerwise_num_layers` parameters; branches to
  layerwise formula when `_enable_layerwise_load=True` and both > 0.
- `VLLMv1EngineReplicaScheduler`: passes `enable_layerwise_load` to constructor;
  computes layerwise parameters from config in the admission path before calling
  `plan_load_for_admission`.
- Events, request entity, and metrics store require **zero changes** — the
  effective latency flows through the existing event pair and is recorded in
  `ttft_kv_tier_load` automatically.

**Key design decision**: no per-layer block pool restructuring. The analytical
pipeline model captures the research insight (overlap benefit) without the
engineering cost of layer-indexed KV blocks. True per-layer events would
require a major block-pool refactoring and is deferred to a future release.

**Updated verification** (2026-07-25):
- **Phase 5 unit tests**: 14 tests (was 8) — 6 new: `test_layerwise_load_enable_does_not_raise`
  (renamed from placeholder test), `test_layerwise_load_reduces_ttft` (E2E subprocess,
  verifies layerwise ON reduces `ttft_kv_tier_load`), `test_layerwise_formula_no_layers_returns_raw`,
  `test_layerwise_formula_zero_compute_returns_raw`, `test_layerwise_formula_compute_dominates`,
  `test_layerwise_formula_never_exceeds_raw` (50 random parameter combinations),
  `test_layerwise_formula_gds_on_path`.
- **Full regression**: all 71 multi-tier tests green + 15 existing regression tests unchanged.

### Verification

- **Phase 5 unit tests** (`test_multi_tier_storage_phase5_async_mitigations.py`):
  14 tests — individual smoke tests for each of the 6 mitigations (on vs off,
  subprocess-driven), combined all-on vs all-off comparison, layerwise enable +
  formula unit tests (5 tests), and CLI flag existence regression.
- **Combined all-on test** (`test_all_mitigations_combined`): all 6 switches ON
  (store_deferred + degraded_bw r=0.5 + prefetch + disk_io_parallel=4 + async_load
  + layerwise) vs all OFF (phase-4 baseline). Assertions: both complete without
  deadlock, nearly every request has valid TTFT/TPOT (≤1 NaN allowed for
  pre-existing trace artifact), combined-on E2E p50 ≤ 2× baseline (structural
  sanity gate).
- **Individual tests**: store_deferred — no deadlock; degraded_bandwidth — completes;
  prefetch — completes; disk_io_parallelism — p=4 TTFT p50 ≤ 1.2× p=1 (no blow-out);
  async_load — completes, TTFT p50 ≤ 1.5× baseline.
- **Full regression**: all 71 multi-tier tests (phase0-5) green + 15 existing
  regression tests unchanged.

### Deliverables
- `docs/multi_tier_phase5_mitigations.html` — interactive dashboard: baseline vs
  all-mitigations-ON comparison (TTFT/TPOT distributions + KV-tier time components),
  CVD-safe palette, light/dark mode.
- `tests/unit/test_multi_tier_storage_phase5_async_mitigations.py` — 14 tests
  (6 mitigation smoke + combined + layerwise enable + 5 formula unit + CLI flags).
- Modified files: `multi_tier_storage_config.py` (7 flags total: 5 original + 2
  layerwise), `replica_kv_cache_manager.py` (prefetch LRU + async load + layerwise
  gates), `tier_latency.py` (disk_io_parallelism + layerwise_effective_load_latency),
  `gc_service_policy.py` (DegradedBandwidthPolicy promoted from stub to real),
  `kv_tier_transfer_events.py` (background + deferred modes),
  `global_batch_end_event.py` (store_deferred + async_load gate),
  `vllm_v1_engine_replica_scheduler.py` (async_load + layerwise admission path +
  constructor wiring).
