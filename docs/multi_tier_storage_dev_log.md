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

## Next: Phase 2 — deterministic KV transport latency
- load/store sync blocking, incremental store (D2), offload_prompt_only switch
  (L1), GDS on=1-seg / off=2-seg serial (P2.1), load blocks only the requesting
  admission (P2.2), store blocks batch->next (F1.1), local transfer event pair
  + `_kv_tier_load_time` + metrics `TTFT_KV_TIER_LOAD`, NOT into ExecutionTime
  (J2). Hooks: load=_prepare_prefix_cache_admission post-probe;
  store=global_batch_end_event prefill_completed_this_call.
