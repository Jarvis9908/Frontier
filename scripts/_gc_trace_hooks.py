#!/usr/bin/env python3
"""Comprehensive GC trace hooks — 细粒度追踪 Frontier 推理仿真的每个环节。

注入点覆盖:
  - Request 生命周期: arrival, waiting, running, prefill_start/end, decode, complete
  - KV Cache 操作: block allocation, free, prefix cache hit/miss, below-hit probe
  - Multi-tier: store chunks, load hashes, prefetch, layerwise, async/deferred
  - SSD GC 状态机: write_counter, busy/idle, plan_io, fire, release
  - Scheduler: schedule iterations, batch formation, token budget
  - Compute: batch stage start/end (per-operator)

输出双格式:
  - gc_trace_events.jsonl  — 结构化事件 (每个一行 JSON)
  - gc_trace_chrome.json    — Chrome Trace 格式 (在 chrome://tracing 中可视化)
"""

import json
import os
import sys
import time as _time
from pathlib import Path

# ── 输出配置 ─────────────────────────────────────────────────────────────
_TRACE_OUT = Path(os.environ.get("_GC_TRACE_OUT", "outputs/gc_trace/default"))
_TRACE_OUT.mkdir(parents=True, exist_ok=True)
_TRACE_F = (_TRACE_OUT / "gc_trace_events.jsonl").open("w", encoding="utf-8")
_TRACE_START_WALL = _time.time()

# Chrome trace 事件缓冲区
_CHROME_EVENTS: list[dict] = []

# Request 状态追踪 (request_id -> last_state_start_time)
_REQ_STATE: dict[int, dict] = {}
_REQ_PREFILL_DONE: set = set()

# PID 分配:
#  0 = Compute (batch stages)
#  1 = SSD GC
#  2 = KV Store
#  3 = KV Load
#  4 = Request Lifecycle (tid=request_id)
#  5 = KV Cache Ops (tid=replica_id)
#  6 = Scheduler (tid=replica_id)
PID_COMPUTE = 0
PID_GC = 1
PID_KV_STORE = 2
PID_KV_LOAD = 3
PID_REQUEST = 4
PID_KV_CACHE = 5
PID_SCHEDULER = 6


def _ts():
    return _time.time() - _TRACE_START_WALL


def _emit(evt: dict):
    """写入 JSONL 事件。"""
    evt["wall_s"] = round(_ts(), 6)
    _TRACE_F.write(json.dumps(evt, ensure_ascii=False) + "\n")
    _TRACE_F.flush()


def _ct(ph: str, name: str, ts_us: float, pid: int, tid: int = 0,
        cat: str = "", dur_us: float = 0, args: dict | None = None):
    """添加 Chrome Trace 事件。ph: B/E/X/i, ts/dur 单位微秒。"""
    evt = {"name": name, "ph": ph, "ts": ts_us, "pid": pid, "tid": tid, "cat": cat}
    if dur_us > 0:
        evt["dur"] = dur_us
    if args:
        evt["args"] = args
    _CHROME_EVENTS.append(evt)


def _ct_instant(name: str, ts_us: float, pid: int, tid: int = 0,
                cat: str = "", args: dict | None = None):
    """Chrome Trace instant 事件 (single point marker)。"""
    _ct("i", name, ts_us, pid, tid, cat, args=args)


def _ct_span_begin(name: str, ts_us: float, pid: int, tid: int,
                   cat: str = "", args: dict | None = None):
    """Chrome Trace B (begin) 事件。"""
    _ct("B", name, ts_us, pid, tid, cat, args=args)


def _ct_span_end(name: str, ts_us: float, pid: int, tid: int,
                 cat: str = "", args: dict | None = None):
    """Chrome Trace E (end) 事件。"""
    _ct("E", name, ts_us, pid, tid, cat, args=args)


def _ct_span(name: str, ts_us: float, dur_us: float, pid: int, tid: int = 0,
             cat: str = "", args: dict | None = None):
    """Chrome Trace X (complete) 事件。"""
    _ct("X", name, ts_us, pid, tid, cat, dur_us=max(0, dur_us), args=args)


def _us(t_sec: float) -> float:
    """秒 -> 微秒 (Chrome Trace 时间单位)。"""
    return t_sec * 1e6


def _req_state_begin(req_id: int, state: str, t_sec: float):
    """记录 request 进入某个状态 (instant event only, no span)."""
    if t_sec > 0:
        _ct_instant(f"{state}", _us(t_sec), PID_REQUEST, 0,
                    cat="request",
                    args={"request_id": req_id, "state": state, "phase": "begin"})


def _req_state_end(req_id: int, state: str, t_sec: float, extra=None):
    """记录 request 离开某个状态 (instant event only, no span)."""
    if t_sec > 0:
        _ct_instant(f"{state}_END", _us(t_sec), PID_REQUEST, 0,
                    cat="request",
                    args=dict({"request_id": req_id, "state": state, "phase": "end"},
                              **(extra or {})))


def _install_hooks():
    """安装所有 monkey-patch hooks。"""

    # ═══════════════════════════════════════════════════════════════════
    # 1. Request 生命周期 — 追踪每个请求的完整状态转换
    # ═══════════════════════════════════════════════════════════════════
    from frontier.entities.request import Request

    _orig_request_init = Request.__init__

    def _patched_request_init(self, *args, **kwargs):
        _orig_request_init(self, *args, **kwargs)
        _emit({"type": "REQUEST_CREATED", "sim_time_s": 0,
               "request_id": self.id,
               "num_prefill_tokens": self.num_prefill_tokens,
               "num_decode_tokens": self.num_decode_tokens})

    Request.__init__ = _patched_request_init

    _orig_on_batch_end = Request.on_batch_end

    def _patched_on_batch_end(self, time, num_tokens_processed, cluster_type):
        was_prefill_complete = getattr(self, "is_prefill_complete", False)
        _orig_on_batch_end(self, time, num_tokens_processed, cluster_type)
        is_prefill_complete = getattr(self, "is_prefill_complete", False)

        # Prefill 完成 (仅第一次)
        if is_prefill_complete and not was_prefill_complete:
            _req_state_end(self.id, "PREFILL", time)
            _req_state_begin(self.id, "DECODE", time)
            if self.id not in _REQ_PREFILL_DONE:
                _REQ_PREFILL_DONE.add(self.id)
                _emit({"type": "REQUEST_PREFILL_COMPLETE",
                       "sim_time_s": round(time, 9),
                       "request_id": self.id,
                       "num_prefill_tokens": self.num_prefill_tokens,
                       "num_processed_tokens": self.num_processed_tokens})

        # 请求完成
        if self.completed and self.id in _REQ_PREFILL_DONE:
            _req_state_end(self.id, "DECODE", time)
            _emit({"type": "REQUEST_COMPLETED",
                   "sim_time_s": round(time, 9),
                   "request_id": self.id})

    Request.on_batch_end = _patched_on_batch_end

    # ═══════════════════════════════════════════════════════════════════
    # 2. Scheduler — 追踪调度迭代和请求状态转换
    # ═══════════════════════════════════════════════════════════════════
    from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
        VLLMv1EngineReplicaScheduler,
    )

    _orig_schedule = VLLMv1EngineReplicaScheduler._schedule_waiting_requests

    def _patched_schedule(self, token_budget):
        t = self._current_schedule_time
        replica_id = self._replica_id

        if t > 0:
            _ct_instant("SCHEDULE_ITER", _us(t), PID_SCHEDULER, 0,
                        cat="scheduler",
                        args={"replica_id": replica_id,
                              "waiting": len(self._request_queue),
                              "running": len(self._running_requests),
                              "token_budget": token_budget})

        # 追踪请求进入 running 状态
        running_before = set(r.id for r in self._running_requests)
        result = _orig_schedule(self, token_budget)
        running_after = set(r.id for r in self._running_requests)

        # 新加入 running 的请求
        for rid in running_after - running_before:
            if rid not in _REQ_PREFILL_DONE:
                _req_state_end(rid, "WAITING", t)
                _req_state_begin(rid, "PREFILL", t)

        _emit({"type": "SCHEDULE_ITERATION",
               "sim_time_s": round(t, 9),
               "replica_id": replica_id,
               "waiting_before": len(self._request_queue),
               "running_before": len(running_before),
               "running_after": len(running_after),
               "token_budget": token_budget})
        return result

    VLLMv1EngineReplicaScheduler._schedule_waiting_requests = _patched_schedule

    # ═══════════════════════════════════════════════════════════════════
    # 3. Request 进入 waiting queue
    # ═══════════════════════════════════════════════════════════════════
    from frontier.events.request_arrival_event import RequestArrivalEvent

    _orig_arrival_handle = RequestArrivalEvent.handle_event

    def _patched_arrival_handle(self, scheduler, metrics_store):
        req = self._request
        _emit({"type": "REQUEST_ARRIVAL",
               "sim_time_s": round(self.time, 9),
               "request_id": req.id,
               "num_prefill_tokens": req.num_prefill_tokens,
               "num_decode_tokens": req.num_decode_tokens})
        _req_state_begin(req.id, "WAITING", self.time)
        return _orig_arrival_handle(self, scheduler, metrics_store)

    RequestArrivalEvent.handle_event = _patched_arrival_handle

    # ═══════════════════════════════════════════════════════════════════
    # 4. KV Cache 操作 — block 分配/释放, prefix cache, below-hit
    # ═══════════════════════════════════════════════════════════════════
    from frontier.kv_cache.replica_kv_cache_manager import ReplicaKVCacheManager

    _orig_allocate_slots = ReplicaKVCacheManager.allocate_slots
    _orig_free = ReplicaKVCacheManager.free
    _orig_plan_load = ReplicaKVCacheManager.plan_load_for_admission
    _orig_plan_store = ReplicaKVCacheManager.plan_store_for_batch

    def _patched_allocate_slots(self, request, num_new_tokens,
                                new_computed_blocks=None, **kwargs):
        computed = new_computed_blocks or []
        result = _orig_allocate_slots(self, request, num_new_tokens,
                                       new_computed_blocks=new_computed_blocks,
                                       **kwargs)
        # result is Optional[list[KVCacheBlock]]
        num_blocks = len(result) if result else 0
        is_below_hit = bool(computed)
        _emit({"type": "KV_ALLOCATE",
               "request_id": request.id,
               "num_new_tokens": num_new_tokens,
               "num_blocks_allocated": num_blocks,
               "computed_blocks": len(computed),
               "below_hit": is_below_hit})
        return result

    ReplicaKVCacheManager.allocate_slots = _patched_allocate_slots

    def _patched_free(self, request, **kwargs):
        num_used_before = self.num_used_blocks
        result = _orig_free(self, request, **kwargs)
        num_used_after = self.num_used_blocks
        freed = num_used_before - num_used_after
        if freed > 0:
            _emit({"type": "KV_FREE",
                   "request_id": request.id,
                   "blocks_freed": freed,
                   "used_after": num_used_after})
        return result

    ReplicaKVCacheManager.free = _patched_free

    # ── plan_load_for_admission: 追踪 below-hit 细节 ──
    def _patched_plan_load(self, request, per_layer_compute_sec=0.0,
                            layerwise_num_layers=0):
        latency, total_bytes, hashes = _orig_plan_load(
            self, request, per_layer_compute_sec, layerwise_num_layers)
        if hashes:
            prefetch_hits = 0
            if self._enable_prefetch and self._prefetched_hashes:
                prefetch_hits = sum(1 for h in hashes
                                    if h in self._prefetched_hashes)
            _emit({"type": "BELOW_HIT_PROBE",
                   "request_id": request.id,
                   "num_hashes": len(hashes),
                   "total_bytes": total_bytes,
                   "load_latency_s": round(latency, 9),
                   "prefetch_hits": prefetch_hits,
                   "layerwise": (self._enable_layerwise_load
                                 and per_layer_compute_sec > 0),
                   "async": self._enable_async_load})
        return latency, total_bytes, hashes

    ReplicaKVCacheManager.plan_load_for_admission = _patched_plan_load

    # ── plan_store_for_batch: 追踪 store 细节 ──
    def _patched_plan_store(self, requests, is_decode_batch=False, now=0.0):
        latency, total_bytes, touched, gc_events = _orig_plan_store(
            self, requests, is_decode_batch=is_decode_batch, now=now)
        if touched:
            rids = [r.id for r in touched]
            num_new_chunks = total_bytes // max(1, self._ssd_tier.bytes_per_block)
            _emit({"type": "STORE_PLAN",
                   "sim_time_s": round(now, 9),
                   "request_ids": rids,
                   "total_bytes": total_bytes,
                   "num_chunks": num_new_chunks,
                   "latency_s": round(latency, 9),
                   "is_decode": is_decode_batch,
                   "gc_events": len(gc_events),
                   "deferred": self._enable_store_deferred,
                   "prefetch": self._enable_prefetch})
        return latency, total_bytes, touched, gc_events

    ReplicaKVCacheManager.plan_store_for_batch = _patched_plan_store

    # ═══════════════════════════════════════════════════════════════════
    # 5. SSD GC 状态机 (ported from v1 + enhanced)
    # ═══════════════════════════════════════════════════════════════════
    from frontier.kv_cache.multi_tier_storage.ssd_tier import SSDTier as _SSDTier

    _orig_store_blocks = _SSDTier.store_blocks
    _orig_record_write = _SSDTier.record_write
    _orig_maybe_fire_gc = _SSDTier.maybe_fire_gc
    _orig_plan_io = _SSDTier.plan_io
    _orig_on_gc_end = _SSDTier.on_gc_end

    def _patched_store_blocks(self, block_hashes):
        newly, evicted = _orig_store_blocks(self, block_hashes)
        if newly or evicted:
            _emit({"type": "SSD_STORE_BLOCKS",
                   "newly_inserted": len(newly),
                   "evicted": len(evicted),
                   "num_stored": self.num_stored_blocks,
                   "capacity": self.capacity_blocks})
        return newly, evicted

    _SSDTier.store_blocks = _patched_store_blocks

    def _patched_record_write(self, now, write_bytes):
        prev_counter = self._gc_write_counter
        prev_busy = self._gc_busy
        result = _orig_record_write(self, now, write_bytes)
        gc_fired = len(result) > 0
        if write_bytes > 0 or gc_fired:
            _emit({"type": "SSD_RECORD_WRITE",
                   "sim_time_s": round(now, 9),
                   "write_bytes": write_bytes,
                   "write_counter": self._gc_write_counter,
                   "threshold": self.gc_threshold_bytes,
                   "delta": self._gc_write_counter - prev_counter,
                   "was_busy": prev_busy, "is_busy": self._gc_busy,
                   "gc_fired": gc_fired,
                   "gc_free_at": round(self._gc_free_at, 9)
                   if self._gc_free_at > float("-inf") else None})
            _ct_instant("SSD_WRITE", _us(now), PID_GC, 0, cat="gc",
                        args={"bytes": write_bytes,
                              "counter": self._gc_write_counter,
                              "threshold": self.gc_threshold_bytes,
                              "gc_fired": gc_fired})
        return result

    _SSDTier.record_write = _patched_record_write

    def _patched_maybe_fire_gc(self, now):
        prev_counter = self._gc_write_counter
        prev_threshold = self.gc_threshold_bytes
        result = _orig_maybe_fire_gc(self, now)
        if result:
            stall = self._gc_free_at - now
            _emit({"type": "GC_FIRE",
                   "sim_time_s": round(now, 9),
                   "stall_s": round(stall, 9),
                   "stall_ms": round(stall * 1000, 3),
                   "gc_free_at": round(self._gc_free_at, 9),
                   "write_counter": prev_counter,
                   "counter_at_last_fire": self._gc_counter_at_last_fire,
                   "threshold": prev_threshold,
                   "io_queue_depth": self.io_queue_depth,
                   "num_stored_blocks": self.num_stored_blocks})
            # GC span as B/E pair (already handled by GC events)
        return result

    _SSDTier.maybe_fire_gc = _patched_maybe_fire_gc

    def _patched_plan_io(self, emit_at, bw_latency, build_end_event):
        enqueued, end_time, gc_events = _orig_plan_io(
            self, emit_at, bw_latency, build_end_event)
        _emit({"type": "SSD_PLAN_IO",
               "sim_time_s": round(emit_at, 9),
               "bw_latency_s": round(bw_latency, 9),
               "is_busy": self._gc_busy, "enqueued": enqueued,
               "end_time": round(end_time, 9) if end_time is not None else None,
               "queue_depth": self.io_queue_depth,
               "gc_free_at": round(self._gc_free_at, 9)
               if self._gc_free_at > float("-inf") else None})
        return enqueued, end_time, gc_events

    _SSDTier.plan_io = _patched_plan_io

    def _patched_on_gc_end(self, gc_end_time):
        _emit({"type": "GC_ON_END_ENTER",
               "sim_time_s": round(gc_end_time, 9),
               "io_queue_depth": self.io_queue_depth,
               "write_counter": self._gc_write_counter,
               "counter_at_last_fire": self._gc_counter_at_last_fire,
               "threshold": self.gc_threshold_bytes,
               "delta_since_fire": (self._gc_write_counter
                                    - self._gc_counter_at_last_fire)})
        result = _orig_on_gc_end(self, gc_end_time)
        from frontier.types.event_type import EventType
        chained = sum(1 for e in result
                      if hasattr(e, '_event_type')
                      and e._event_type == EventType.GC_START)
        released = sum(1 for e in result
                       if hasattr(e, '_event_type')
                       and e._event_type not in (EventType.GC_START,
                                                  EventType.GC_END))
        _emit({"type": "GC_ON_END_EXIT",
               "sim_time_s": round(gc_end_time, 9),
               "released_ios": released, "chained_gc": chained > 0,
               "io_queue_depth_after": self.io_queue_depth,
               "is_busy": self._gc_busy,
               "write_counter": self._gc_write_counter})
        return result

    _SSDTier.on_gc_end = _patched_on_gc_end

    # ═══════════════════════════════════════════════════════════════════
    # 6. KV 传输事件 (Load/Store Start/End)
    # ═══════════════════════════════════════════════════════════════════
    from frontier.events.kv_tier_transfer_events import (
        KVTierLoadStartEvent, KVTierLoadEndEvent,
        KVTierStoreStartEvent, KVTierStoreEndEvent,
    )

    _orig_load_start_handle = KVTierLoadStartEvent.handle_event
    _orig_load_end_handle = KVTierLoadEndEvent.handle_event
    _orig_store_start_handle = KVTierStoreStartEvent.handle_event
    _orig_store_end_handle = KVTierStoreEndEvent.handle_event

    def _patched_load_start_handle(self, scheduler, metrics_store):
        bg = getattr(self, "_background", False)
        _emit({"type": "KV_LOAD_START",
               "sim_time_s": round(self.time, 9),
               "request_id": self._request.id,
               "latency_s": round(self._load_latency_sec, 9),
               "num_hashes": len(self._load_hashes),
               "background": bg})
        _ct_span_begin("KV_Load" if not bg else "KV_Load_ASYNC",
                       _us(self.time), PID_KV_LOAD, self._request.id,
                       cat="kv_load",
                       args={"request_id": self._request.id,
                             "hashes": len(self._load_hashes),
                             "background": bg})
        return _orig_load_start_handle(self, scheduler, metrics_store)

    KVTierLoadStartEvent.handle_event = _patched_load_start_handle

    def _patched_load_end_handle(self, scheduler, metrics_store):
        duration = max(0.0, self.time - self._start_time)
        bg = getattr(self, "_background", False)
        _emit({"type": "KV_LOAD_END",
               "sim_time_s": round(self.time, 9),
               "request_id": self._request.id,
               "duration_s": round(duration, 9),
               "start_time": round(self._start_time, 9),
               "background": bg})
        _ct_span_end("KV_Load" if not bg else "KV_Load_ASYNC",
                     _us(self.time), PID_KV_LOAD, self._request.id,
                     cat="kv_load",
                     args={"request_id": self._request.id,
                           "duration_us": round(duration * 1e6, 1),
                           "background": bg})
        return _orig_load_end_handle(self, scheduler, metrics_store)

    KVTierLoadEndEvent.handle_event = _patched_load_end_handle

    def _patched_store_start_handle(self, scheduler, metrics_store):
        df = getattr(self, "_deferred", False)
        rids = [r.id for r in self._requests]
        _emit({"type": "KV_STORE_START",
               "sim_time_s": round(self.time, 9),
               "num_requests": len(self._requests),
               "request_ids": rids,
               "total_bytes": self._total_bytes,
               "latency_s": round(self._store_latency_sec, 9),
               "deferred": df})
        name = "KV_Store_DEFER" if df else "KV_Store"
        _ct_span_begin(name, _us(self.time), PID_KV_STORE, self._replica_id,
                       cat="kv_store",
                       args={"request_ids": rids,
                             "bytes": self._total_bytes,
                             "deferred": df})
        return _orig_store_start_handle(self, scheduler, metrics_store)

    KVTierStoreStartEvent.handle_event = _patched_store_start_handle

    def _patched_store_end_handle(self, scheduler, metrics_store):
        duration = max(0.0, self.time - self._start_time)
        df = getattr(self, "_deferred", False)
        rids = [r.id for r in self._requests]
        _emit({"type": "KV_STORE_END",
               "sim_time_s": round(self.time, 9),
               "num_requests": len(self._requests),
               "request_ids": rids,
               "duration_s": round(duration, 9),
               "start_time": round(self._start_time, 9),
               "total_bytes": self._total_bytes,
               "deferred": df})
        name = "KV_Store_DEFER" if df else "KV_Store"
        _ct_span_end(name, _us(self.time), PID_KV_STORE, self._replica_id,
                     cat="kv_store",
                     args={"duration_us": round(duration * 1e6, 1),
                           "deferred": df})
        return _orig_store_end_handle(self, scheduler, metrics_store)

    KVTierStoreEndEvent.handle_event = _patched_store_end_handle

    # ═══════════════════════════════════════════════════════════════════
    # 7. GC 事件
    # ═══════════════════════════════════════════════════════════════════
    from frontier.events.gc_events import GCStartEvent, GCEndEvent

    _orig_gc_start_handle = GCStartEvent.handle_event
    _orig_gc_end_handle = GCEndEvent.handle_event

    def _patched_gc_start_handle(self, scheduler, metrics_store):
        stall_s = self._gc_end_time - self.time
        _emit({"type": "EVENT_GC_START",
               "sim_time_s": round(self.time, 9),
               "gc_end_time": round(self._gc_end_time, 9),
               "stall_s": round(stall_s, 9),
               "io_queue_depth": self._ssd_tier.io_queue_depth,
               "write_counter": self._ssd_tier.gc_write_counter})
        _ct_span_begin("SSD_GC", _us(self.time), PID_GC, 0, cat="gc",
                       args={"stall_ms": round(stall_s * 1000, 1),
                             "write_counter": self._ssd_tier.gc_write_counter})
        return _orig_gc_start_handle(self, scheduler, metrics_store)

    GCStartEvent.handle_event = _patched_gc_start_handle

    def _patched_gc_end_handle(self, scheduler, metrics_store):
        _emit({"type": "EVENT_GC_END",
               "sim_time_s": round(self.time, 9),
               "io_queue_depth_before": self._ssd_tier.io_queue_depth,
               "write_counter": self._ssd_tier.gc_write_counter})
        _ct_span_end("SSD_GC", _us(self.time), PID_GC, 0, cat="gc",
                     args={"write_counter": self._ssd_tier.gc_write_counter})
        return _orig_gc_end_handle(self, scheduler, metrics_store)

    GCEndEvent.handle_event = _patched_gc_end_handle

    # ═══════════════════════════════════════════════════════════════════
    # 8. Batch Stage Compute — 增强已有的 compute events
    # ═══════════════════════════════════════════════════════════════════
    from frontier.events.batch_stage_end_event import BatchStageEndEvent

    _orig_batch_stage_handle = BatchStageEndEvent.handle_event

    def _patched_batch_stage_handle(self, scheduler, metrics_store):
        stage = self._batch_stage
        _emit({"type": "BATCH_STAGE_END",
               "sim_time_s": round(self.time, 9),
               "batch_id": stage._batch_id,
               "request_ids": stage.request_ids,
               "num_tokens": stage._num_tokens,
               "execution_time_s": round(stage._execution_time, 9),
               "pipeline_stage": stage._pipeline_stage,
               "replica_id": stage._replica_id,
               "is_decode": stage._is_decode if hasattr(stage, '_is_decode') else False})
        return _orig_batch_stage_handle(self, scheduler, metrics_store)

    BatchStageEndEvent.handle_event = _patched_batch_stage_handle

    # ═══════════════════════════════════════════════════════════════════
    # 9. Simulator 生命周期
    # ═══════════════════════════════════════════════════════════════════
    from frontier.simulator import Simulator

    _orig_run = Simulator.run

    def _patched_run(self):
        _emit({"type": "SIM_START", "wall_s": _ts()})
        try:
            return _orig_run(self)
        finally:
            _emit({"type": "SIM_END", "wall_s": _ts()})
            # Final SSD state snapshot
            try:
                for cs in self._global_scheduler._cluster_schedulers.values():
                    for rs in cs._replica_schedulers:
                        mgr = getattr(rs, "_kv_cache_manager", None)
                        if mgr is not None and mgr.ssd_tier is not None:
                            ssd = mgr.ssd_tier
                            _emit({"type": "SSD_FINAL_STATE",
                                   "write_counter": ssd.gc_write_counter,
                                   "threshold": ssd.gc_threshold_bytes,
                                   "num_stored_blocks": ssd.num_stored_blocks,
                                   "capacity_blocks": ssd.capacity_blocks,
                                   "is_busy": ssd.is_busy(),
                                   "io_queue_depth": ssd.io_queue_depth})
            except Exception:
                pass
            # Write Chrome trace
            _write_chrome_trace()
            _TRACE_F.close()

    Simulator.run = _patched_run

    print("TRACE_HOOKS_LOADED", flush=True)


def _write_chrome_trace():
    """将 _CHROME_EVENTS 合并到 simulator 的 chrome_trace.json。"""
    try:
        # 也写入独立的 hooks-only chrome trace
        chrome_file = _TRACE_OUT / "gc_trace_chrome.json"
        with open(chrome_file, "w", encoding="utf-8") as f:
            json.dump({"traceEvents": _CHROME_EVENTS}, f, ensure_ascii=False)
    except Exception:
        pass


# Auto-install on import
_install_hooks()
