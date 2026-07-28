from frontier.types.base_int_enum import BaseIntEnum


class EventType(BaseIntEnum):
    REQUEST_ARRIVAL = 1
    REQUEST_END = 2
    REPLICA_SCHEDULE = 3
    BATCH_STAGE_END = 4
    CLUSTER_SCHEDULE = 5
    GLOBAL_SCHEDULE = 6
    MOE_READY = 7
    MOE_COLLECTIVE_SCHEDULE = 8
    PREFILL_SYNC = 9
    PREFILL_SYNC_COLLECTIVE = 10
    REPLICA_STAGE_SCHEDULE = 11
    BATCH_STAGE_ARRIVAL = 12
    BATCH_END = 13
    KV_CACHE_TRANSFER_START = 14
    KV_CACHE_TRANSFER_END = 15
    M2N_TRANSFER_START = 16
    M2N_TRANSFER_END = 17
    PERIODIC_SCHEDULE = 18
    EP_ALLTOALL_COMBINE_COLLECTIVE = 19
    EP_ALLTOALL_COMBINE_READY = 20
    CLUSTER_BATCH_END = 21
    GLOBAL_BATCH_END = 22
    DECODE_SYNC = 23
    DECODE_SYNC_COLLECTIVE = 24
    THINKING_ROUND_REQUEUE = 25
    # Phase 2 (multi-tier storage transport latency): two paired Start/End
    # event types per direction (load = SSD->GPU admit path; store = GPU->SSD
    # batch-end path). They carry no execution-time; their time interval IS the
    # transport latency (inserted between batch boundaries), see design J2.
    KV_TIER_LOAD_START = 26
    KV_TIER_LOAD_END = 27
    KV_TIER_STORE_START = 28
    KV_TIER_STORE_END = 29
    # Phase 3 (SSD GC random tail injection): a GCStart/GCEnd pair marks a single
    # in-flight GC pass. The pair is emitted atomically by SSDTier.maybe_fire_gc
    # at fire time (the End time = now + sampled lognormal stall). GCEnd flips
    # the SSD idle, releases the FIFO IO queue (one deferred KV-tier transport
    # End per queued IO), and probes the consecutive-fire (B7). GCStart only
    # carries the interval; GCEnd drives the state machine. MONOLITHIC only (J2).
    GC_START = 30
    GC_END = 31
    # Phase 6 (two-stage KV store): GPU->DRAM stage-1 completion event.
    # Splits the original single KVTierStoreEndEvent into two stages
    # matching LMCache's GPU->CPU memcpy (sync) + CPU->Disk (async).
    KV_TIER_STORE_STAGE1_END = 32
