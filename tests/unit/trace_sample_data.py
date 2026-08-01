"""Shared synthetic trace records for trace tooling tests."""

from __future__ import annotations

from frontier.trace.schema import EventRecord, SpanRecord


def sample_records():
    """A small but structured trace: 4 requests, prefill/decode stages,
    ops, a TRANSFER span, and 220 causally-chained DES events."""
    records = [
        {
            "type": "meta",
            "version": 1,
            "simulation_info": {
                "sys_arch": "co-location",
                "simulation_mode": "offline",
                "clusters": ["MONOLITHIC"],
            },
        }
    ]
    for req in range(4):
        base_ms = req * 20.0
        request = SpanRecord(
            span_id=f"req:{req}",
            kind="REQUEST",
            name=f"request:{req}",
            ts=base_ms / 1000.0,
            dur_ms=500.0,
            request_ids=[str(req)],
            attrs={
                "ttft_ms": 50.0 + req * 5.0,
                "tpot_ms": 3.0 + req,
                "num_prefill_tokens": 64,
                "num_decode_tokens": 8,
                "completed_at": (base_ms + 500.0) / 1000.0,
                "preemption_count": 0,
            },
        )
        records.append(request.to_dict())

        stage_specs = [
            ("prefill", 0.0, 300.0, 64),
            ("decode", 350.0, 100.0, 1),
        ]
        for stage_seq, (tag, stage_offset, stage_dur, tokens) in enumerate(stage_specs):
            stage = SpanRecord(
                span_id=f"stage:MONOLITHIC:0:{req}:{stage_seq}",
                kind="STAGE",
                name=f"stage:{stage_seq}",
                ts=(base_ms + stage_offset) / 1000.0,
                dur_ms=stage_dur,
                cluster="MONOLITHIC",
                replica_id=0,
                stage_id=stage_seq,
                batch_id=req,
                request_ids=[str(req)],
                attrs={"model_time_ms": stage_dur, "num_tokens": tokens},
            )
            records.append(stage.to_dict())
            cursor = base_ms + stage_offset
            for op_seq, op_name in enumerate(
                ("attn_pre_proj", "attn_prefill", "mlp_up_proj", "mlp_down_proj")
            ):
                op = SpanRecord(
                    span_id=f"op:MONOLITHIC:0:{req}:{stage_seq}:{op_seq}",
                    kind="OP",
                    name=op_name,
                    ts=(cursor + op_seq * 50.0) / 1000.0,
                    dur_ms=50.0,
                    parent_span_id=stage.span_id,
                    cluster="MONOLITHIC",
                    replica_id=0,
                    stage_id=stage_seq,
                    layer_id=op_seq,
                    batch_id=req,
                    request_ids=[str(req)],
                    attrs={
                        "op_type": "COMPUTE",
                        "num_tokens": [tokens],
                        "tensor_shape": {"input": [tokens, 4096]},
                    },
                )
                records.append(op.to_dict())

    records.append(
        SpanRecord(
            span_id="transfer:MONOLITHIC:0:0",
            kind="TRANSFER",
            name="kv_cache_transfer",
            ts=0.32,
            dur_ms=5.0,
            cluster="MONOLITHIC",
            replica_id=0,
            batch_id=0,
            request_ids=["0"],
            attrs={"kv_cache_size_bytes": 12345},
        ).to_dict()
    )

    for i in range(1, 221):
        event = EventRecord(
            event_id=i,
            time=i * 0.001,
            event_type=(
                "RequestArrivalEvent",
                "GlobalScheduleEvent",
                "ReplicaScheduleEvent",
                "BatchStageArrivalEvent",
                "BatchStageEndEvent",
            )[i % 5],
            producer_event_id=i - 1 if i > 1 else None,
            produced_event_ids=[i + 1] if i < 220 else None,
            handle_duration_ms=0.01,
            attrs={"request_id": i % 4},
        )
        records.append(event.to_dict())
    return records
