"""Speedscope flame-graph exporter (evented profile format)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def to_speedscope(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Convert unified trace records to a Speedscope evented profile."""
    frames: Dict[str, int] = {}
    frames_list: List[Dict[str, str]] = []
    profiles: List[Dict[str, Any]] = []
    profile_events: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}

    def frame_index(name: str) -> int:
        if name not in frames:
            frames[name] = len(frames_list)
            frames_list.append({"name": name})
        return frames[name]

    max_end_ms = 0.0
    for record in records:
        if record.get("type") != "span":
            continue
        span = record["span"]
        kind = span["kind"]
        if kind not in ("STAGE", "OP", "COMM"):
            continue
        cluster = span.get("cluster") or "cluster"
        replica_id = int(span.get("replica_id") if span.get("replica_id") is not None else 0)
        key = (cluster, replica_id)
        events = profile_events.setdefault(key, [])
        start_ms = float(span["ts"]) * 1000.0
        dur_ms = float(span.get("dur_ms", 0.0))
        end_ms = start_ms + dur_ms
        max_end_ms = max(max_end_ms, end_ms)
        frame = frame_index(span["name"])
        events.append({"type": "O", "at": start_ms, "frame": frame})
        events.append({"type": "C", "at": end_ms, "frame": frame})

    for (cluster, replica_id), events in sorted(profile_events.items()):
        events.sort(key=lambda ev: (ev["at"], 0 if ev["type"] == "O" else 1))
        profiles.append(
            {
                "type": "evented",
                "name": f"{cluster}:replica{replica_id}",
                "unit": "milliseconds",
                "startValue": 0.0,
                "endValue": max_end_ms,
                "events": events,
            }
        )

    return {
        "$schema": "https://www.speedscope.app/file-format-schema.json",
        "exporter": "frontier-trace-export",
        "name": "frontier",
        "activeProfileIndex": 0,
        "shared": {"frames": frames_list},
        "profiles": profiles,
    }
