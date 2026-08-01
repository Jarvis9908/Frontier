"""Speedscope flame-graph exporter (evented profile format)."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple


_SPAN_KINDS = ("STAGE", "OP", "COMM")

# Quantization grid for timestamps (milliseconds). The simulator stores ts in
# seconds and durations in ms, so adjacent spans that should be back-to-back
# can differ by ~1e-13 ms due to float64 rounding. Speedscope's evented format
# needs a strict non-decreasing timeline, so boundary ties are snapped onto a
# 1 ns grid that is far below any real span duration.
_TIME_QUANTUM_MS = 1e-6


def _frame_registry() -> Tuple[Dict[str, int], List[Dict[str, str]]]:
    frames: Dict[str, int] = {}
    frames_list: List[Dict[str, str]] = []

    def frame_index(name: str) -> int:
        if name not in frames:
            frames[name] = len(frames_list)
            frames_list.append({"name": name})
        return frames[name]

    return frames, frames_list


def _collect_spans(
    records: Iterable[Dict[str, Any]],
) -> Dict[Tuple[str, int], List[Dict[str, Any]]]:
    spans_by_profile: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for record in records:
        if record.get("type") != "span":
            continue
        span = record["span"]
        if span.get("kind") not in _SPAN_KINDS:
            continue
        cluster = span.get("cluster") or "cluster"
        replica_id = int(
            span.get("replica_id") if span.get("replica_id") is not None else 0
        )
        spans_by_profile.setdefault((cluster, replica_id), []).append(span)
    return spans_by_profile


def _build_evented_events(
    spans: List[Dict[str, Any]],
    frame_index,
) -> List[Dict[str, Any]]:
    """Build a stack-valid Speedscope evented event stream.

    Speedscope's evented format is a strict call stack: every close must pop
    the frame that is currently on top of the stack. Trace records are not
    guaranteed to arrive parent-first (the simulator emits op spans before the
    stage that contains them), so we rebuild the span tree and sweep the
    timeline, emitting closes before opens at each timestamp boundary.
    """

    nodes: Dict[str, Dict[str, Any]] = {}
    for span in spans:
        span_id = span.get("span_id")
        if span_id is None:
            continue
        if span_id in nodes:
            continue
        start_ms = float(span["ts"]) * 1000.0
        dur_ms = max(0.0, float(span.get("dur_ms", 0.0)))
        nodes[span_id] = {
            "id": span_id,
            "name": span.get("name", span_id),
            "frame": frame_index(span.get("name", span_id)),
            "parent": span.get("parent_span_id"),
            "start": start_ms,
            "end": start_ms + dur_ms,
            "children": [],
            "depth": 0,
        }

    if not nodes:
        return []

    for node in nodes.values():
        parent = node["parent"]
        if parent is not None and parent in nodes:
            nodes[parent]["children"].append(node["id"])

    # Quantize and clamp span boundaries so siblings are strictly sequential
    # and children stay inside their parent. This absorbs float64 noise at
    # back-to-back boundaries while keeping every real duration intact.
    def quantize(value: float) -> float:
        return round(value / _TIME_QUANTUM_MS) * _TIME_QUANTUM_MS

    def clamp_siblings(group_ids: List[str]) -> None:
        group_ids.sort(
            key=lambda nid: (nodes[nid]["start"], nodes[nid]["end"], nodes[nid]["name"])
        )
        prev_end = None
        for nid in group_ids:
            node = nodes[nid]
            if prev_end is not None and node["start"] < prev_end:
                node["start"] = prev_end
            if node["end"] < node["start"]:
                node["end"] = node["start"]
            prev_end = node["end"]

    roots = [node for node in nodes.values() if node["parent"] not in nodes]
    roots.sort(key=lambda n: (n["start"], n["end"], n["name"]))
    for root in roots:
        root["start"] = quantize(root["start"])
        root["end"] = max(root["start"], quantize(root["end"]))
    clamp_siblings([root["id"] for root in roots])

    pending = list(roots)
    while pending:
        node = pending.pop()
        children = [nodes[cid] for cid in node["children"]]
        for child in children:
            child["start"] = max(node["start"], quantize(child["start"]))
            child["end"] = min(node["end"], max(child["start"], quantize(child["end"])))
            if child["end"] < child["start"]:
                child["end"] = child["start"]
            pending.append(child)
        clamp_siblings([child["id"] for child in children])

    # Compute depths and deterministic child ordering (parent before child).
    def assign_depth(node_id: str, depth: int) -> None:
        node = nodes[node_id]
        node["depth"] = max(node["depth"], depth)
        node["children"].sort(
            key=lambda cid: (nodes[cid]["start"], nodes[cid]["end"], nodes[cid]["name"])
        )
        for child_id in node["children"]:
            assign_depth(child_id, depth + 1)

    roots.sort(key=lambda n: (n["start"], n["end"], n["name"]))
    for root in roots:
        assign_depth(root["id"], 0)

    events: List[Dict[str, Any]] = []
    stack: List[str] = []

    def emit_open(node_id: str, at: float) -> None:
        node = nodes[node_id]
        events.append({"type": "O", "at": at, "frame": node["frame"]})
        stack.append(node_id)

    def emit_close(node_id: str, at: float) -> None:
        node = nodes[node_id]
        if not stack or stack[-1] != node_id:
            raise ValueError(
                f"Invalid span nesting: close of {node['name']!r} ({node_id}) "
                "does not match the current top of the evented stack"
            )
        events.append({"type": "C", "at": at, "frame": node["frame"]})
        stack.pop()

    def emit_zero_chain(node_id: str, at: float) -> None:
        """Emit a zero-duration subtree as open/close pairs."""
        emit_open(node_id, at)
        for child_id in nodes[node_id]["children"]:
            if nodes[child_id]["start"] == at and nodes[child_id]["end"] == at:
                emit_zero_chain(child_id, at)
        emit_close(node_id, at)

    zero_roots: Dict[Optional[str], List[str]] = {}
    for node in nodes.values():
        if node["start"] != node["end"]:
            continue
        parent_id = node["parent"]
        parent_is_zero = (
            parent_id in nodes
            and nodes[parent_id]["start"] == nodes[parent_id]["end"]
        )
        if parent_is_zero:
            continue  # only chain roots are emitted; emit_zero_chain recurses
        # Find the nearest ancestor that is not part of a zero-duration chain.
        anchor: Optional[str] = None
        cursor = parent_id
        while cursor is not None and cursor in nodes:
            if nodes[cursor]["start"] != nodes[cursor]["end"]:
                anchor = cursor
                break
            cursor = nodes[cursor]["parent"]
        zero_roots.setdefault(anchor, []).append(node["id"])
    for chain in zero_roots.values():
        chain.sort(
            key=lambda cid: (nodes[cid]["start"], nodes[cid]["end"], nodes[cid]["name"])
        )

    time_points = sorted(
        {node["start"] for node in nodes.values()} | {node["end"] for node in nodes.values()}
    )

    for t in time_points:
        opening = sorted(
            (
                node["id"]
                for node in nodes.values()
                if node["start"] == t and node["end"] > t
            ),
            key=lambda nid: (nodes[nid]["depth"], nodes[nid]["start"], nodes[nid]["name"]),
        )
        closing = [node_id for node_id in stack if nodes[node_id]["end"] == t]
        if any(nodes[node_id]["end"] < t for node_id in stack):
            raise ValueError("Invalid span nesting: a span ended before its timestamp sweep")

        # 1. Close frames that end at this timestamp, deepest first. Any
        #    zero-duration chains inside a closing frame are emitted before
        #    the frame itself is popped.
        for node_id in reversed(closing):
            for chain_id in zero_roots.get(node_id, ()):
                emit_zero_chain(chain_id, t)
            emit_close(node_id, t)

        # 2. Zero-duration chains anchored on frames that stay open (and
        #    root-level chains) are emitted once all ending frames are popped.
        for anchor, chain in zero_roots.items():
            if anchor is None:
                for node_id in chain:
                    emit_zero_chain(node_id, t)
                continue
            anchor_node = nodes[anchor]
            if anchor_node["end"] == t or anchor_node["start"] == t:
                continue  # handled by the closing/opening groups
            for node_id in chain:
                emit_zero_chain(node_id, t)

        # 3. Open frames that start at this timestamp, parents before
        #    children, with their zero-duration chains emitted right after.
        for node_id in opening:
            emit_open(node_id, t)
            for chain_id in zero_roots.get(node_id, ()):
                emit_zero_chain(chain_id, t)

    if stack:
        raise ValueError(
            f"Invalid span nesting: {len(stack)} span(s) never closed "
            f"(first: {nodes[stack[-1]]['name']!r})"
        )
    return events


def to_speedscope(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Convert unified trace records to a Speedscope evented profile."""
    frames, frames_list = _frame_registry()
    profiles: List[Dict[str, Any]] = []

    def frame_index(name: str) -> int:
        if name not in frames:
            frames[name] = len(frames_list)
            frames_list.append({"name": name})
        return frames[name]

    for (cluster, replica_id), spans in sorted(_collect_spans(records).items()):
        events = _build_evented_events(spans, frame_index)
        if not events:
            continue
        end_value = max(ev["at"] for ev in events)
        profiles.append(
            {
                "type": "evented",
                "name": f"{cluster}:replica{replica_id}",
                "unit": "milliseconds",
                "startValue": 0.0,
                "endValue": end_value,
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
