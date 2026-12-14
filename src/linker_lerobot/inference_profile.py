"""Offline timing aggregation; no model, ROS, or device imports at module load."""

from collections import defaultdict


def summarize_spans(spans):
    """Subtract direct children once; CUDA durations are stream elapsed, not busy time."""
    by_id = {row["id"]: row for row in spans}
    if len(by_id) != len(spans):
        raise ValueError("Duplicate timing span identity")
    children = defaultdict(list)
    for row in spans:
        if row["parent"] is not None:
            if row["parent"] not in by_id:
                raise ValueError("Missing timing span parent")
            children[row["parent"]].append(row)
    result = {}
    for row in spans:
        entry = result.setdefault(
            row["name"],
            {"count": 0, "cpu_ms": 0.0, "stream_ms": 0.0, "self_cpu_ms": 0.0, "self_stream_ms": 0.0},
        )
        entry["count"] += 1
        for key in ("cpu_ms", "stream_ms"):
            value = row[key]
            own = value - sum(child[key] for child in children[row["id"]])
            if value < 0 or own < -0.05:
                raise ValueError("Timing children exceed parent; check nesting/stream selection")
            entry[key] += value
            entry["self_" + key] += max(0.0, own)
    return result


def interval_union_us(intervals):
    """Kernel durations can overlap; their sum is not device busy wall time."""
    end = None
    total = 0.0
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError("Negative trace interval")
        total += max(0.0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


def summarize_trace(events):
    """Describe recorded device activity without claiming GPU saturation/occupancy."""
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"]
    devices = {e.get("args", {}).get("device") for e in kernels}
    if len(devices) > 1:
        raise ValueError("Analyze one CUDA device per profile")
    activities = [
        e for e in events if e.get("ph") == "X" and e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}
    ]
    grouped = defaultdict(lambda: {"calls": 0, "duration_ms": 0.0})
    for event in kernels:
        row = grouped[event["name"]]
        row["calls"] += 1
        row["duration_ms"] += event["dur"] / 1000
    intervals = [(e["ts"], e["ts"] + e["dur"]) for e in activities]
    wall_us = max((b for _, b in intervals), default=0) - min((a for a, _ in intervals), default=0)
    busy_us = interval_union_us(intervals)
    return {
        "kernel_count": len(kernels),
        "activity_envelope_ms": wall_us / 1000,
        "activity_union_ms": busy_us / 1000,
        "envelope_without_recorded_activity_ms": (wall_us - busy_us) / 1000,
        "activity_fraction": busy_us / wall_us if wall_us else None,
        "top_kernels": sorted(
            [dict(name=name, **row) for name, row in grouped.items()],
            key=lambda row: row["duration_ms"],
            reverse=True,
        )[:40],
        "limitations": [
            "Only activity visible to CUPTI; absence is not proof of idle hardware.",
            "Profiler adds CPU overhead. This ratio is not SM occupancy or compute/bandwidth utilization.",
        ],
    }
