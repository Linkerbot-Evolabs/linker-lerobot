"""Small, image-free inspection payloads for review and annotation."""

from collections import Counter

import numpy as np

from linker_lerobot.data.capture import apply_annotations
from linker_lerobot.data.eligibility import rl_exclusion, vla_exclusion
from linker_lerobot.data.protocol import SUPPORTED_PROTOCOL_VERSIONS


def runs(values):
    result = []
    for frame, value in enumerate(values):
        if result and result[-1]["value"] == value:
            result[-1]["end"] = frame + 1
        else:
            result.append({"start": frame, "end": frame + 1, "value": value})
    return result


def inspect_episode(manifest, index):
    entry = manifest["episodes"][str(index)]
    if entry.get("derived_stale") and entry["records"]:
        from linker_lerobot.data.lineage import derive_episode

        entry = derive_episode(entry, list(range(len(entry["records"]))), index)
    rows = apply_annotations(entry["records"], entry)
    blocked = None
    if manifest.get("protocol_version") not in SUPPORTED_PROTOCOL_VERSIONS:
        blocked = "legacy_protocol"
    elif not manifest.get("finalized"):
        blocked = "not_finalized"
    elif any(e.get("derived_stale") for e in manifest["episodes"].values()):
        blocked = "annotations_stale"
    rl, vla = Counter(), Counter()
    for i, row in enumerate(rows):
        episode_reason = (
            "unreviewed" if entry.get("valid") is None else "discarded" if not entry.get("valid") else None
        )
        rl_reason = episode_reason or (None if manifest.get("rl_compatible", True) else "resampled_view")
        vla_reason = episode_reason or (None if entry.get("outcome") == "success" else "not_success")
        rl[rl_reason or rl_exclusion(row, i, len(rows)) or "eligible"] += 1
        vla[vla_reason or vla_exclusion(row, i, entry.get("outcome_frame")) or "eligible"] += 1
    times = np.array([r.get("monotonic_ns", 0) for r in rows], dtype=np.int64)
    intervals = np.diff(times) / 1e9
    origins = [r.get("origin_step_id", r["step_id"]) for r in rows]
    strides = np.diff(origins)
    resampled = not manifest.get("rl_compatible", True) or bool(np.any(strides != 1))
    events = []
    tests = {
        "invalid_observation": lambda r: not r.get("observation_valid", True),
        "invalid_transition": lambda r: r.get("action_valid", False) and not r.get("transition_valid", False),
        "invalid_state": lambda r: any(not v for v in r.get("validity", {}).values()),
    }
    for kind, test in tests.items():
        for span in runs([bool(test(r)) for r in rows]):
            if span["value"]:
                events.append({"kind": kind, "start": span["start"], "end": span["end"]})
    fps = entry.get("fps") or 30
    for i, delta in enumerate(intervals):
        # Account for intentionally omitted source frames, including a shorter final stride.
        expected_extra = max(0, int(strides[i]) - 1) / fps
        if delta <= 0 or delta > expected_extra + max(3 / fps, 0.1):
            events.append(
                {
                    "kind": "view_timing_gap" if resampled else "timing_gap",
                    "start": i,
                    "end": i + 1,
                    "dt_ms": float(delta * 1000),
                }
            )
    events.sort(key=lambda e: (e["start"], e["kind"]))
    tracks = {
        key: runs([r.get(key) for r in rows]) for key in ("action_source", "engaged", "is_intervention")
    }
    groups = sorted({g for r in rows for g in r.get("groups", {})})
    tracks.update(
        {
            g: runs([r.get("groups", {}).get(g, {}).get("action_source", "unknown") for r in rows])
            for g in groups
        }
    )
    return {
        "annotation_revision": entry.get("annotation_revision", 0),
        "origin_frames": origins,
        "action_valid": [bool(r.get("action_valid")) for r in rows],
        "subtasks": runs([r.get("subtask_index", -1) for r in rows]),
        "tracks": tracks,
        "events": events,
        "timing": {
            "scope": "view" if resampled else "capture",
            "source_nominal_fps": fps,
            "actual_hz": float(1 / intervals.mean()) if len(intervals) and intervals.mean() > 0 else None,
            "interval_p95_ms": float(np.percentile(intervals, 95) * 1000) if len(intervals) else None,
        },
        "missing_state": dict(Counter(k for r in rows for k, v in r.get("validity", {}).items() if not v)),
        "training": {
            "blocked": blocked,
            "rl_samples": None if blocked else rl["eligible"],
            "vla_samples": None if blocked else vla["eligible"],
            "rl_excluded": {k: v for k, v in rl.items() if k != "eligible"},
            "vla_excluded": {k: v for k, v in vla.items() if k != "eligible"},
            "rules": "require_review=True; VLA success_only=True, allow_mixed=False; RL require_latency=False",
        },
        "depth": entry.get("depth", {}),
        "preprocessing": entry.get("preprocessing", {}),
        "calibration": entry.get("calibration_snapshot", {}),
        "latency": entry.get("latency_calibration", {}),
        "outcome": entry.get("outcome"),
    }


def read_columns(root, index, columns):
    """Read one row and only requested fields, including native-resolution depth."""
    import pyarrow.dataset as pds

    ds = pds.dataset(str(root / "data"), format="parquet")
    names = [k for k in columns if k in ds.schema.names]
    rows = []
    for batch in ds.to_batches(
        columns=names,
        filter=pds.field("index") == index,
        batch_size=1,
        batch_readahead=1,
        fragment_readahead=1,
        use_threads=False,
    ):
        rows.extend(batch.to_pylist())
        if len(rows) > 1:
            break
    if len(rows) != 1:
        raise ValueError("frame index outside dataset or duplicated")
    return rows[0]
