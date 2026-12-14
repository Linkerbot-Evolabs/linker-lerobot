"""Offline QC for a converted / recorded LeRobot episode (beyond the structural verifier).

Checks: frame-timing gaps, frozen (stale) actions, joint-limit violations, camera blackout.
Results feed ``Episode.qc`` and the UI badges.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def check_dataset_episode(
    root: Path,
    episode_index: int = 0,
    *,
    joint_limits: dict[str, tuple[float, float]] | None = None,
    stale_action_ticks: int = 60,
    blackout_threshold: float = 8.0,
    sample_frames: int = 8,
) -> dict[str, Any]:
    import pyarrow.dataset as pds

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    root = Path(root)
    meta = LeRobotDatasetMetadata(repo_id=root.name, root=root)
    ep = meta.episodes[episode_index]
    a, b = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
    table = pds.dataset(str(root / "data"), format="parquet").to_table(
        filter=(pds.field("index") >= a) & (pds.field("index") < b)
    )
    checks: dict[str, Any] = {}
    warnings: list[str] = []
    errors: list[str] = []

    ts = table.column("timestamp").to_numpy().astype(float)
    if len(ts) > 1:
        gaps = np.diff(ts)
        expected = 1.0 / meta.fps
        bad = int(np.sum(gaps > 1.5 * expected))
        checks["frame_gaps"] = {"count": bad, "max_gap_s": float(gaps.max())}
        if bad:
            errors.append(f"{bad} frame gaps > 1.5/fps (max {gaps.max():.3f}s)")
    if "linker.monotonic_ns" in table.column_names:
        actual = np.asarray(table["linker.monotonic_ns"].to_pylist(), dtype=np.int64).reshape(-1)
        intervals = np.diff(actual) / 1e9
        if len(intervals):
            checks["acquisition_timing"] = {
                "actual_hz": float(1 / intervals.mean()) if intervals.mean() > 0 else None,
                "interval_p95_ms": float(np.percentile(intervals, 95) * 1000),
                "nonmonotonic": int((intervals <= 0).sum()),
                "gaps": int((intervals > max(3 / meta.fps, 0.1)).sum()),
            }
            if (intervals <= 0).any():
                errors.append("nonmonotonic acquisition timestamps")
        if "linker.state_valid" in table.column_names:
            masks = np.stack(table["linker.state_valid"].to_numpy()).astype(bool)
            checks["missing_state_samples"] = dict(
                zip(meta.features["observation.state"]["names"], (~masks).sum(axis=0).tolist(), strict=True)
            )
        from linker_lerobot.data.capture import load_manifest

        manifest = load_manifest(root)
        if manifest:
            records = manifest["episodes"][str(episode_index)]["records"]
            invalid = sum(
                r.get("action_valid", False) and not r.get("transition_valid", False) for r in records
            )
            checks["invalid_transitions"] = invalid
            if invalid:
                warnings.append(
                    f"{invalid} actions lack a valid next observation or cross an acquisition gap"
                )
    checks["length"] = int(len(ts))
    if len(ts) < meta.fps:
        warnings.append(f"very short episode ({len(ts)} frames)")

    if "action" in table.column_names:
        act = np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(float)
        same = np.all(np.abs(np.diff(act, axis=0)) < 1e-9, axis=1)
        run, longest = 0, 0
        for s in same:
            run = run + 1 if s else 0
            longest = max(longest, run)
        checks["stale_action_longest_run"] = int(longest)
        if longest >= stale_action_ticks:
            warnings.append(f"action frozen for {longest} consecutive frames")
        names = meta.features["action"].get("names") or []
        if joint_limits and names:
            viol = []
            for i, n in enumerate(names):
                lim = joint_limits.get(n) or joint_limits.get(n.removesuffix(".pos"))
                if lim and (act[:, i].min() < lim[0] - 1e-6 or act[:, i].max() > lim[1] + 1e-6):
                    viol.append(n)
            checks["joint_limit_violations"] = viol
            if viol:
                errors.append(f"joint limits exceeded: {viol}")

    if meta.camera_keys:
        from linker_lerobot.data.dataset_reader import DatasetReader

        ds = DatasetReader(repo_id=meta.repo_id, root=root)
        idx = np.linspace(a, b - 1, num=min(sample_frames, b - a)).astype(int)
        dark: dict[str, int] = {}
        for i in idx:
            item = ds[int(i)]
            for cam in meta.camera_keys:
                mean = float(item[cam].float().mean() * 255.0)
                if mean < blackout_threshold:
                    dark[cam] = dark.get(cam, 0) + 1
        checks["camera_blackout_samples"] = dark
        for cam, n in dark.items():
            (errors if n == len(idx) else warnings).append(f"{cam}: {n}/{len(idx)} sampled frames are black")

    return {"ok": not errors, "checks": checks, "warnings": warnings, "errors": errors}
