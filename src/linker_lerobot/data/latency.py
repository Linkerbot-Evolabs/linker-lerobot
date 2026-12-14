"""Offline command-to-observed-response latency estimates with explicit provenance."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def estimate_step_latency(
    command_times,
    commands,
    observation_times,
    positions,
    *,
    configuration_hash: str,
    group: str,
    min_step=0.02,
    response_fraction=0.05,
    max_delay_s=0.5,
    min_samples=3,
):
    """Estimate isolated step onsets; reject weak excitation, clock reversals and unfinished steps.

    All times must share a verified host clock. This is observed response latency, which includes
    sensing and transport, not a claim about the controller's receipt or physical actuation time.
    """
    ct, ot = np.asarray(command_times, float), np.asarray(observation_times, float)
    cmd, pos = np.asarray(commands, float), np.asarray(positions, float)
    if ct.ndim != 1 or ot.ndim != 1 or cmd.shape != ct.shape or pos.shape != ot.shape:
        raise ValueError("times and values must be matching one-dimensional arrays")
    if min(len(ct), len(ot)) < 2 or not all(np.isfinite(a).all() for a in (ct, ot, cmd, pos)):
        raise ValueError("latency input requires finite timestamps and samples")
    if np.any(np.diff(ct) <= 0) or np.any(np.diff(ot) <= 0):
        raise ValueError("latency timestamps must be strictly increasing within the same clock domain")
    jumps = np.flatnonzero(np.abs(np.diff(cmd)) >= min_step) + 1
    delays = []
    for n, i in enumerate(jumps):
        before = np.flatnonzero(ot <= ct[i])
        if len(before) < 3:
            continue
        baseline_samples = pos[before[-5:]]
        threshold = max(abs(cmd[i] - cmd[i - 1]) * response_fraction, float(baseline_samples.std()) * 3, 1e-6)
        end = min(ct[i] + max_delay_s, ct[jumps[n + 1]] if n + 1 < len(jumps) else ot[-1])
        candidates = np.flatnonzero((ot > ct[i]) & (ot < end))
        signed = (pos[candidates] - baseline_samples[-1]) * np.sign(cmd[i] - cmd[i - 1])
        reached = candidates[signed >= threshold]
        if len(reached):
            delays.append(float(ot[reached[0]] - ct[i]))
    result = {
        "version": 1,
        "method": "host_step_response_v1",
        "group": group,
        "configuration_hash": configuration_hash,
        "valid": len(delays) >= min_samples,
        "sample_count": len(delays),
        "delays_s": delays,
        "parameters": {
            "min_step": min_step,
            "response_fraction": response_fraction,
            "max_delay_s": max_delay_s,
            "min_samples": min_samples,
        },
        "timing_kind": "command_send_to_host_observed_response",
        "source_data": {
            "sha256": hashlib.sha256(
                json.dumps(
                    {
                        "command_times": ct.tolist(),
                        "commands": cmd.tolist(),
                        "observation_times": ot.tolist(),
                        "positions": pos.tolist(),
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest(),
            "clock_requirement": "verified_common_host_clock",
        },
    }
    if result["valid"]:
        result.update(
            median_s=float(np.median(delays)),
            p95_s=float(np.percentile(delays, 95)),
            jitter_std_s=float(np.std(delays)),
        )
    else:
        result["reason"] = "insufficient isolated step responses"
    return result


def load_latency_profile(path):
    data = json.loads(Path(path).read_text())
    return _validate_latency_profile(data)


def _validate_latency_profile(data):
    if data.get("version") != 1 or not data.get("valid") or not data.get("configuration_hash"):
        raise ValueError("invalid or unverified latency calibration")
    if not np.isfinite(data.get("p95_s", float("nan"))) or data["p95_s"] < 0:
        raise ValueError("latency profile requires a nonnegative finite p95_s")
    if not data.get("group") or data.get("method") != "host_step_response_v1":
        raise ValueError("latency profile requires a supported method and execution group")
    return data


def archive_latency_profiles(paths, episode, directory):
    """Bind profiles without adding them to the hardware configuration fingerprint."""
    from linker_lerobot.recording.arbitration import execution_group

    directory = Path(directory)
    actions = (episode.robot_descriptor or {}).get("canonical_schema", {}).get("actions", [])
    groups = {execution_group(a["name"]) for a in actions}
    result = {"version": 1, "profiles": dict(episode.latency_calibration.get("profiles", {}))}
    contents = [(Path(path), Path(path).read_bytes()) for path in paths]
    profiles = [(path, content, _validate_latency_profile(json.loads(content))) for path, content in contents]
    for _path, _content, profile in profiles:
        if profile["configuration_hash"] != episode.calibration_snapshot.get("sha256"):
            raise ValueError("latency calibration configuration does not match the episode")
        if profile["group"] not in groups:
            raise ValueError("latency calibration group does not exist in this episode")
    for path, content, profile in profiles:
        digest = hashlib.sha256(content).hexdigest()
        target = directory / "artifacts" / f"{digest}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.resolve() != target.resolve():
            target.write_bytes(content)
        result["profiles"][profile["group"]] = {
            "path": str(target.relative_to(directory)),
            "sha256": digest,
            "version": profile["version"],
            "method": profile["method"],
            "configuration_hash": profile["configuration_hash"],
            "timing_kind": profile.get("timing_kind"),
            "source_data": profile.get("source_data", {}),
        }
    return result


def bind_episode_latency(data, episode_id, paths):
    from filelock import FileLock

    from linker_lerobot.data.capture import MANIFEST, load_manifest
    from linker_lerobot.data.store import atomic_write_json

    with data.episodes.edit(episode_id) as ep:
        if ep.save_status != "saved":
            raise ValueError("Latency can only be attached to saved episodes")
        source = data.episodes.dir_for(episode_id)
        association = archive_latency_profiles(paths, ep, source)
        roots = {v["root"] for v in ep.derived_views}
        if ep.lerobot_root:
            roots.add(ep.lerobot_root)
        for root in sorted(roots):
            root = Path(root)
            if not (root / MANIFEST).exists():
                continue
            with FileLock(str(root / MANIFEST) + ".lock"):
                manifest = load_manifest(root)
                if not manifest.get("finalized"):
                    raise ValueError("Cannot attach calibration to an open dataset")
                for entry in association["profiles"].values():
                    dest = root / "meta/linker" / entry["path"]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source / entry["path"], dest)
                for item in manifest["episodes"].values():
                    if item.get("id") == episode_id:
                        item["latency_calibration"] = association
                atomic_write_json(root / MANIFEST, manifest)
        ep.latency_calibration = association
    return association


def episode_latency_profiles(root, episode):
    profiles = {}
    base = (Path(root) / "meta/linker").resolve()
    for group, entry in episode.get("latency_calibration", {}).get("profiles", {}).items():
        path = (base / entry["path"]).resolve()
        if base not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Latency artifact path or checksum mismatch")
        profile = load_latency_profile(path)
        if profile["group"] != group or profile["configuration_hash"] != episode.get(
            "calibration_snapshot", {}
        ).get("sha256"):
            raise ValueError("Latency artifact configuration/group mismatch")
        profiles[group] = profile
    return profiles
