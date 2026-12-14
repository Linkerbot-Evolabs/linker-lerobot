"""Explicit RL transitions and VLA sequences over the versioned Linker dataset."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from linker_lerobot.data.capture import apply_annotations, load_manifest
from linker_lerobot.data.eligibility import demonstration, rl_exclusion, vla_exclusion
from linker_lerobot.data.protocol import SUPPORTED_PROTOCOL_VERSIONS, validate_transition
from linker_lerobot.data.store import atomic_write_json


class _TrainingDataset(Dataset):
    def __init__(self, root: str | Path, *, require_review: bool = True):
        from linker_lerobot.data.readiness import ready_dataset

        with ready_dataset(root):
            self._initialize(root, require_review=require_review)
            self._manifest_signature = self._signature()

    def _signature(self):
        from linker_lerobot.data.capture import MANIFEST

        stat = (self.root / MANIFEST).stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns

    def _check_current(self):
        if self._signature() != self._manifest_signature:
            raise ValueError("Dataset or annotations changed after opening; reload the training reader")

    def _initialize(self, root, *, require_review):
        from linker_lerobot.data.dataset_reader import DatasetReader

        self.root = Path(root)
        from linker_lerobot.data.readiness import require_ready

        self.manifest = require_ready(self.root, require_protocol=True)
        if not self.manifest or self.manifest.get("protocol_version") not in SUPPORTED_PROTOCOL_VERSIONS:
            raise ValueError(
                "Training requires a versioned Linker capture; legacy semantics cannot be inferred"
            )
        if not self.manifest.get("finalized", False):
            raise ValueError("Dataset is still open or finalization failed")
        if any(ep.get("derived_stale") for ep in self.manifest["episodes"].values()):
            raise ValueError("Annotations changed; regenerate the training dataset")
        from linker_lerobot.hardware_contract import shared_hardware

        shared_hardware([ep.get("robot_descriptor", {}) for ep in self.manifest["episodes"].values()])
        self.dataset = DatasetReader(repo_id=self.root.name, root=self.root)
        self.require_review = require_review
        self.episodes = {}
        self.offsets = {}
        for key, ep in self.manifest["episodes"].items():
            index = int(key)
            self.episodes[index] = {**ep, "records": apply_annotations(ep["records"], ep)}
            self.offsets[index] = int(self.dataset.meta.episodes[index]["dataset_from_index"])

    def _observation(self, ep, local):
        item = self.dataset[self.offsets[ep] + local]
        return {
            k: v
            for k, v in item.items()
            if k == "observation.state"
            or k in self.dataset.meta.camera_keys
            or k.startswith(("observation.depth.", "linker.depth_"))
        }

    def _eligible(self, ep):
        return ep.get("valid") is True if self.require_review else ep.get("valid") is not False


class RLTransitionDataset(_TrainingDataset):
    """One item is one executed action and its actual successor within the same episode."""

    def __init__(
        self, root, *, require_review=True, action_history=0, latency_profile=None, require_latency=False
    ):
        super().__init__(root, require_review=require_review)
        if not self.manifest.get("rl_compatible", True):
            raise ValueError("Temporal resampling is a VLA view, not original RL transitions")
        if action_history < 0:
            raise ValueError("action_history must be nonnegative")
        self.history = action_history
        from linker_lerobot.data.latency import episode_latency_profiles

        self.latency = {index: episode_latency_profiles(self.root, ep) for index, ep in self.episodes.items()}
        if latency_profile is not None:
            from linker_lerobot.data.latency import load_latency_profile

            profile = load_latency_profile(latency_profile)
            hashes = {ep.get("calibration_snapshot", {}).get("sha256") for ep in self.episodes.values()}
            if hashes != {profile["configuration_hash"]}:
                raise ValueError("latency calibration configuration does not match the dataset")
            for profiles in self.latency.values():
                profiles[profile["group"]] = profile
        from linker_lerobot.recording.arbitration import execution_group

        required_groups = {execution_group(name) for name in self.dataset.features["action"]["names"]}
        self.latency_groups = sorted(required_groups)
        self._latency_successors: dict[int, dict[int, int]] = {}
        for index, ep in self.episodes.items():
            if require_latency and not required_groups <= self.latency[index].keys():
                raise ValueError("Missing latency calibration for one or more execution groups")
            latency_ready = required_groups <= self.latency[index].keys()
            if not latency_ready:
                continue
            delay = max(p["p95_s"] for p in self.latency[index].values())
            rows = ep["records"]
            successors = {}
            for i, row in enumerate(rows):
                if not row.get("action_valid"):
                    continue
                command_time = int(row.get("command_time_ns", -1))
                if command_time <= 0:
                    continue
                effective_time = command_time + int(round(delay * 1e9))
                successor = next(
                    (
                        j
                        for j in range(i + 1, len(rows))
                        if int(rows[j].get("receive_time_ns", -1)) >= effective_time
                        and rows[j].get("observation_valid", True)
                        and all(r.get("transition_valid", False) for r in rows[i:j])
                    ),
                    None,
                )
                if successor is not None:
                    successors[i] = successor
            for i, row in enumerate(rows):
                if (
                    self._eligible(ep)
                    and (row.get("terminated") or row.get("truncated"))
                    and rl_exclusion(row, i, len(rows)) is None
                    and i not in successors
                ):
                    raise ValueError(
                        f"Episode {index}, terminal action {i}: latency alignment has no valid successor "
                        f"for delay {delay:g} s. Record a valid command timestamp and sufficient final feedback; "
                        "the terminal reward cannot be silently dropped."
                    )
            self._latency_successors[index] = successors
            start = 0
            for i, row in enumerate(rows):
                if i and not rows[i - 1].get("transition_valid"):
                    start = i
                while start < i - 1 and row["monotonic_ns"] - rows[start + 1]["monotonic_ns"] >= delay * 1e9:
                    start += 1
                self.history = max(self.history, i - start)
        self.index = []
        for ep_index, ep in self.episodes.items():
            if not self._eligible(ep):
                continue
            rows = ep["records"]
            for i, row in enumerate(rows):
                next_id = row.get("next_step_id", -1)
                if ep_index in self._latency_successors:
                    next_id = self._latency_successors[ep_index].get(i, -1)
                if rl_exclusion(row, i, len(rows), successor=next_id) is None:
                    if next_id < 0:
                        continue
                    self.index.append((ep_index, i))
                    validate_transition(
                        terminated=row["terminated"], truncated=row["truncated"], next_step_id=next_id
                    )

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        self._check_current()
        ep, local = self.index[index]
        rows = self.episodes[ep]["records"]
        row = rows[local]
        next_id = self._latency_successors.get(ep, {}).get(local, row["next_step_id"])
        item = self.dataset[self.offsets[ep] + local]
        result = {
            "observation": self._observation(ep, local),
            "action": item["action"],
            "reward": torch.tensor(row["reward"], dtype=torch.float32),
            "next_observation": self._observation(ep, next_id),
            "terminated": torch.tensor(row["terminated"]),
            "truncated": torch.tensor(row["truncated"]),
            "dt_s": torch.tensor(
                (rows[next_id]["receive_time_ns"] - row["receive_time_ns"]) / 1e9
                if next_id != row.get("next_step_id", -1)
                else row["dt_s"],
                dtype=torch.float32,
            ),
            "state_valid": item["linker.state_valid"].bool(),
            "next_state_valid": self.dataset[self.offsets[ep] + next_id]["linker.state_valid"].bool(),
            "action_source": row["action_source"],
            "engaged": row["engaged"],
            "is_intervention": row["is_intervention"],
            "episode_index": ep,
            "step_id": local,
            "latency_available": required_latency_available(
                self.latency[ep], self.dataset.features["action"]["names"]
            ),
            "latency_p95_s": torch.tensor(
                [self.latency[ep].get(g, {}).get("p95_s", 0) for g in self.latency_groups],
                dtype=torch.float32,
            ),
            "latency_valid": torch.tensor([g in self.latency[ep] for g in self.latency_groups]),
            "latency_shift_s": torch.tensor(
                max(
                    (float(profile["p95_s"]) for profile in self.latency[ep].values()),
                    default=0.0,
                ),
                dtype=torch.float32,
            ),
        }
        if self.history:
            history = torch.zeros((self.history, *item["action"].shape), dtype=item["action"].dtype)
            valid = torch.zeros(self.history, dtype=torch.bool)
            times = torch.full((self.history,), -1, dtype=torch.int64)
            for j in range(self.history):
                previous = local - self.history + j
                if (
                    previous >= 0
                    and rows[previous]["action_valid"]
                    and all(r.get("transition_valid") for r in rows[previous:local])
                ):
                    history[j] = self.dataset[self.offsets[ep] + previous]["action"]
                    valid[j] = True
                    times[j] = rows[previous].get("command_time_ns", -1)
            result.update(action_history=history, action_history_valid=valid, action_history_time_ns=times)
        return result


def required_latency_available(profiles, names):
    from linker_lerobot.recording.arbitration import execution_group

    return all(execution_group(name) in profiles for name in names)


class VLASequenceDataset(_TrainingDataset):
    """Demonstration action chunks; the endpoint observation is never a training action."""

    def __init__(self, root, *, horizon=16, require_review=True, success_only=True, allow_mixed=False):
        if horizon < 1:
            raise ValueError("horizon must be positive")
        super().__init__(root, require_review=require_review)
        self.horizon = horizon
        self.allow_mixed = allow_mixed
        self.action_names = self.dataset.features["action"]["names"]
        self.index, self.allowed = [], set()
        for ep_index, ep in self.episodes.items():
            if not self._eligible(ep) or (success_only and ep.get("outcome") != "success"):
                continue
            success = ep.get("outcome_frame")
            for i, row in enumerate(ep["records"]):
                if vla_exclusion(row, i, success, self.allow_mixed) is None:
                    self.index.append((ep_index, i))
                    self.allowed.add((ep_index, i))

    def _demonstration(self, row):
        return demonstration(row, self.allow_mixed)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        self._check_current()
        ep, local = self.index[index]
        episode = self.episodes[ep]
        row = episode["records"][local]
        current = self.dataset[self.offsets[ep] + local]
        actions = torch.zeros((self.horizon, *current["action"].shape), dtype=current["action"].dtype)
        mask = torch.zeros(self.horizon, dtype=torch.bool)
        dt = torch.zeros(self.horizon, dtype=torch.float32)
        supervision = torch.zeros_like(actions, dtype=torch.bool)
        for i in range(self.horizon):
            if (ep, local + i) not in self.allowed:
                break
            if i:
                previous = episode["records"][local + i - 1]
                if not previous.get("vla_contiguous", previous.get("transition_valid")):
                    break
            actions[i] = self.dataset[self.offsets[ep] + local + i]["action"]
            mask[i] = True
            from linker_lerobot.recording.arbitration import execution_group

            groups = episode["records"][local + i].get("groups")
            if groups:
                supervision[i] = torch.tensor(
                    [
                        groups.get(execution_group(name), {}).get("action_source")
                        in {"demo", "human", "hold"}
                        for name in self.action_names
                    ]
                )
            else:
                supervision[i] = True
            dt[i] = episode["records"][local + i]["dt_s"]
        task = episode.get("task_snapshot") or {}
        texts = {s["index"]: s.get("prompt") or s["name"] for s in task.get("subtasks", [])}
        return {
            **self._observation(ep, local),
            "action": actions,
            "action_valid": mask,
            "action_supervision_mask": supervision,
            "state_valid": current["linker.state_valid"].bool(),
            "dt_s": dt,
            "sample_time_ns": torch.tensor(row["receive_time_ns"], dtype=torch.int64),
            "task": task.get("description") or task.get("name") or "teleop",
            "subtask": texts.get(row["subtask_index"], ""),
            "sub_task_index": row["subtask_index"],
        }


def recompute_masked_stats(root: Path):
    """Recompute scalar state/action statistics without missing values or endpoint actions."""
    import pyarrow as pa
    import pyarrow.dataset as pds
    import pyarrow.parquet as pq

    root = Path(root)
    manifest = load_manifest(root)
    if manifest is None:
        return
    from linker_lerobot.hardware_contract import (
        DATASET_FILE,
        assert_matching,
        build_contract,
        read_json,
        shared_execution,
        shared_hardware,
        validate_contract,
        write_dataset_contract,
    )

    descriptors = [ep.get("robot_descriptor", {}) for ep in manifest["episodes"].values()]
    hardware = shared_hardware(descriptors)
    execution = shared_execution(descriptors)
    path = root / DATASET_FILE
    previous = validate_contract(read_json(path)) if path.exists() else None
    preprocessing = previous["semantics"]["preprocessing"] if previous else None
    if previous is not None:
        if hardware is None:
            raise ValueError("Cannot discard an existing hardware identity during statistics recomputation")
        assert_matching(
            previous,
            build_contract(
                read_json(root / "meta/info.json"),
                hardware,
                preprocessing=preprocessing,
                execution=execution,
            ),
        )
    table = pds.dataset(str(root / "data"), format="parquet").to_table(
        columns=["episode_index", "observation.state", "linker.state_valid", "action", "linker.action_valid"]
    )
    stats_path = root / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    counts = {}
    episode_stats = {}
    episode_indices = np.asarray(table["episode_index"].to_pylist()).reshape(-1)
    for key, mask_key in (("observation.state", "linker.state_valid"), ("action", "linker.action_valid")):
        values = np.stack(table[key].to_numpy()).astype(float)
        mask = np.stack(table[mask_key].to_numpy()).astype(bool)
        if mask.ndim == 1:
            mask = mask[:, None]
        mask = np.broadcast_to(mask, values.shape) & np.isfinite(values)
        valid_counts = mask.sum(axis=0)
        means, stds, mins, maxs = [], [], [], []
        for column in range(values.shape[1]):
            valid = values[mask[:, column], column]
            means.append(float(valid.mean()) if len(valid) else 0.0)
            stds.append(float(valid.std()) if len(valid) else 1.0)
            mins.append(float(valid.min()) if len(valid) else 0.0)
            maxs.append(float(valid.max()) if len(valid) else 0.0)
        stats[key] = {
            "mean": means,
            "std": stds,
            "min": mins,
            "max": maxs,
            "count": [int(mask.any(axis=1).sum())],
        }
        counts[key] = valid_counts.tolist()
        for ep in np.unique(episode_indices):
            ep_values, ep_mask = values[episode_indices == ep], mask[episode_indices == ep]
            entry = {"min": [], "max": [], "mean": [], "std": [], "count": [int(ep_mask.any(axis=1).sum())]}
            for column in range(values.shape[1]):
                valid = ep_values[ep_mask[:, column], column]
                for metric, function in (
                    ("min", np.min),
                    ("max", np.max),
                    ("mean", np.mean),
                    ("std", np.std),
                ):
                    entry[metric].append(float(function(valid)) if len(valid) else float(metric == "std"))
            episode_stats.setdefault(int(ep), {})[key] = entry
    atomic_write_json(stats_path, stats)
    atomic_write_json(root / "meta/linker/masked_stats.json", {key: stats[key] for key in counts})
    atomic_write_json(root / "meta/linker/valid_counts.json", counts)
    for path in (root / "meta/episodes").glob("chunk-*/*.parquet"):
        original = pq.read_table(path)
        rows = original.to_pylist()
        for row in rows:
            ep = int(np.asarray(row["episode_index"]).reshape(-1)[0])
            for key, entry in episode_stats.get(ep, {}).items():
                for metric, value in entry.items():
                    field = f"stats/{key}/{metric}"
                    if field in row:
                        row[field] = np.asarray(value).reshape(np.asarray(row[field]).shape).tolist()
        temporary = path.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), temporary)
        temporary.replace(path)

    # Only an explicitly validated statistics operation refreshes file bindings.
    if hardware is not None:
        write_dataset_contract(
            root, {"hardware": hardware, "execution": execution}, preprocessing=preprocessing
        )
