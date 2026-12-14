"""Control-step serialization, annotations and portable dataset provenance."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
from filelock import FileLock

from linker_lerobot.data.protocol import (
    ACTION_SOURCES,
    FRAME_FEATURES,
    PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    sparse_reward,
)
from linker_lerobot.data.store import atomic_write_json

MANIFEST = "meta/linker/manifest.json"


def capture_features(state_names: list[str]) -> dict:
    return {
        **FRAME_FEATURES,
        "linker.state_valid": {"dtype": "float32", "shape": (len(state_names),), "names": state_names},
        "linker.action_source": {"dtype": "int64", "shape": (1,), "names": None},
        "linker.command_time_ns": {"dtype": "int64", "shape": (1,), "names": None},
        "linker.monotonic_ns": {"dtype": "int64", "shape": (1,), "names": None},
        "linker.transition_valid": {"dtype": "float32", "shape": (1,), "names": None},
    }


def frame_extras(record: dict, state_names: list[str]) -> dict:
    values = {
        "step_id": record["step_id"],
        "next_step_id": record.get("next_step_id", -1),
        "source_stamp_ns": -1,  # per-source stamps are in record['samples']; no composite sensor timestamp
        "receive_time_ns": record["receive_time_ns"],
        "monotonic_ns": record["monotonic_ns"],
        "command_time_ns": record.get("command_time_ns", -1),
        "dt_s": record.get("dt_s", 0),
        "observation_valid": record.get("observation_valid", True),
        "action_valid": record["action_valid"],
        "transition_valid": record.get("transition_valid", False),
        "engaged": record.get("engaged", False),
        "is_intervention": record.get("is_intervention", False),
        "action_source": ACTION_SOURCES.index(record.get("action_source", "unknown")),
        "reward": record.get("reward", 0),
        "reward_valid": record.get("reward_valid", False),
        "terminated": record.get("terminated", False),
        "truncated": record.get("truncated", False),
        "state_valid": [record.get("validity", {}).get(n, False) for n in state_names],
    }
    return {
        key: np.asarray(values[key.removeprefix("linker.")], dtype=spec["dtype"]).reshape(spec["shape"])
        for key, spec in capture_features(state_names).items()
    }


def apply_annotations(records: list[dict], episode: dict) -> list[dict]:
    """Annotate outgoing transitions; the final observation never has a valid action."""
    rows = copy.deepcopy(records)
    outcome = episode.get("outcome", "unknown")
    actions = [i for i, r in enumerate(rows) if r.get("action_valid")]
    terminal = episode.get("outcome_frame")
    if outcome == "success" and terminal is None and actions:
        terminal = actions[-1]
    if terminal is not None and (outcome not in {"success", "failure"} or terminal not in actions):
        raise ValueError("outcome_frame must reference a valid action of a success or failure episode")
    for i, row in enumerate(rows):
        row.setdefault("base_subtask_index", row.get("subtask_index", -1))
        row["subtask_index"] = row["base_subtask_index"]
        valid = (row.get("transition_valid", False) or row.get("vla_contiguous", False)) and episode.get(
            "valid"
        ) is not False
        after_terminal = outcome in {"success", "failure"} and terminal is not None and i > terminal
        reward, reward_valid = sparse_reward(
            outcome,
            step_is_success=outcome == "success" and i == terminal,
            valid=valid and not after_terminal,
        )
        failure_terminal = terminal if terminal is not None else (actions[-1] if actions else -1)
        row.update(
            reward=reward,
            reward_valid=reward_valid,
            terminated=bool(
                row.get("action_valid")
                and (
                    (outcome == "success" and i == terminal)
                    or (outcome == "failure" and i == failure_terminal)
                )
            ),
            truncated=bool(
                row.get("action_valid")
                and outcome in {"aborted", "unknown"}
                and i == (actions[-1] if actions else -1)
            ),
        )
        for interval in episode.get("subtask_ranges") or []:
            origin = row.get("origin_step_id", i)
            if interval["start"] <= origin < interval["end"]:
                row["subtask_index"] = interval["index"]
    return rows


def load_manifest(root: Path) -> dict | None:
    path = Path(root) / MANIFEST
    return json.loads(path.read_text()) if path.exists() else None


def write_episode_manifest(
    root: Path, episode: dict, records: list[dict], *, source_dir: Path | None = None
) -> None:
    root = Path(root)
    path = root / MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        manifest = load_manifest(root) or {
            "protocol_version": PROTOCOL_VERSION,
            "episodes": {},
            "lineage": [],
            "rl_compatible": True,
        }
        manifest["finalized"] = False
        if manifest["protocol_version"] not in SUPPORTED_PROTOCOL_VERSIONS:
            raise ValueError("capture protocol mismatch")
        index = str(episode["lerobot_episode_index"])
        payload = copy.deepcopy(episode)
        payload["records"] = records
        payload["reward_rule"] = "manual_sparse_v1"
        payload["applied_annotation_revision"] = episode.get("annotation_revision", 0)
        payload.setdefault("view_id", uuid.uuid4().hex)
        if source_dir and (source_dir / "episode.json").exists():
            payload["source_episode_path"] = str((source_dir / "episode.json").resolve())
        manifest["episodes"][index] = payload
        atomic_write_json(path, manifest)
        if source_dir and (source_dir / "artifacts").exists():
            shutil.copytree(source_dir / "artifacts", path.parent / "artifacts", dirs_exist_ok=True)


def write_episode_success(root: Path, outcomes: dict[int, str | None]) -> list[int]:
    """Persist RECAP ``episode_success`` labels into LeRobot episode metadata.

    ``outcomes`` maps LeRobot episode index to ``success``/``failure`` (``None``
    or ``aborted``/``unknown`` stays unlabelled).  Both the v3.0 parquet layout
    (``meta/episodes/chunk-*/*.parquet``) and the v2.1 JSONL layout are patched;
    an existing ``episode_success`` column is replaced rather than duplicated.
    Returns the episode indices that remain unlabelled.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    labels = {}
    for index, outcome in outcomes.items():
        labels[int(index)] = outcome if outcome in {"success", "failure"} else None
    missing = sorted(index for index, label in labels.items() if label is None)

    shards = sorted(root.glob("meta/episodes/chunk-*/*.parquet"))
    if shards:
        for path in shards:
            table = pq.read_table(path)
            if "episode_index" not in table.column_names:
                raise ValueError(f"Episode metadata shard lacks episode_index: {path}")
            indices = [int(value) for value in table.column("episode_index").to_pylist()]
            existing = (
                table.column("episode_success").to_pylist()
                if "episode_success" in table.column_names
                else [None] * len(indices)
            )
            # Episodes recorded in an earlier session keep their stored label.
            column = pa.array(
                [labels.get(index, existing[row]) for row, index in enumerate(indices)], type=pa.string()
            )
            table = (
                table.set_column(table.column_names.index("episode_success"), "episode_success", column)
                if "episode_success" in table.column_names
                else table.append_column("episode_success", column)
            )
            pq.write_table(table, path)
        return missing

    legacy = root / "meta/episodes.jsonl"
    if legacy.exists():
        rows = [json.loads(line) for line in legacy.read_text().splitlines() if line.strip()]
        for row in rows:
            index = int(row["episode_index"])
            if index in labels:
                row["episode_success"] = labels[index]
        legacy.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        return missing
    raise ValueError(f"No LeRobot episode metadata found under {root}")


def _configuration_digest(snapshot: dict) -> str:
    """Hash configured identity while ignoring encoding-only camera defaults.

    ``jpeg_quality`` affects how resized frames are written, not the physical
    calibration/configuration identity.  Keep it in the stored snapshot for
    provenance, but normalizing it here prevents a new default from changing
    the calibration hash of otherwise unchanged stations.
    """
    normalized = copy.deepcopy(snapshot)
    cameras = (normalized.get("config") or {}).get("cameras")
    if isinstance(cameras, dict):
        for camera in cameras.values():
            if isinstance(camera, dict):
                camera.pop("jpeg_quality", None)
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()


def configuration_identity(snapshot: dict) -> str:
    """Compare capture identity while ignoring camera output geometry.

    Native-resolution and downscaled recordings of the same station differ only
    in camera ``width``/``height``/``jpeg_quality``; both are letterboxed to the
    same training view. Strip those fields for batch compatibility, but keep
    every other configuration, artifact and descriptor field strict.
    """
    if not isinstance(snapshot, dict):
        raise ValueError("Calibration snapshot must be a mapping")
    normalized = copy.deepcopy(snapshot)
    normalized.pop("sha256", None)

    def strip_cameras(value):
        if not isinstance(value, dict):
            return
        cameras = value.get("cameras")
        if not isinstance(cameras, dict):
            return
        for camera in cameras.values():
            if isinstance(camera, dict):
                for key in ("width", "height", "jpeg_quality"):
                    camera.pop(key, None)

    strip_cameras(normalized.get("config"))
    descriptor = normalized.get("descriptor")
    if isinstance(descriptor, dict):
        strip_cameras(descriptor.get("calibration"))
    if not normalized.get("config") and not normalized.get("descriptor"):
        # Legacy/partial snapshots carry only the stored digest; keep it strict.
        return f"sha256:{snapshot.get('sha256', '')}"
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()


def archive_configuration(robot, episode_dir: Path) -> dict:
    """Snapshot configured calibration artifacts by hash, never by an external absolute path."""
    from dataclasses import asdict

    config = json.loads(json.dumps(asdict(robot.config), default=str))
    for key in ("arm", "left_arm", "right_arm"):
        arm = config.get(key)
        if isinstance(arm, dict) and arm.get("control_mode", "position") == "position":
            arm.pop("control_mode", None)
            arm.pop("impedance_profile", None)
        elif isinstance(arm, dict) and isinstance(arm.get("impedance_profile"), dict):
            profile = arm["impedance_profile"]
            if profile.get("external_wrench_stop_enabled") is True:
                profile.pop("external_wrench_stop_enabled")
    artifacts = {}
    candidates = dict(getattr(robot.config, "calibration_files", {}))
    for side in robot.sides:
        cfg = robot.config.arm_for(side)
        if cfg.urdf_path:
            candidates[f"{side}_urdf"] = cfg.urdf_path
        follower = getattr(robot.arms[side], "_follower", None)
        if follower is not None:
            config[f"{side}_motor_calibration"] = json.loads(
                json.dumps(getattr(follower, "calibration", {}), default=lambda v: vars(v))
            )
    for name, filename in candidates.items():
        path = Path(filename).expanduser()
        if not path.is_file():
            raise ValueError(f"configured calibration artifact is missing: {name}: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        target = episode_dir / "artifacts" / f"{digest}{path.suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        artifacts[name] = {"sha256": digest, "path": str(target.relative_to(episode_dir))}
    descriptor = robot.build_descriptor()
    from linker_lerobot.hardware_contract import execution_from_robot

    descriptor.update(execution_from_robot(robot, require_applied=True))
    snapshot = {
        "config": config,
        "artifacts": artifacts,
        "descriptor": descriptor,
        "missing_calibration": [
            s
            for s in ("camera_intrinsics", "camera_extrinsics", "joint_offsets", "tcp")
            if s not in artifacts
        ],
    }
    snapshot["sha256"] = _configuration_digest(snapshot)
    return snapshot
