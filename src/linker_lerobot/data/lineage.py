"""Preserve labels and transition boundaries while creating derived datasets."""

from __future__ import annotations

import copy
import json
import shutil
import uuid
from pathlib import Path

from linker_lerobot.data.capture import MANIFEST, apply_annotations, load_manifest
from linker_lerobot.data.store import atomic_write_json


def derive_episode(episode, indices, new_index):
    from linker_lerobot.data.annotations import LABEL_FIELDS

    if not indices or indices != sorted(set(indices)):
        raise ValueError("A derived view requires nonempty, increasing frame indices")
    ep = copy.deepcopy(episode)
    original = ep["records"]
    missing_base = [row for row in original if "source_step_id" in row and "base_subtask_index" not in row]
    if missing_base and ep.get("source_episode_path"):
        from mcap.reader import make_reader

        from linker_lerobot.recording.control_stream import TOPIC

        source_path = Path(ep["source_episode_path"])
        control = source_path.parent / "control.mcap"
        if control.exists() and source_path.exists():
            raw_episode = json.loads(source_path.read_text())
            if raw_episode.get("id") != ep.get("id"):
                raise ValueError("Original episode identity mismatch")
            with control.open("rb") as stream:
                raw = [
                    json.loads(message.data)
                    for _, _, message in make_reader(stream).iter_messages(topics=[TOPIC])
                ]
            by_time = {(r["monotonic_ns"], r["receive_time_ns"]): r for r in raw}
            if len(by_time) != len(raw):
                raise ValueError("Original frame timestamps are ambiguous")
            for row in missing_base:
                original_row = by_time.get((row["monotonic_ns"], row["receive_time_ns"]))
                if original_row is not None:
                    row["base_subtask_index"] = original_row["subtask_index"]
                    row["origin_step_id"] = original_row["step_id"]
            if not ep.get("source_annotations"):
                ep["source_annotations"] = {
                    **{k: raw_episode.get(k) for k in LABEL_FIELDS},
                    "frames": len(raw),
                }
                ep["annotation_revision"] = raw_episode.get("annotation_revision", 0)
    rows = [copy.deepcopy(original[i]) for i in indices]
    source = copy.deepcopy(ep.get("source_annotations") or {k: ep.get(k) for k in LABEL_FIELDS})
    source.setdefault("frames", len(original))
    if source.get("outcome") == "success" and source.get("outcome_frame") is None:
        source["outcome_frame"] = next(
            (r.get("origin_step_id", i) for i, r in reversed(list(enumerate(original))) if r["action_valid"]),
            None,
        )
    ep.update({k: copy.deepcopy(v) for k, v in source.items() if k in LABEL_FIELDS})
    origins = [r.get("origin_step_id", indices[i]) for i, r in enumerate(rows)]
    terminal = source.get("outcome_frame")
    if ep.get("outcome") == "success":
        if terminal is not None and origins[0] <= terminal < origins[-1]:
            ep["outcome_frame"] = max(i for i, origin in enumerate(origins[:-1]) if origin <= terminal)
        else:
            ep.update(outcome="aborted", outcome_frame=None, outcome_reason="derived_window")
    elif ep.get("outcome") == "failure" and terminal is not None:
        # A failure view must end at the observation that follows the failure
        # action; later rollout/intervention frames are not part of the episode.
        if origins[0] <= terminal < origins[-1] and origins[-1] == terminal + 1:
            ep["outcome_frame"] = max(i for i, origin in enumerate(origins[:-1]) if origin <= terminal)
        else:
            ep.update(outcome="aborted", outcome_frame=None, outcome_reason="derived_window")
    elif origins[-1] != source["frames"] - 1:
        ep.update(outcome="aborted", outcome_frame=None, outcome_reason="derived_window")
    for i, row in enumerate(rows):
        if "base_subtask_index" not in row and "source_step_id" in row:
            raise ValueError(
                "Original subtask labels unavailable; rebuild this legacy view from control.mcap"
            )
        row.setdefault("base_subtask_index", row.get("subtask_index", -1))
        row["origin_step_id"] = origins[i]
        row["source_step_id"] = row["step_id"]
        row["step_id"] = i
        row["next_step_id"] = i + 1 if i + 1 < len(rows) else -1
        if i + 1 < len(rows) and indices[i + 1] != indices[i] + 1:
            row["vla_contiguous"] = all(
                r.get("vla_contiguous", r.get("transition_valid", False))
                for r in original[indices[i] : indices[i + 1]]
            )
            row["transition_valid"] = False
        if i + 1 < len(rows):
            row["dt_s"] = (rows[i + 1]["monotonic_ns"] - row["monotonic_ns"]) / 1e9
    rows[-1].update(transition_valid=False, dt_s=0)
    if indices[-1] != len(original) - 1:
        rows[-1]["action_valid"] = False
        rows[-1]["action"] = dict.fromkeys(rows[-1].get("action", {}), 0.0)
    ep.update(
        records=rows,
        lerobot_episode_index=new_index,
        frames=len(rows),
        derived_stale=False,
        source_annotations=source,
        applied_annotation_revision=ep.get("annotation_revision", 0),
        view_id=uuid.uuid4().hex,
    )
    ep["records"] = apply_annotations(rows, ep)
    return ep


def view_descriptor(root, ep):
    origins = ep.get("origin_step_ids")
    if origins is None:
        origins = [r.get("origin_step_id", r["step_id"]) for r in ep["records"]]
    return {
        "id": ep["view_id"],
        "root": str(root),
        "episode_index": ep["lerobot_episode_index"],
        "frames": ep["frames"],
        "outcome": ep["outcome"],
        "outcome_frame": ep.get("outcome_frame"),
        "annotation_revision": ep.get("applied_annotation_revision", 0),
        "origin_step_ids": origins,
    }


def register_derived_views(root, manifest):
    """Register local views so later source edits invalidate every materialization."""
    from linker_lerobot.data.models import Episode
    from linker_lerobot.data.store import JsonDirStore

    paths = {ep.get("source_episode_path") for ep in manifest["episodes"].values()} - {None}
    for filename in sorted(paths):
        path = Path(filename)
        if not path.exists():
            continue  # Portable exports can outlive the local recording store.
        store = JsonDirStore(path.parent.parent, Episode, path.name)
        with store.edit(path.parent.name) as source:
            entries = [
                ep for ep in manifest["episodes"].values() if ep.get("source_episode_path") == filename
            ]
            if any(
                ep.get("id") != source.id or ep.get("annotation_revision", 0) != source.annotation_revision
                for ep in entries
            ):
                manifest["finalized"] = False
                atomic_write_json(Path(root) / MANIFEST, manifest)
                raise ValueError("Annotations changed during processing; regenerate from the latest revision")
            source.derived_views = [v for v in source.derived_views if v["root"] != str(root)]
            source.derived_views.extend(view_descriptor(root, ep) for ep in entries)


def finish_lineage(src, dst, out, operation, parameters=None):
    manifest = getattr(src, "_linker_manifest", load_manifest(src.root))
    if manifest is None:
        from linker_lerobot.hardware_contract import propagate_dataset_contract

        propagate_dataset_contract(src.root, out, operation, parameters)
        return
    manifest = copy.deepcopy(manifest)
    manifest["finalized"] = False
    manifest["episodes"] = getattr(dst, "_linker_episodes", manifest["episodes"])
    manifest["lineage"].append(
        {"operation": operation, "parameters": parameters or {}, "source": str(src.root)}
    )
    if operation == "resample":
        manifest["rl_compatible"] = False
    if operation == "crop_resize":
        for ep in manifest["episodes"].values():
            ep.setdefault("preprocessing", {}).setdefault("images", []).append(parameters)
    target = Path(out) / "meta/linker"
    target.mkdir(parents=True, exist_ok=True)
    artifacts = Path(src.root) / "meta/linker/artifacts"
    if artifacts.exists():
        shutil.copytree(artifacts, target / "artifacts", dirs_exist_ok=True)
    atomic_write_json(Path(out) / MANIFEST, manifest)
    from linker_lerobot.data.training import recompute_masked_stats

    recompute_masked_stats(Path(out))
    from filelock import FileLock

    with FileLock(str(Path(src.root) / MANIFEST) + ".lock"):
        current = load_manifest(src.root)
        initial = getattr(src, "_linker_manifest", current)
        if current != initial:
            raise ValueError("Annotations changed during processing; regenerate from the latest revision")
        manifest["finalized"] = True
        atomic_write_json(Path(out) / MANIFEST, manifest)
    register_derived_views(out, manifest)
    from linker_lerobot.hardware_contract import propagate_dataset_contract

    propagate_dataset_contract(src.root, out, operation, parameters)
