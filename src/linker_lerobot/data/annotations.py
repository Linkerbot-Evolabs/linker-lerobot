"""Versioned review edits and invalidation of derived training metadata."""

from __future__ import annotations

import copy
from pathlib import Path

from filelock import FileLock

from linker_lerobot.data.capture import MANIFEST, load_manifest
from linker_lerobot.data.store import atomic_write_json

LABEL_FIELDS = {"valid", "outcome", "outcome_reason", "outcome_frame", "subtask_ranges", "task_snapshot"}
REVIEW_FIELDS = LABEL_FIELDS | {"notes", "invalid_reason"}


class AnnotationConflict(ValueError):  # noqa: N818
    pass


def annotate_episode(
    episode,
    changes: dict,
    *,
    expected_revision=None,
    view_id=None,
    coordinate_space="source",
    source_episode_path=None,
):
    from linker_lerobot.data.models import Episode, utcnow

    if expected_revision is not None and expected_revision != episode.annotation_revision:
        raise AnnotationConflict("Annotations changed; reload before editing")
    changes = copy.deepcopy(changes)
    if coordinate_space == "view":
        view = next((v for v in episode.derived_views if v["id"] == view_id), None)
        if view is None or view["annotation_revision"] != episode.annotation_revision:
            raise AnnotationConflict("Unknown or outdated derived view")
        mapping = view["origin_step_ids"]
        if changes.get("outcome_frame") is not None:
            frame = changes["outcome_frame"]
            if not 0 <= frame < len(mapping) - 1:
                raise ValueError("outcome frame is outside the derived view")
            changes["outcome_frame"] = mapping[frame]
        for interval in changes.get("subtask_ranges", []):
            if not 0 <= interval["start"] < interval["end"] <= len(mapping):
                raise ValueError("subtask interval is outside the derived view")
            interval["start"], interval["end"] = mapping[interval["start"]], mapping[interval["end"] - 1] + 1
    elif coordinate_space != "source":
        raise ValueError("Unknown annotation coordinate space")
    values = {**episode.model_dump(), **changes}
    updated = Episode.model_validate(values)
    if updated.outcome != episode.outcome and "outcome_frame" not in changes:
        updated.outcome_frame = None
    if updated.outcome not in {"success", "failure"}:
        updated.outcome_frame = None
    if updated.outcome_frame is not None and not 0 <= updated.outcome_frame < max(
        0, (episode.frames or 0) - 1
    ):
        raise ValueError("outcome frame must reference an action before the final observation")
    previous_end = 0
    valid_subtasks = {s.index for s in updated.task_snapshot.subtasks} if updated.task_snapshot else set()
    for item in sorted(updated.subtask_ranges, key=lambda r: r.get("start", -1)):
        if set(item) != {"start", "end", "index"} or not previous_end <= item["start"] < item["end"] <= (
            episode.frames or 0
        ):
            raise ValueError("subtask ranges must be nonoverlapping [start, end) frame intervals")
        if item["index"] not in valid_subtasks:
            raise ValueError("unknown subtask index")
        previous_end = item["end"]
    if any(getattr(episode, k) != getattr(updated, k) for k in REVIEW_FIELDS):
        updated.annotation_history.append(
            {
                "revision": episode.annotation_revision,
                "at": utcnow(),
                **{k: episode.model_dump()[k] for k in REVIEW_FIELDS},
            }
        )
        updated.annotation_revision += 1
        updated.annotation_source = "operator"
        updated.annotation_version = "manual_sparse_v1"
        updated.derived_stale = bool(episode.lerobot_root or episode.derived_views)
    updated.updated_at = utcnow()
    roots = {v["root"] for v in updated.derived_views}
    if updated.lerobot_root:
        roots.add(updated.lerobot_root)
    if updated.derived_stale:
        for root_name in sorted(roots):
            root = Path(root_name)
            path = root / MANIFEST
            if path.exists():
                with FileLock(str(path) + ".lock"):
                    manifest = load_manifest(root)
                    for entry in manifest["episodes"].values():
                        if entry.get("id") != updated.id:
                            continue
                        if source_episode_path is not None:
                            entry["source_episode_path"] = str(Path(source_episode_path).resolve())
                        entry["source_annotations"] = {
                            **{k: copy.deepcopy(updated.model_dump()[k]) for k in LABEL_FIELDS},
                            "frames": updated.frames,
                        }
                        for key in {
                            "derived_stale",
                            "annotation_revision",
                            "annotation_history",
                            "annotation_source",
                            "annotation_version",
                        }:
                            entry[key] = copy.deepcopy(updated.model_dump()[key])
                    atomic_write_json(path, manifest)
    return updated


def edit_annotations(store, episode_id, changes, **coordinates):
    with store.edit(episode_id) as current:
        if current.save_status != "saved":
            raise AnnotationConflict("Episode is still being saved or failed")
        updated = annotate_episode(
            current, changes, source_episode_path=store.path_for(episode_id), **coordinates
        )
        for key, value in updated.__dict__.items():
            setattr(current, key, value)
    return updated
