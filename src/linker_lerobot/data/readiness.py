"""Shared training/export preconditions and a lock against concurrent label edits."""

import json
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

from filelock import FileLock

from linker_lerobot.data.capture import MANIFEST, load_manifest
from linker_lerobot.data.protocol import SUPPORTED_PROTOCOL_VERSIONS


def require_ready(root, *, allow_stale=False, require_protocol=False):
    manifest = load_manifest(Path(root))
    if manifest is None:
        training = Path(root) / "meta/linker/training_view.json"
        if training.is_file() and not allow_stale:
            from linker_lerobot.convert.task_collection import source_signature
            from linker_lerobot.data.models import Episode

            view = json.loads(training.read_text())
            if not view.get("finalized"):
                raise ValueError("训练集尚未完成生成")
            for source in view.get("sources", []):
                path = Path(source["path"])
                if (
                    path.is_file()
                    and source_signature(Episode.model_validate_json(path.read_text())) != source["signature"]
                ):
                    raise ValueError("原始标注已改变，请重新生成任务训练集")
        if require_protocol:
            raise ValueError("Training requires a versioned Linker capture")
        return None
    if manifest.get("protocol_version") not in SUPPORTED_PROTOCOL_VERSIONS:
        raise ValueError("Unsupported capture protocol")
    if not manifest.get("finalized"):
        raise ValueError("Dataset is still open or finalization failed")
    for ep in manifest["episodes"].values():
        if not allow_stale and (
            ep.get("derived_stale")
            or ep.get("applied_annotation_revision", ep.get("annotation_revision", 0))
            != ep.get("annotation_revision", 0)
        ):
            raise ValueError("Annotations changed; regenerate the training dataset")
        source = Path(ep["source_episode_path"]) if ep.get("source_episode_path") else None
        if source and source.exists() and not allow_stale:
            original = json.loads(source.read_text())
            if original.get("id") == ep.get("id") and original.get("annotation_revision", 0) != ep.get(
                "annotation_revision", 0
            ):
                raise ValueError(
                    "Annotations changed at the original episode; regenerate the training dataset"
                )
    return manifest


@contextmanager
def ready_dataset(root):
    from linker_lerobot.data.transactions import publication_lock

    with publication_lock(root), _locked_manifest(root) as manifest:
        yield manifest


@contextmanager
def _locked_manifest(root):
    path = Path(root) / MANIFEST
    if path.exists():
        with FileLock(str(path) + ".lock"):
            manifest = require_ready(root)
            yield manifest
            if require_ready(root) != manifest:
                raise ValueError("Dataset changed during export")
    else:
        yield require_ready(root)


def checked_export(function):
    @wraps(function)
    def wrapped(root, *args, **kwargs):
        with ready_dataset(root):
            return function(Path(root), *args, **kwargs)

    return wrapped
