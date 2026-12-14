"""Dataset-level operations: list datasets, preprocess (merge/resample/crop/remove/stats), export."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from linker_lerobot.web.deps import get_state, require_dataset_ready

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/process", tags=["process"])


def dataset_summary(root: Path) -> dict[str, Any] | None:
    info_p = root / "meta" / "info.json"
    if not info_p.exists():
        return None
    try:
        info = json.loads(info_p.read_text())
    except Exception:  # noqa: BLE001
        return None
    feats = info.get("features", {})
    return {
        "root": str(root),
        "repo_id": info.get("repo_id"),
        "version": info.get("codebase_version"),
        "episodes": info.get("total_episodes"),
        "frames": info.get("total_frames"),
        "fps": info.get("fps"),
        "robot_type": info.get("robot_type"),
        "cameras": [k for k, v in feats.items() if v.get("dtype") in ("video", "image")],
        "state_names": (feats.get("observation.state") or {}).get("names"),
        "action_names": (feats.get("action") or {}).get("names"),
    }


def _allowed_roots() -> list[Path]:
    """Configured data root, dataset roots, task stores and linked episode roots."""
    st = get_state()
    roots = {st.data.root.resolve(), st.data.datasets_dir.resolve()}
    roots.update(Path(t.storage_dir).resolve() for t in st.data.tasks.list() if t.storage_dir)
    roots.update(Path(e.lerobot_root).resolve() for e in st.data.episodes.iter() if e.lerobot_root)
    return sorted(roots)


def _require_allowed(path: Path, label: str = "path") -> Path:
    resolved = path.expanduser().resolve()
    if not any(resolved == root or root in resolved.parents for root in _allowed_roots()):
        raise HTTPException(403, f"{label} is outside the configured data root")
    return resolved


def discover_datasets(extra: list[Path] | None = None) -> list[dict[str, Any]]:
    st = get_state()
    roots: list[Path] = []
    task_roots = [Path(t.storage_dir) / "datasets" for t in st.data.tasks.list() if t.storage_dir]
    for base in [st.data.datasets_dir, *task_roots, *(extra or [])]:
        if not base.exists():
            continue
        if (base / "meta" / "info.json").exists():
            roots.append(base)
        for p in base.rglob("meta/info.json"):
            roots.append(p.parent.parent)
    out, seen = [], set()
    for r in roots:
        if r in seen:
            continue
        seen.add(r)
        s = dataset_summary(r)
        if s:
            out.append(s)
    return sorted(out, key=lambda d: d["root"])


@router.get("/datasets")
def list_datasets():
    return discover_datasets()


@router.get("/datasets/info")
def dataset_info(root: str):
    s = dataset_summary(_require_allowed(Path(root), "dataset root"))
    if s is None:
        raise HTTPException(404, "not a LeRobot dataset root")
    return s


@router.get("/readiness")
def dataset_readiness(root: str):
    """The same preconditions used by export, exposed before submitting a job."""
    path = _require_allowed(Path(root), "dataset root")
    errors = []
    try:
        if not (path / "meta" / "info.json").is_file():
            raise HTTPException(404, "not a LeRobot dataset root")
        require_dataset_ready(path)
    except HTTPException as exc:
        errors.append(str(exc.detail))
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
    return {"ready": not errors, "errors": errors}


class RunRequest(BaseModel):
    op: str
    root: str | None = None
    out: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class ExportRequest(BaseModel):
    root: str
    format: str  # h5 | v21 | hub
    out: str | None = None
    repo_id: str | None = None
    private: bool = True


def _default_out(root: Path, suffix: str) -> Path:
    return root.parent / f"{root.name}_{suffix}"


@router.post("/run", status_code=202)
def run_process(body: RunRequest):
    st = get_state()
    op, params = body.op, body.params
    root = _require_allowed(Path(body.root), "dataset root") if body.root else None
    out = _require_allowed(Path(body.out), "output path") if body.out else None
    inputs = (
        [_require_allowed(Path(r), "merge input") for r in params.get("roots", [])]
        if op == "merge"
        else [root]
        if root
        else []
    )
    for source in inputs:
        require_dataset_ready(source)

    def _job(ctx):
        from linker_lerobot.process import ops

        for source in inputs:
            require_dataset_ready(source)

        ctx.progress(0.05, f"{op} starting")
        if op == "merge":
            roots = [_require_allowed(Path(r), "merge input") for r in params.get("roots", [])]
            if len(roots) < 2:
                raise ValueError("merge needs at least two dataset roots")
            target = out or st.data.datasets_dir / "merged"
            return {
                "root": str(
                    ops.merge(
                        roots,
                        target,
                        ctx=ctx,
                        allow_mixed_configuration=bool(params.get("allow_mixed_configuration", False)),
                    )
                )
            }
        if root is None:
            raise ValueError("root is required")
        if op == "resample":
            return {
                "root": str(
                    ops.resample(
                        root,
                        out or _default_out(root, f"fps{int(params['fps'])}"),
                        int(params["fps"]),
                        ctx=ctx,
                    )
                )
            }
        if op == "crop_resize":
            c, r = params.get("crop") or {}, params.get("resize") or {}
            return {
                "root": str(
                    ops.crop_resize(
                        root,
                        out or _default_out(root, "crop"),
                        crop=(int(c["x"]), int(c["y"]), int(c["w"]), int(c["h"])) if c else None,
                        resize=(int(r["w"]), int(r["h"])) if r else None,
                        ctx=ctx,
                    )
                )
            }
        if op == "remove_features":
            feats = [f.strip() for f in str(params.get("features", "")).split(",") if f.strip()]
            return {
                "root": str(ops.remove_features(root, out or _default_out(root, "pruned"), feats, ctx=ctx))
            }
        if op == "recompute_stats":
            return {"root": str(ops.recompute_stats(root, ctx=ctx))}
        if op == "trim":
            return {
                "root": str(
                    ops.trim_episode(
                        root,
                        out or _default_out(root, "trim"),
                        int(params["episode_index"]),
                        float(params["start_t"]),
                        float(params["end_t"]),
                        ctx=ctx,
                    )
                )
            }
        if op == "split":
            return {
                name: str(r)
                for name, r in ops.split(
                    root, out or _default_out(root, "split"), params["splits"], ctx=ctx
                ).items()
            }
        if op == "fk_augment":
            return {
                "root": str(
                    ops.fk_augment(
                        root,
                        out or _default_out(root, "ee"),
                        params["urdf_path"],
                        params["ee_frame"],
                        side=params.get("side", "right"),
                        joint_names=params.get("joint_names"),
                        ctx=ctx,
                    )
                )
            }
        if op == "delete_episodes":
            return {
                "root": str(
                    ops.delete_episodes(
                        root, out or _default_out(root, "del"), [int(i) for i in params["episodes"]], ctx=ctx
                    )
                )
            }
        raise ValueError(f"unknown op {op!r}")

    return st.jobs.submit(f"process:{op}", _job, body.model_dump()).to_dict()


@router.post("/export", status_code=202)
def export_dataset(body: ExportRequest):
    st = get_state()
    root = _require_allowed(Path(body.root), "dataset root")
    out = _require_allowed(Path(body.out), "output path") if body.out else None
    require_dataset_ready(root)
    if not (root / "meta" / "info.json").exists():
        raise HTTPException(404, "not a LeRobot dataset root")

    def _job(ctx):
        require_dataset_ready(root)
        ctx.progress(0.05, f"export {body.format} from {root}")
        if body.format == "h5":
            from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5

            target = out or _default_out(root, "h5")
            return {
                "files": [
                    str(p) for p in lerobot_to_h5(root, target, per_episode=True, progress=ctx.progress)
                ]
            }
        if body.format == "v21":
            from linker_lerobot.convert.v30_v21 import v30_to_v21

            target = out or _default_out(root, "v21")
            return {"root": str(v30_to_v21(root, target))}
        if body.format == "hub":
            from linker_lerobot.convert.hub import push_dataset

            if not body.repo_id:
                raise ValueError("repo_id required for hub export")
            return {"url": push_dataset(root, body.repo_id, private=body.private)}
        raise ValueError(f"unknown format {body.format!r}")

    return st.jobs.submit(f"export:{body.format}", _job, body.model_dump()).to_dict()
