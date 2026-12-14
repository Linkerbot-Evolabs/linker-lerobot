from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query

from linker_lerobot.data import utcnow
from linker_lerobot.web.deps import get_state
from linker_lerobot.web.schemas import (
    AnnotationRestoreRequest,
    ConvertEpisodeRequest,
    EpisodePatch,
    LatencyBindRequest,
)

router = APIRouter(prefix="/api/episodes", tags=["episodes"])


def qc_status(ep):
    if ep.qc is None:
        return "unchecked"
    if not ep.qc.ok or ep.qc.errors:
        return "error"
    if any(w.startswith("qc skipped:") for w in ep.qc.warnings):
        return "unchecked"
    return "warning" if ep.qc.warnings else "ok"


@router.get("/page")
def episode_page(
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    valid: Literal["true", "false", "unreviewed"] | None = None,
    task_id: str | None = None,
    q: str = "",
    outcome: Literal["success", "failure", "aborted", "unknown"] | None = None,
    qc: Literal["ok", "warning", "error", "unchecked"] | None = None,
    depth: bool | None = None,
    after: str | None = None,
):
    eps = get_state().data.episodes.list()
    if valid:
        expected = {"true": True, "false": False, "unreviewed": None}[valid]
        eps = [e for e in eps if e.valid is expected]
    if task_id:
        eps = [e for e in eps if e.task_id == task_id]
    if q.strip():
        term = q.strip().casefold()
        eps = [
            e
            for e in eps
            if term in " ".join((e.id, e.notes, e.task_snapshot.name if e.task_snapshot else "")).casefold()
        ]
    if outcome:
        eps = [e for e in eps if e.outcome == outcome]
    if qc:
        eps = [e for e in eps if qc_status(e) == qc]
    if depth is not None:
        eps = [
            e for e in eps if bool(e.collection_metadata.get("recording", {}).get("depth_topics")) == depth
        ]
    eps.sort(key=lambda e: (e.started_at, e.id), reverse=True)
    if after:
        cursor = get_state().data.episodes.get(after)
        eps = [e for e in eps if e.id != after and e.save_status == "saved"]
        if cursor:
            older = [e for e in eps if (e.started_at, e.id) < (cursor.started_at, cursor.id)]
            eps = older or eps
    return {
        "items": [e.model_dump() for e in eps[offset : offset + limit]],
        "total": len(eps),
        "offset": offset,
        "limit": limit,
        "counts": {
            "total": len(eps),
            "valid": sum(e.valid is True for e in eps),
            "pending": sum(e.valid is None for e in eps),
        },
    }


@router.get("")
def list_episodes(valid: str | None = None, task_id: str | None = None, limit: int = 200):
    eps = get_state().data.episodes.list()
    if task_id:
        eps = [e for e in eps if e.task_id == task_id]
    if valid == "true":
        eps = [e for e in eps if e.valid is True]
    elif valid == "false":
        eps = [e for e in eps if e.valid is False]
    elif valid == "unreviewed":
        eps = [e for e in eps if e.valid is None]
    eps.sort(key=lambda e: e.started_at, reverse=True)
    return [e.model_dump() for e in eps[:limit]]


@router.get("/{episode_id}")
def get_episode(episode_id: str):
    e = get_state().data.episodes.get(episode_id)
    if e is None:
        raise HTTPException(404, "episode not found")
    d = e.model_dump()
    d["dir"] = str(get_state().data.episodes.dir_for(episode_id))
    return d


@router.patch("/{episode_id}")
def patch_episode(episode_id: str, body: EpisodePatch):
    st = get_state()
    from linker_lerobot.data.annotations import LABEL_FIELDS, AnnotationConflict, edit_annotations
    from linker_lerobot.web.deps import require_dataset_ready

    with st.lock:
        e = st.data.episodes.get(episode_id)
        if e is None:
            raise HTTPException(404, "episode not found")
        if e.save_status in ("recording", "saving"):
            raise HTTPException(409, "episode is still being recorded or saved")
        changes = body.model_dump(exclude_unset=True)
        coordinates = {
            k: changes.pop(k) for k in ("expected_revision", "coordinate_space", "view_id") if k in changes
        }
        if body.task_id is not None:
            changes["task_snapshot"] = st.data.tasks.get(body.task_id) or e.task_snapshot
        if body.task_snapshot is not None:
            if e.task_snapshot is None or body.task_snapshot.id != e.task_snapshot.id:
                raise HTTPException(400, "task snapshot must keep the original task identity")
            original = {s.index for s in e.task_snapshot.subtasks}
            indices = [s.index for s in body.task_snapshot.subtasks]
            if set(indices) != original or len(indices) != len(original):
                raise HTTPException(400, "subtask text edits must preserve subtask indices")
        if e.protocol_version and e.lerobot_root and LABEL_FIELDS & changes.keys():
            require_dataset_ready(Path(e.lerobot_root), allow_stale=True)
        try:
            e = edit_annotations(st.data.episodes, episode_id, changes, **coordinates)
        except AnnotationConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    return e.model_dump()


@router.post("/{episode_id}/annotations/restore")
def restore_annotation(episode_id: str, body: AnnotationRestoreRequest):
    from linker_lerobot.data.annotations import REVIEW_FIELDS, AnnotationConflict, edit_annotations

    st = get_state()
    with st.lock:
        current = st.data.episodes.get(episode_id)
        if current is None:
            raise HTTPException(404, "episode not found")
        if current.annotation_revision != body.expected_revision:
            raise HTTPException(409, "Annotations changed; reload before restoring")
        if current.lerobot_root:
            from linker_lerobot.web.deps import require_dataset_ready

            require_dataset_ready(Path(current.lerobot_root), allow_stale=True)
        snapshot = next((h for h in current.annotation_history if h["revision"] == body.revision), None)
        if snapshot is None:
            raise HTTPException(404, "annotation revision not found")
        try:
            return edit_annotations(
                st.data.episodes,
                episode_id,
                {k: snapshot[k] for k in REVIEW_FIELDS if k in snapshot},
                expected_revision=body.expected_revision,
            ).model_dump()
        except AnnotationConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc


@router.post("/{episode_id}/refresh", status_code=202)
def refresh_episode(episode_id: str, view_id: str | None = None):
    st = get_state()
    ep = st.data.episodes.get(episode_id)
    if ep is None or not ep.lerobot_root:
        raise HTTPException(404, "converted episode not found")
    if view_id:
        view = next((v for v in ep.derived_views if v["id"] == view_id), None)
        if view is None:
            raise HTTPException(404, "derived view not found")
        ep = ep.model_copy(
            update={"lerobot_root": view["root"], "lerobot_episode_index": view["episode_index"]}
        )
    from linker_lerobot.web.deps import require_dataset_ready

    require_dataset_ready(Path(ep.lerobot_root), allow_stale=True)

    def run(ctx):
        from contextlib import ExitStack

        from filelock import FileLock

        from linker_lerobot.data.capture import MANIFEST, load_manifest
        from linker_lerobot.data.store import atomic_write_json
        from linker_lerobot.process.ops import refresh_annotations

        source = Path(ep.lerobot_root)
        # Unique, bounded names allow retries and repeated refreshes without growing the source name.
        target = source.parent / f"labels_{ep.annotation_revision}_{ctx.job.id}"
        refresh_annotations(source, target)
        with st.lock, ExitStack() as stack:
            require_dataset_ready(source, allow_stale=True)
            related = [item for item in st.data.episodes.iter() if item.lerobot_root == str(source)]
            locked = [
                stack.enter_context(st.data.episodes.edit(item.id))
                for item in sorted(related, key=lambda x: x.id)
            ]
            stack.enter_context(FileLock(str(source / MANIFEST) + ".lock"))
            current, derived = load_manifest(source), load_manifest(target)
            if current and derived:

                def revisions(manifest):
                    return {k: v["annotation_revision"] for k, v in manifest["episodes"].items()}

                if revisions(current) != revisions(derived):
                    derived["finalized"] = False
                    atomic_write_json(target / MANIFEST, derived)
                    raise ValueError(
                        "Annotations changed during refresh; regenerate from the latest revision"
                    )
            for item in locked:
                if item.lerobot_root == str(source):
                    from linker_lerobot.data.lineage import view_descriptor

                    views = [v for v in item.derived_views if v["root"] != str(target)] + [
                        view_descriptor(target, v) for v in derived["episodes"].values() if v["id"] == item.id
                    ]
                    item.lerobot_root, item.derived_stale, item.derived_views = str(target), False, views
        matching = derived["episodes"][str(ep.lerobot_episode_index or 0)]
        return {"root": str(target), "view_id": matching["view_id"]}

    return st.jobs.submit("refresh_annotations", run, {"episode_id": episode_id}).to_dict()


@router.delete("/{episode_id}", status_code=204)
def delete_episode(episode_id: str):
    st = get_state()
    ep = st.data.episodes.get(episode_id)
    if ep is not None and ep.save_status in ("recording", "saving"):
        raise HTTPException(409, "episode is still being recorded or saved")
    if st.session is not None and st.session.status.episode_id == episode_id:
        raise HTTPException(409, "episode is being recorded")
    if not st.data.episodes.delete(episode_id):
        raise HTTPException(404, "episode not found")


@router.post("/{episode_id}/latency")
def bind_latency(episode_id: str, body: LatencyBindRequest):
    from linker_lerobot.data.latency import bind_episode_latency
    from linker_lerobot.web.deps import require_dataset_ready

    st = get_state()
    with st.lock:
        ep = st.data.episodes.get(episode_id)
        if ep is None:
            raise HTTPException(404, "episode not found")
        if ep.lerobot_root:
            require_dataset_ready(Path(ep.lerobot_root), allow_stale=True)
        try:
            return bind_episode_latency(st.data, episode_id, body.profiles)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc


@router.get("/{episode_id}/mcap/topics")
def episode_mcap_topics(episode_id: str):
    st = get_state()
    e = st.data.episodes.get(episode_id)
    if e is None:
        raise HTTPException(404, "episode not found")
    from linker_lerobot.convert.mcap_to_lerobot import mcap_channels

    d = st.data.episodes.dir_for(episode_id)
    return mcap_channels([d / f for f in e.mcap_files])


@router.post("/{episode_id}/convert", status_code=202)
def convert_episode_job(episode_id: str, body: ConvertEpisodeRequest):
    st = get_state()
    e = st.data.episodes.get(episode_id)
    if e is None:
        raise HTTPException(404, "episode not found")
    if e.mode != "mcap":
        raise HTTPException(400, "direct-mode episodes are already a LeRobot dataset")
    if e.save_status != "saved":
        raise HTTPException(409, f"episode is {e.save_status}")
    window = (
        (body.start_time_ns, body.end_time_ns)
        if body.start_time_ns is not None and body.end_time_ns is not None
        else None
    )

    def _run(ctx):
        from linker_lerobot.convert import convert_episode, verify_dataset

        root = convert_episode(
            st.data,
            episode_id,
            repo_id=body.repo_id,
            fps=body.fps,
            codebase_version=body.codebase_version,
            overwrite=body.overwrite,
            trim_window_ns=window,
            video_encoder=body.video_encoder,
            progress_callback=ctx.report,
        )
        import json

        report_path = Path(root) / "meta/linker/conversion_report.json"
        res = (
            json.loads(report_path.read_text())["verification"]
            if report_path.exists()
            else verify_dataset(Path(root))
        )
        ctx.progress(0.99, "quality checks")
        from linker_lerobot.data.qc.dataset_checks import check_dataset_episode

        try:
            qc = check_dataset_episode(Path(root), 0)
        except Exception as exc:  # noqa: BLE001
            qc = {"ok": True, "checks": {}, "warnings": [f"qc skipped: {exc}"], "errors": []}
        ep = st.data.episodes.get(episode_id)
        if ep is not None:
            from linker_lerobot.data import QcResult

            qc_result = QcResult(
                ok=res["ok"] and qc["ok"],
                checks={"verify": res, **qc["checks"]},
                warnings=qc["warnings"],
                errors=res["errors"] + qc["errors"],
                checked_at=utcnow(),
            )
            st.data.episodes.update(episode_id, qc=qc_result)
        return {"root": str(root), "verify": res, "qc": qc}

    job = st.jobs.submit("convert_episode", _run, {"episode_id": episode_id, **body.model_dump()})
    return job.to_dict()
