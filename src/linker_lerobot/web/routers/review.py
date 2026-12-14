"""Episode review from saved raw recordings or converted LeRobot datasets."""

from __future__ import annotations

import json
import logging
import struct
import time
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, urlencode

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

from linker_lerobot.web.deps import get_state, require_dataset_ready
from linker_lerobot.web.origin import MEDIA_HEADERS

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/review", tags=["review"])


def _dataset_for(root: Path):
    root = Path(root).resolve()
    if not any(root == allowed or allowed in root.parents for allowed in _allowed_roots()):
        raise HTTPException(403, "dataset is outside the configured data root")
    require_dataset_ready(root, allow_stale=True)
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from linker_lerobot.data.dataset_reader import DatasetReader

    if not (root / "meta" / "info.json").exists():
        raise HTTPException(404, f"no LeRobot dataset at {root}")
    meta = LeRobotDatasetMetadata(repo_id=root.name, root=root)
    return meta, DatasetReader


def _episode(meta, index):
    if index < 0 or index >= meta.total_episodes:
        raise HTTPException(404, "dataset episode not found")
    return meta.episodes[index]


def _allowed_roots() -> list[Path]:
    """Data root + every dataset root known to the app (discovered or linked from an episode)."""
    from linker_lerobot.web.routers.process import discover_datasets

    st = get_state()
    roots = {st.data.root.resolve()}
    roots.update(Path(d["root"]).resolve() for d in discover_datasets())
    roots.update(Path(e.lerobot_root).resolve() for e in st.data.episodes.iter() if e.lerobot_root)
    return sorted(roots)


@router.get("/dataset")
def dataset_overview(root: str):
    meta, _ = _dataset_for(Path(root))
    eps = []
    for i in range(meta.total_episodes):
        ep = meta.episodes[i]
        eps.append(
            {
                "index": i,
                "length": int(ep.get("length", 0)),
                "tasks": ep.get("tasks"),
                "from": int(ep.get("dataset_from_index", 0)),
                "to": int(ep.get("dataset_to_index", 0)),
            }
        )
    return {
        "root": str(root),
        "fps": meta.fps,
        "cameras": list(meta.camera_keys),
        "features": {
            k: {"dtype": v["dtype"], "shape": v["shape"], "names": v.get("names")}
            for k, v in meta.features.items()
        },
        "episodes": eps,
    }


@router.get("/series")
def series(root: str, episode: int = 0, max_points: Annotated[int, Query(ge=2, le=10000)] = 2000):
    """Per-frame numeric series for one episode (downsampled), for the curve viewer."""
    import pyarrow.dataset as pds

    meta, _ = _dataset_for(Path(root))
    ep = _episode(meta, episode)
    a, b = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
    dataset = pds.dataset(str(Path(root) / "data"), format="parquet")
    columns = [
        k
        for k in (
            "timestamp",
            "frame_index",
            "observation.state",
            "action",
            "observation.velocity",
            "linker.state_valid",
            "sub_task_index",
            "task_index",
        )
        if k in dataset.schema.names
    ]
    table = dataset.to_table(
        columns=columns, filter=(pds.field("index") >= a) & (pds.field("index") < b)
    ).sort_by("frame_index")
    n = table.num_rows
    idx = np.linspace(0, n - 1, min(n, max_points), dtype=int) if n else np.array([], dtype=int)
    out = {
        "frames": n,
        "fps": meta.fps,
        "duration": max(0, n - 1) / meta.fps,
        "t": table.column("timestamp").to_numpy()[idx].astype(float).tolist(),
        "frame_index": table.column("frame_index").to_numpy()[idx].astype(int).tolist(),
        "features": {},
        "state_connections_valid": [],
    }
    if n and "linker.state_valid" in table.column_names:
        validity = np.asarray(table.column("linker.state_valid").to_pylist(), dtype=float) > 0
        # Preserve point masks separately: a valid sampled point can follow an unsampled gap.
        out["state_connections_valid"] = [np.zeros(validity.shape[1], dtype=bool).tolist()] + [
            validity[a : b + 1].all(axis=0).tolist() for a, b in zip(idx[:-1], idx[1:], strict=True)
        ]
    for key in ("observation.state", "action", "observation.velocity", "linker.state_valid"):
        if key not in table.column_names:
            continue
        if not n:
            continue
        col = np.asarray(table.column(key).take(idx).to_pylist(), dtype=float)
        names = meta.features[key].get("names") or [f"{key}[{i}]" for i in range(col.shape[1])]
        if isinstance(names, dict):
            names = list(names.values())[0] if names else []
        out["features"][key] = {"names": list(names), "values": col.round(5).tolist()}
    for key in ("sub_task_index", "task_index"):
        if key in table.column_names:
            out["features"][key] = {
                "names": [key],
                "values": table.column(key).to_numpy()[idx].astype(float).reshape(-1, 1).tolist(),
            }
    return out


@router.get("/video")
def video(root: str, camera: str, episode: int = 0):
    """Locate the mp4 holding ``episode`` for ``camera`` and return its path + time offsets."""
    meta, _ = _dataset_for(Path(root))
    ep = _episode(meta, episode)
    key = camera if camera.startswith("observation.images.") else f"observation.images.{camera}"
    if key not in meta.video_keys:
        raise HTTPException(404, "video camera not found")
    chunk = ep.get(f"videos/{key}/chunk_index", 0)
    file_idx = ep.get(f"videos/{key}/file_index", 0)
    from_ts = float(ep.get(f"videos/{key}/from_timestamp", 0.0))
    to_ts = float(ep.get(f"videos/{key}/to_timestamp", 0.0))
    rel = meta.video_path.format(video_key=key, chunk_index=int(chunk), file_index=int(file_idx))
    path = Path(root) / rel
    if not path.exists():
        raise HTTPException(404, f"video not found: {rel}")
    return {
        "url": f"/api/review/file?{urlencode({'path': str(path)})}",
        "from_timestamp": from_ts,
        "to_timestamp": to_ts,
        "fps": meta.fps,
    }


@router.get("/file")
def file(path: str):
    """Range-capable file streaming (video seeking) restricted to the data root."""
    p = Path(path).resolve()
    if not any(p == a or a in p.parents for a in _allowed_roots()):
        raise HTTPException(403, "path is not inside a known dataset root")
    if not p.is_file():
        raise HTTPException(404, "file not found")
    for parent in p.parents:
        if (parent / "meta" / "info.json").exists():
            require_dataset_ready(parent, allow_stale=True)
            break
    return FileResponse(p, headers=dict(MEDIA_HEADERS))


def _raw_source(episode_id: str):
    from mcap.exceptions import McapError

    from linker_lerobot.web.raw_review import read_recording

    st = get_state()
    directory = st.data.episodes.dir_for(episode_id).resolve()
    episode = st.data.episodes.get(episode_id)
    if episode is None:
        raise HTTPException(404, "episode not found")
    base = st.data.episodes.root.resolve()
    if episode.collection_root:
        task = st.data.tasks.get(episode.task_id)
        if task is None or task.storage_dir != episode.collection_root:
            raise HTTPException(403, "原始记录路径不在采集目录内")
        # Use this episode's configured collection, retaining the containment check
        # for both the episodes directory and the individual recording after resolution.
        base = Path(task.storage_dir).resolve() / "episodes"
    if directory.parent != base or directory.name != episode_id:
        raise HTTPException(403, "原始记录路径不在采集目录内")
    if episode.mode != "mcap":
        raise HTTPException(409, "此记录使用直接数据集模式")
    if episode.save_status != "saved":
        raise HTTPException(409, episode.save_error or "录制尚未完成保存，暂不能回放")
    path = directory / "control.mcap"
    if path.resolve().parent != directory:
        raise HTTPException(403, "原始控制文件路径不在采集目录内")
    if not path.is_file():
        raise HTTPException(404, "此记录缺少原始控制流；旧版记录可先生成训练数据再查看")
    try:
        recording = read_recording(path)
        recording.validate_episode(episode)
    except (OSError, ValueError, KeyError, TypeError, EOFError, McapError, struct.error) as exc:
        raise HTTPException(409, f"原始记录无法读取：{exc}") from exc
    return episode, directory, recording


@router.get("/episode/{episode_id}/raw/series")
def raw_series(
    episode_id: str,
    max_points: Annotated[int, Query(ge=2, le=10000)] = 2000,
    start: float | None = None,
    end: float | None = None,
):
    episode, _, recording = _raw_source(episode_id)
    try:
        if (start is None) != (end is None) or (
            start is not None
            and not (
                np.isfinite(start)
                and np.isfinite(end)
                and 0 <= start <= end
                and end - start <= 30
                and start <= recording.duration
            )
        ):
            raise HTTPException(400, "曲线窗口必须在记录范围内，且不超过 30 秒")
        return recording.series(episode, max_points, start, end)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(409, f"原始记录的数值数据无法读取：{exc}") from exc


@router.get("/episode/{episode_id}/raw/inspection")
def raw_inspection(episode_id: str):
    episode, _, recording = _raw_source(episode_id)
    try:
        return recording.inspection(episode)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(409, f"原始记录的审查信息无法读取：{exc}") from exc


@router.get("/episode/{episode_id}/raw/frame")
def raw_frame(episode_id: str, camera: str, index: int):
    from mcap.exceptions import McapError

    _, _, recording = _raw_source(episode_id)
    try:
        image = recording.image(camera.removeprefix("observation.images."), index)
    except IndexError as exc:
        raise HTTPException(400, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (OSError, ValueError, EOFError, McapError, struct.error) as exc:
        raise HTTPException(409, str(exc)) from exc
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store", **MEDIA_HEADERS})


def _preview_response(episode_id, meta):
    return {
        "status": "ready",
        "key": meta["key"],
        "videos": {
            camera: {
                "url": f"/api/review/episode/{quote(episode_id, safe='')}/raw/preview/file?{urlencode({'camera': camera, 'version': meta['key']})}",
                "from_timestamp": 0,
                "to_timestamp": meta["duration"],
                "fps": meta["fps"],
            }
            for camera in meta["videos"]
        },
    }


@router.post("/episode/{episode_id}/raw/preview")
def raw_preview(episode_id: str, retry: bool = False, full: bool = False):
    from linker_lerobot.web.raw_preview import create_preview, preview_key, ready_preview

    episode, _, recording = _raw_source(episode_id)
    if not recording.cameras:
        return {"status": "ready", "videos": {}}
    try:
        cached = ready_preview(recording, episode.fps)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if cached is not None:
        return _preview_response(episode_id, cached)
    if not full:
        raise HTTPException(409, "请刷新工作台：原始回放已改为按需分片")
    st = get_state()
    key = preview_key(recording, episode.fps)
    with st.lock:
        existing = [
            job
            for job in st.jobs.list()
            if job.kind == "raw_video_preview"
            and job.params.get("episode_id") == episode_id
            and job.params.get("key") == key
        ]
        active = next((job for job in existing if job.status in {"queued", "running"}), None)
        if active is not None:
            return {"status": "preparing", "job_id": active.id, "progress": active.progress}
        latest = max(existing, key=lambda job: job.params.get("request_ns", 0), default=None)
        if latest is not None and latest.status == "failed" and not retry:
            return {"status": "failed", "error": latest.error}

        def run(ctx):
            shutdown = getattr(st, "preview_shutdown", None)
            meta = create_preview(
                recording, episode.fps, ctx.progress, cancelled=shutdown.is_set if shutdown else lambda: False
            )
            return _preview_response(episode_id, meta)

        job = st.jobs.submit(
            "raw_video_preview", run, {"episode_id": episode_id, "key": key, "request_ns": time.time_ns()}
        )
        return {"status": "preparing", "job_id": job.id, "progress": job.progress}


@router.get("/episode/{episode_id}/raw/preview/file")
def raw_preview_file(episode_id: str, camera: str, version: str):
    from linker_lerobot.web.raw_preview import preview_directory, ready_preview

    episode, _, recording = _raw_source(episode_id)
    try:
        meta = ready_preview(recording, episode.fps)
        if meta is None or meta["key"] != version:
            raise HTTPException(409, "视频预览尚未就绪或原始文件已变化")
        if camera not in meta["videos"]:
            raise HTTPException(404, "原始记录中没有该画面")
        path = preview_directory(recording, episode.fps) / meta["videos"][camera]["file"]
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Cache-Control": "private, max-age=86400, immutable", **MEDIA_HEADERS},
    )


def _segment_requests():
    from threading import Event

    from linker_lerobot.web.segment_requests import SegmentRequests

    st = get_state()
    with st.lock:
        if getattr(st, "segment_requests", None) is None:
            st.segment_requests = SegmentRequests(getattr(st, "preview_shutdown", Event()))
        return st.segment_requests


@router.get("/episode/{episode_id}/raw/position")
def raw_position(episode_id: str, index: int | None = None, at: float | None = None):
    _, _, recording = _raw_source(episode_id)
    if (index is None) == (at is None) or (
        at is not None and not (np.isfinite(at) and 0 <= at <= recording.duration)
    ):
        raise HTTPException(400, "请指定有效的时间或帧号")
    try:
        row = recording.index.record(index) if index is not None else recording.index.at_time(at)
    except IndexError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "index": row["step_id"],
        "time": (row["monotonic_ns"] - recording.index.start_ns) / 1e9,
        "source_time": (row["monotonic_ns"] - recording.index.start_ns) / 1e9,
        "action_valid": bool(row.get("action_valid")),
        "camera_validity": {
            camera: row.get("samples", {}).get(camera, {}).get("valid") for camera in recording.cameras
        },
    }


def _session_active():
    """A live control session shares this process with review encoding."""
    session = getattr(get_state(), "session", None)
    if session is None or not getattr(session, "alive", True):
        return False
    return getattr(getattr(session, "status", None), "state", None) in {
        "connecting",
        "teleop",
        "recording",
        "stopping",
        "error",
    }


@router.post("/episode/{episode_id}/raw/segments")
def raw_segment(
    episode_id: str,
    segment: Annotated[int, Query(ge=0)],
    client: Annotated[str, Query(pattern=r"^[A-Za-z0-9_-]{1,64}$")],
    generation: Annotated[int, Query(ge=0)],
    prefetch: bool = False,
):
    from mcap.exceptions import McapError

    from linker_lerobot.web.raw_preview import ready_preview
    from linker_lerobot.web.raw_segments import describe_segment, encode_segment, ready_segment

    coordinator = _segment_requests()
    try:
        with coordinator.register(client, generation, prefetch) as ticket:
            episode, _, recording = _raw_source(episode_id)
            if segment > int(recording.duration):
                raise HTTPException(400, "分片位置超出原始记录")
            complete = ready_preview(recording, episode.fps)
            meta = (
                describe_segment(recording.index, episode.fps, segment)
                if complete is not None or not recording.cameras
                else ready_segment(recording.index, episode.fps, segment)
            )
            if meta is None:
                if _session_active():
                    raise HTTPException(409, "遥操会话进行中，仅复用已缓存的画面；请先断开会话后再准备新分片")
                with coordinator.encode(ticket):
                    meta = encode_segment(
                        recording.index,
                        episode.fps,
                        segment,
                        cancelled=lambda: coordinator.cancelled(ticket) or _session_active(),
                    )
            if coordinator.cancelled(ticket):
                raise InterruptedError("播放请求已过期")
    except InterruptedError as exc:
        reason = "遥操会话进行中，已暂停新分片准备" if _session_active() else str(exc)
        raise HTTPException(409, reason) from exc
    except (OSError, ValueError, KeyError, TypeError, McapError, struct.error) as exc:
        raise HTTPException(409, f"分片读取失败：{exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(429, str(exc)) from exc
    result = {key: value for key, value in meta.items() if key != "videos"}
    result["videos"] = {
        camera: {
            "mime": value["mime"],
            **{
                kind: f"/api/review/episode/{quote(episode_id, safe='')}/raw/segments/file?{urlencode({'segment': segment, 'camera': camera, 'kind': kind, 'version': meta['key']})}"
                for kind in ("init", "media")
            },
        }
        for camera, value in meta["videos"].items()
    }
    return result


@router.post("/episode/{episode_id}/raw/segments/cancel")
def cancel_raw_segments(episode_id: str, client: Annotated[str, Query(pattern=r"^[A-Za-z0-9_-]{1,64}$")]):
    _segment_requests().cancel(client)
    return {"cancelled": True}


@router.get("/episode/{episode_id}/raw/segments/file")
def raw_segment_file(
    episode_id: str, segment: Annotated[int, Query(ge=0)], camera: str, kind: str, version: str
):
    from linker_lerobot.web.raw_segments import directory_for, ready_segment

    episode, _, recording = _raw_source(episode_id)
    if kind not in {"init", "media"} or camera not in recording.cameras:
        raise HTTPException(404, "分片文件不存在")
    try:
        meta = ready_segment(recording.index, episode.fps, segment)
        if meta is None or meta["key"] != version:
            raise HTTPException(409, "分片尚未就绪或原始文件已变化")
        path = directory_for(recording.path, episode.fps, segment) / meta["videos"][camera][kind]
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Cache-Control": "private, max-age=86400, immutable", **MEDIA_HEADERS},
    )


@router.get("/episode/{episode_id}/raw/depth")
def raw_depth(
    episode_id: str,
    camera: str,
    index: int,
    near: float = 0.1,
    far: float = 2.0,
    x: int | None = None,
    y: int | None = None,
):
    from mcap.exceptions import McapError

    from linker_lerobot.data.depth import DepthAlignment

    _validate_depth_range(near, far)
    episode, directory, recording = _raw_source(episode_id)
    if not 0 <= index < recording.frames:
        raise HTTPException(400, "帧号超出原始记录范围")
    mapping = episode.collection_metadata.get("recording", {}).get("selection", {}).get("depth_topics", {})
    if camera not in mapping:
        raise HTTPException(404, "此记录没有选中的深度画面")
    paths = [(directory / name).resolve() for name in episode.mcap_files]
    if any(not p.is_relative_to(directory) for p in paths):
        raise HTTPException(403, "深度源文件不在采集目录内")
    try:
        alignment = DepthAlignment(paths, {camera: mapping[camera]}, episode.fps)
        try:
            row = alignment.frame(recording.index.record(index)["receive_time_ns"])
        finally:
            alignment.close()
    except (OSError, ValueError, EOFError, McapError, struct.error) as exc:
        raise HTTPException(409, f"原始深度无法读取：{exc}") from exc
    return _depth_preview(row[f"observation.depth.{camera}"], row, camera, index, near, far, x, y)


@router.get("/episode/{episode_id}/summary")
def episode_summary(episode_id: str, view_id: str | None = None):
    st = get_state()
    e = st.data.episodes.get(episode_id)
    if e is None:
        raise HTTPException(404, "episode not found")
    if view_id:
        view = next((v for v in e.derived_views if v["id"] == view_id), None)
        if view is None:
            raise HTTPException(404, "derived view not found")
        e = e.model_copy(
            update={"lerobot_root": view["root"], "lerobot_episode_index": view["episode_index"]}
        )
    d = e.model_dump()
    d["dir"] = str(st.data.episodes.dir_for(episode_id))
    d["dataset_ready"] = False
    d["raw_review"] = {"available": False}
    if e.mode == "mcap":
        try:
            source, _, recording = _raw_source(episode_id)
            from linker_lerobot.web.raw_preview import ready_preview

            complete = ready_preview(recording, source.fps)
            d["raw_review"] = {
                "complete_preview": _preview_response(episode_id, complete) if complete else None,
                "available": True,
                "overview": recording.overview(source),
                "duration": recording.duration,
                "playback": "segments",
                "integrity_scope": "requested_ranges",
                "depth_cameras": list(
                    source.collection_metadata.get("recording", {})
                    .get("selection", {})
                    .get("depth_topics", {})
                ),
            }
        except HTTPException as exc:
            d["raw_review"]["reason"] = str(exc.detail)
    if e.lerobot_root and (Path(e.lerobot_root) / "meta" / "info.json").exists():
        try:
            d["dataset"] = dataset_overview(e.lerobot_root)
            d["dataset_ready"] = True
            from linker_lerobot.data.capture import load_manifest
            from linker_lerobot.data.lineage import view_descriptor

            manifest = load_manifest(Path(e.lerobot_root))
            entry = (manifest or {}).get("episodes", {}).get(str(e.lerobot_episode_index))
            d["derived_stale"] = bool(entry.get("derived_stale")) if entry else e.derived_stale
            if entry and entry.get("view_id"):
                d["derived_view"] = view_descriptor(e.lerobot_root, entry)
        except HTTPException as exc:
            if exc.status_code not in (404, 409):
                raise
            d["dataset_pending_reason"] = exc.detail
    sidecars = sorted((st.data.episodes.dir_for(episode_id) / "mcap").glob("*.json"))
    d["subtasks_sidecar"] = json.loads(sidecars[0].read_text()) if sidecars else None
    return d


@router.get("/inspection")
def inspection(root: str, episode: int = 0):
    from linker_lerobot.data.capture import load_manifest
    from linker_lerobot.web.review_data import inspect_episode

    meta, _ = _dataset_for(Path(root))
    _episode(meta, episode)
    manifest = load_manifest(Path(root))
    if not manifest or str(episode) not in manifest["episodes"]:
        return {"available": False, "reason": "此记录没有逐帧采集元数据，无法评估 RL/VLA 样本资格。"}
    try:
        return {"available": True, **inspect_episode(manifest, episode)}
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/depth")
def depth_frame(
    root: str,
    camera: str,
    index: int,
    near: float = 0.1,
    far: float = 2.0,
    x: int | None = None,
    y: int | None = None,
):
    from linker_lerobot.web.review_data import read_columns

    _validate_depth_range(near, far)
    meta, _ = _dataset_for(Path(root))
    key = f"observation.depth.{camera}"
    if key not in meta.features:
        raise HTTPException(404, "depth stream not found")
    if not 0 <= index < meta.total_frames:
        raise HTTPException(400, "frame index outside dataset")
    names = [key] + [
        f"linker.depth_{suffix}.{camera}"
        for suffix in ("valid", "age_ns", "source_stamp_ns", "receive_time_ns")
    ]
    row = read_columns(Path(root), index, names)
    depth = np.asarray(row[key], dtype=np.float32).reshape(meta.features[key]["shape"])
    return _depth_preview(depth, row, camera, index, near, far, x, y)


def _validate_depth_range(near, far):
    if not (np.isfinite(near) and np.isfinite(far) and 0 <= near < far):
        raise HTTPException(400, "depth range must be finite with 0 <= near < far")


def _depth_preview(depth, row, camera, index, near, far, x, y):
    import base64

    import cv2

    _validate_depth_range(near, far)
    mask = np.isfinite(depth) & (depth > 0)
    scaled = np.clip((np.where(mask, depth, near) - near) / (far - near) * 255, 0, 255).astype(np.uint8)
    rgb = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    rgb[~mask] = 0
    h, w = depth.shape
    if (x is None) != (y is None) or (x is not None and not (0 <= x < w and 0 <= y < h)):
        raise HTTPException(400, "pixel coordinate outside depth image")
    _, encoded = cv2.imencode(".png", rgb)

    def scalar(suffix):
        return np.asarray(row.get(f"linker.depth_{suffix}.{camera}", [-1])).reshape(-1)[0].item()

    return {
        "image": "data:image/png;base64," + base64.b64encode(encoded).decode(),
        "width": w,
        "height": h,
        "unit": "m",
        "frame_index": index,
        "valid": scalar("valid") == 1,
        "invalid_fraction": float(1 - mask.mean()),
        "min_m": float(depth[mask].min()) if mask.any() else None,
        "max_m": float(depth[mask].max()) if mask.any() else None,
        "pixel_m": float(depth[y, x]) if x is not None and mask[y, x] else None,
        "age_ms": scalar("age_ns") / 1e6 if scalar("age_ns") >= 0 else None,
        "source_stamp_ns": str(scalar("source_stamp_ns")),
        "near": near,
        "far": far,
    }


@router.get("/frame")
def frame(root: str, camera: str, index: int):
    """Single decoded frame as JPEG (fallback when the browser cannot seek the codec)."""
    import cv2

    meta, _ = _dataset_for(Path(root))
    key = camera if camera.startswith("observation.images.") else f"observation.images.{camera}"
    if key not in meta.camera_keys:
        raise HTTPException(404, "camera not found")
    if not 0 <= index < meta.total_frames:
        raise HTTPException(400, "frame index outside dataset")
    from linker_lerobot.web.review_data import read_columns

    row = read_columns(Path(root), index, ["episode_index", "timestamp", key])
    if key in meta.video_keys:
        from lerobot.datasets.video_utils import (
            VideoDecoderCache,
            decode_video_frames,
            decode_video_frames_torchcodec,
        )
        from lerobot.utils.import_utils import get_safe_default_video_backend

        episode = int(row["episode_index"])
        offset = meta.episodes[episode][f"videos/{key}/from_timestamp"]
        path = Path(root) / meta.get_video_file_path(episode, key)
        timestamps = [offset + float(row["timestamp"])]
        backend = get_safe_default_video_backend()
        if backend == "torchcodec":
            cache = VideoDecoderCache()
            try:
                value = decode_video_frames_torchcodec(path, timestamps, 1 / meta.fps, decoder_cache=cache)[0]
            finally:
                cache.clear()
        else:
            value = decode_video_frames(path, timestamps, 1 / meta.fps, backend=backend)[0]
        img = (value.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    else:
        from io import BytesIO

        from PIL import Image

        value = row[key]
        with Image.open(
            BytesIO(value["bytes"]) if value.get("bytes") else Path(root) / value["path"]
        ) as image:
            img = np.asarray(image.convert("RGB"))
    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise HTTPException(500, "encode failed")
    return Response(buf.tobytes(), media_type="image/jpeg", headers=dict(MEDIA_HEADERS))
