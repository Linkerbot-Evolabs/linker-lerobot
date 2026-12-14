from __future__ import annotations

from fastapi import APIRouter, HTTPException
from filelock import Timeout

from linker_lerobot.data import Subtask, Task, utcnow
from linker_lerobot.data.collections import (
    check_collection,
    collection_episodes,
    collection_summary,
    configure_collection,
    task_lock,
)
from linker_lerobot.web.deps import get_state
from linker_lerobot.web.schemas import CollectionGenerate, CollectionSettings, TaskCreate

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


def _subtasks(names: list[str]) -> list[Subtask]:
    return [Subtask(index=i, name=n, prompt=n) for i, n in enumerate(names)]


@router.get("")
def list_tasks():
    return [
        t.model_dump()
        for t in sorted(get_state().data.tasks.list(), key=lambda t: t.created_at, reverse=True)
    ]


@router.post("", status_code=201)
def create_task(body: TaskCreate):
    st = get_state()
    task = Task(
        id=st.data.new_task_id(),
        name=body.name,
        description=body.description or body.name,
        subtasks=_subtasks(body.subtasks),
        robot_preset=body.robot_preset,
        scene=body.scene,
        tags=body.tags,
    )
    try:
        if body.storage_dir:
            task = configure_collection(st.data, task, body.storage_dir, body.target_episodes)
        else:
            st.data.tasks.upsert(task)
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return task.model_dump()


@router.get("/{task_id}")
def get_task(task_id: str):
    t = get_state().data.tasks.get(task_id)
    if t is None:
        raise HTTPException(404, "task not found")
    return t.model_dump()


@router.put("/{task_id}")
def update_task(task_id: str, body: TaskCreate):
    st = get_state()
    try:
        with task_lock(st.data, task_id):
            t = st.data.tasks.get(task_id)
            if t is None:
                raise HTTPException(404, "task not found")
            t.name, t.description, t.subtasks = (
                body.name,
                body.description or body.name,
                _subtasks(body.subtasks),
            )
            t.robot_preset, t.scene, t.tags, t.updated_at = body.robot_preset, body.scene, body.tags, utcnow()
            if body.storage_dir:
                t = configure_collection(st.data, t, body.storage_dir, body.target_episodes)
            else:
                st.data.tasks.upsert(t)
    except Timeout as exc:
        raise HTTPException(409, "任务正在录制或生成训练集，暂时不能修改") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return t.model_dump()


@router.delete("/{task_id}", status_code=204)
def delete_task(task_id: str):
    st = get_state()
    try:
        with task_lock(st.data, task_id):
            t = st.data.tasks.get(task_id)
            if t is None:
                raise HTTPException(404, "task not found")
            if t.storage_dir and collection_episodes(st.data, t):
                raise HTTPException(409, "该任务仍有采集数据，不能删除任务索引")
            st.data.tasks.delete(task_id)
    except Timeout as exc:
        raise HTTPException(409, "任务正在使用") from exc


@router.get("/{task_id}/collection")
def get_collection(task_id: str):
    st = get_state()
    task = st.data.tasks.get(task_id)
    if task is None:
        raise HTTPException(404, "task not found")
    result = collection_summary(st.data, task)
    result["jobs"] = [
        j.to_dict()
        for j in st.jobs.list()
        if j.kind == "generate_collection" and j.params.get("task_id") == task_id
    ]
    return result


@router.put("/{task_id}/collection")
def set_collection(task_id: str, body: CollectionSettings):
    st = get_state()
    try:
        with task_lock(st.data, task_id):
            task = st.data.tasks.get(task_id)
            if task is None:
                raise HTTPException(404, "task not found")
            if any(
                e.task_id == task_id and e.save_status in {"recording", "saving"}
                for e in st.data.episodes.iter()
            ):
                raise HTTPException(409, "请先结束当前录制并等待保存完成")
            task = configure_collection(st.data, task, body.storage_dir, body.target_episodes)
    except Timeout as exc:
        raise HTTPException(409, "任务正在录制或生成训练集，请稍后修改") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return task.model_dump()


@router.post("/{task_id}/collection/generate", status_code=202)
def generate_task(task_id: str, body: CollectionGenerate):
    from datetime import datetime

    from linker_lerobot.convert.task_collection import prepare_training_sources
    from linker_lerobot.runtime_resources import compute_lease

    with compute_lease("collection preflight"):
        st = get_state()
        lease = task_lock(st.data, task_id)
        try:
            lease.acquire()
        except Timeout as exc:
            raise HTTPException(409, "此任务正在录制或生成训练集，请等待完成") from exc
        try:
            task = st.data.tasks.get(task_id)
            if task is None:
                raise HTTPException(404, "task not found")
            root = check_collection(st.data, task)
            eps = collection_episodes(st.data, task)
            if any(e.save_status in {"recording", "saving"} for e in eps):
                raise HTTPException(409, "请结束录制并等待保存完成")
            eligible = [
                e for e in eps if e.save_status == "saved" and e.valid is True and e.outcome == "success"
            ]
            if not eligible:
                raise HTTPException(409, "没有已保存且标记有效成功的示教")
            _, camera_names, _ = prepare_training_sources(st.data, eligible, body.camera_names)

            def run(ctx):
                from linker_lerobot.convert.task_collection import generate_collection

                out = root / "datasets" / f"lerobot_{datetime.now():%Y%m%d_%H%M%S}_{ctx.job.id}"
                return generate_collection(
                    st.data,
                    task_id,
                    out,
                    image_size=body.image_size,
                    camera_names=camera_names,
                    video_encoder=body.video_encoder,
                    ctx=ctx,
                    lease=lease,
                )

            params = {"task_id": task_id, **body.model_dump(), "camera_names": camera_names}
            return st.jobs.submit("generate_collection", run, params, cleanup=lease.release).to_dict()
        except BaseException as exc:
            lease.release()
            if isinstance(exc, (OSError, ValueError)):
                raise HTTPException(400, str(exc)) from exc
            raise
