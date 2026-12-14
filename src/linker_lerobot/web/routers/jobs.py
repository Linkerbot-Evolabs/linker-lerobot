from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from linker_lerobot.web.deps import get_state
from linker_lerobot.web.origin import websocket_origin_allowed

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.get("")
def list_jobs():
    return [j.to_dict() for j in get_state().jobs.list()]


@router.get("/{job_id}")
def get_job(job_id: str):
    j = get_state().jobs.get(job_id)
    if j is None:
        raise HTTPException(404, "job not found")
    return j.to_dict()


@router.get("/{job_id}/log")
def get_job_log(job_id: str, tail: int | None = None):
    if get_state().jobs.get(job_id) is None:
        raise HTTPException(404, "job not found")
    return {"log": get_state().jobs.read_log(job_id, tail)}


@router.websocket("/{job_id}/ws")
async def job_ws(ws: WebSocket, job_id: str):
    if not websocket_origin_allowed(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    st = get_state()
    sent = 0
    try:
        while True:
            j = st.jobs.get(job_id)
            if j is None:
                await ws.send_json({"error": "job not found"})
                break
            log = st.jobs.read_log(job_id)
            if len(log) > sent:
                await ws.send_json({"job": j.to_dict(), "log": log[sent:]})
                sent = len(log)
            else:
                await ws.send_json({"job": j.to_dict()})
            if j.status in ("done", "failed", "cancelled"):
                break
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return
