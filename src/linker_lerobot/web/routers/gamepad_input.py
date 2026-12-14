"""Exclusive, read-only gamepad input test; SDL stays outside the web process."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import suppress

from anyio import CancelScope
from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from linker_lerobot.web.deps import get_state
from linker_lerobot.web.origin import websocket_origin_allowed

router = APIRouter(prefix="/api/devices", tags=["devices"])
HEARTBEAT_TIMEOUT = 4.0
SAMPLE_TIMEOUT = 10.0


def _claim_test(st, owner) -> str | None:
    """Take exclusive ownership of the gamepad test, or explain why not."""
    with st.lock:
        if st.session is not None and st.session.alive:
            return "请先停止当前会话，再进行手柄输入测试"
        if st.gamepad_input_owner is not None:
            return "另一个页面正在测试手柄，请先停止该测试"
        st.gamepad_input_owner = owner
        return None


async def spawn_probe(index):
    env = {
        **os.environ,
        "PYGAME_HIDE_SUPPORT_PROMPT": "1",
        "SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS": "1",
        "SDL_VIDEODRIVER": "dummy",
        "SDL_AUDIODRIVER": "dummy",
    }
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        "-m",
        "linker_lerobot.teleoperators.gamepad_probe",
        str(index),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
    )


async def close_probe(process):
    if process.returncode is not None:
        return
    try:
        process.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=2)
    except asyncio.TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()


@router.websocket("/gamepad-input/ws")
async def gamepad_input(websocket: WebSocket, joystick_index: int = Query(default=0, ge=0, le=63)):
    if not websocket_origin_allowed(websocket):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    st = get_state()
    owner = object()
    # Claiming the test is a check-then-set against start_session, so it needs the
    # lock — but never on the event loop: request handlers hold st.lock while they
    # touch the session, and waiting for them here would freeze every connection.
    problem = await asyncio.to_thread(_claim_test, st, owner)
    if problem:
        await websocket.send_json({"kind": "error", "message": problem})
        await websocket.close(code=1008)
        return
    process = None
    tasks = []
    try:
        with CancelScope(shield=True):
            process = await spawn_probe(joystick_index)

        async def samples():
            while True:
                line = await asyncio.wait_for(process.stdout.readline(), SAMPLE_TIMEOUT)
                if not line:
                    raise RuntimeError("手柄输入读取已结束，请重新开始测试")
                sample = json.loads(line)
                await websocket.send_json(sample)
                if sample.get("kind") == "error":
                    return

        async def heartbeat():
            while True:
                message = await asyncio.wait_for(websocket.receive_json(), HEARTBEAT_TIMEOUT)
                if not isinstance(message, dict):
                    raise ValueError("无效的输入测试消息")
                if message.get("kind") == "stop":
                    return

        tasks = [asyncio.create_task(samples()), asyncio.create_task(heartbeat())]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except WebSocketDisconnect:
        pass
    except asyncio.TimeoutError:
        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.send_json(
                {"kind": "error", "message": "输入测试连接超时，已停止读取；请重新开始测试"}
            )
    except (OSError, RuntimeError, ValueError) as exc:
        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.send_json({"kind": "error", "message": str(exc)})
    finally:
        # ASGI cancels a disconnecting connection's scope. Keep ownership until
        # the child has actually exited, including when wait() is interrupted.
        with CancelScope(shield=True):
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                if process is not None:
                    await close_probe(process)
            finally:
                # Releasing is a single guarded attribute write, so it needs no lock.
                if st.gamepad_input_owner is owner:
                    st.gamepad_input_owner = None
                with suppress(WebSocketDisconnect, RuntimeError):
                    await websocket.close()
