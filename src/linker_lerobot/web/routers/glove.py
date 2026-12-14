"""Linker ETG glove input for the custom-primitive editor.

Read-only, like the Pico input preview: this router only exposes the glove's
retargeted O6 joints so the pose editor can fill a keyframe (and, if the operator
also enabled 实时跟随, forward them through the existing live-edit endpoint).
It never drives the robot itself.

The glove is opened on demand. Data collection, teleoperation and slider-based
authoring work exactly as before when no glove is attached.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

# Resolved through the module (not a bound name) so the singleton can be swapped
# in tests without the router keeping a stale reference.
from linker_lerobot.glove import service as glove_service
from linker_lerobot.glove.paths import GloveUnavailable
from linker_lerobot.glove.service import STALE_S
from linker_lerobot.web.origin import websocket_origin_allowed


def service():
    return glove_service.service()


router = APIRouter(prefix="/api/devices/glove", tags=["glove"])
Side = Literal["left", "right"]
HAND_MODEL = "o6"


class OpenRequest(BaseModel):
    sides: list[Side] = Field(default_factory=lambda: ["left", "right"])


def _require_model(hand_model: str) -> None:
    if hand_model != HAND_MODEL:
        raise HTTPException(
            400,
            f"手套重定向只支持 O6（当前手型 {hand_model}）。本项目目前只集成了 O6 的重定向库。",
        )


@router.get("/status")
def status() -> dict:
    """One-shot snapshot; never opens the device."""
    payload = service().status()
    payload["hand_model"] = HAND_MODEL
    return payload


@router.post("/open")
async def open_glove(
    body: OpenRequest | None = None,
    hand_model: str = Query(HAND_MODEL),
) -> dict:
    _require_model(hand_model)
    sides = (body or OpenRequest()).sides or ["left", "right"]
    try:
        # Opening probes serial ports (~5.6 s each when a port does not answer) and
        # blocks on the vendor runtime; keep that off the event loop.
        await asyncio.to_thread(service().open, sides)
    except GloveUnavailable as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return service().status()


@router.post("/close")
async def close_glove(side: Side | None = Query(None)) -> dict:
    """Release one side (default: all). Fixing the side keeps two editors apart."""
    sides = [side] if side else None
    await asyncio.to_thread(service().close, sides)
    return service().status()


def payload(side: str, hand_model: str = HAND_MODEL) -> dict:
    """One tick of the input preview; shared with the discovery endpoint."""
    _require_model(hand_model)
    status = service().status()
    side_status = status["sides"].get(side, {})
    sample = service().snapshot(side)
    base = {
        "side": side,
        "fresh": sample is not None,
        "opened": status["opened"],
        "available": status["available"],
        "connected": bool(side_status.get("connected")),
        "hz": side_status.get("hz", 0.0),
        "fault": side_status.get("fault", ""),
        "error": side_status.get("error", ""),
        "low_confidence": bool(side_status.get("low_confidence")),
        "calibrated": bool(side_status.get("calibrated")),
        "stale_timeout_s": STALE_S,
    }
    if sample is None:
        base["joints"] = {}
        base["clamped"] = False
        base["age_s"] = None
        base["confidence"] = None
        base["seq"] = None
        return base
    from linker_lerobot.robots.hand import joint_tables

    names = joint_tables.joint_names(HAND_MODEL, side)
    base["joints"] = {name: float(value) for name, value in zip(names, sample["positions"], strict=True)}
    base["clamped"] = sample["clamped"]
    base["age_s"] = round(sample["age_s"], 3)
    base["confidence"] = sample["confidence"]
    base["seq"] = sample["seq"]
    return base


@router.websocket("/input/ws")
async def input_ws(
    websocket: WebSocket,
    side: Side = "right",
    hand_model: str = Query(HAND_MODEL),
    interval_s: float = Query(0.05, gt=0.01, le=1.0),
):
    if not websocket_origin_allowed(websocket):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        _require_model(hand_model)
        # The editor only subscribes after it opened the channel, but opening here
        # keeps the preview usable on its own and is idempotent.
        import contextlib

        # Reported in the payload; the socket stays open so the UI can show why.
        with contextlib.suppress(GloveUnavailable, ValueError):
            service().open([side])
        while True:
            await websocket.send_json(await asyncio.to_thread(payload, side, hand_model))
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=interval_s)
                return
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        return
    except Exception as exc:  # noqa: BLE001 - surface the reason instead of a bare close
        from contextlib import suppress

        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.send_json({"fresh": False, "fault": str(exc), "joints": {}})
            await websocket.close()


@router.get("/discover")
async def discover() -> dict:
    """Port scan without streaming; used by the Setup page badge."""
    from linker_lerobot.glove import sdk

    try:
        found = await asyncio.to_thread(sdk.discover)
    except GloveUnavailable as exc:
        return {"available": False, "sides": {}, "error": str(exc)}
    return {"available": bool(found), "sides": found, "error": ""}
