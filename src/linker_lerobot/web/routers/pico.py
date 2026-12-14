"""Read-only Pico diagnostics and explicit bridge process management."""

from __future__ import annotations

import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, model_validator

from linker_lerobot.pico.bridge import PicoBridgeProcess
from linker_lerobot.pico.input_monitor import PicoInputMonitor
from linker_lerobot.teleoperators.pico.mapping import mapping_catalog
from linker_lerobot.web.deps import get_state
from linker_lerobot.web.origin import websocket_origin_allowed

router = APIRouter(prefix="/api/devices/pico", tags=["pico"])
TOPIC_PATTERN = r"^(?:/[A-Za-z_][A-Za-z0-9_]*)+$"


class BridgeRequest(BaseModel):
    state_topic: str = Field(default="/pico/state", pattern=TOPIC_PATTERN)
    diagnostics_topic: str = Field(default="/pico/input_status", pattern=TOPIC_PATTERN)
    tcp_port: int = Field(default=63901, ge=1, le=65535)
    grpc_port: int = Field(default=60061, ge=1, le=65535)
    udp_port: int = Field(default=29888, ge=1, le=65535)

    @model_validator(mode="after")
    def distinct_tcp_ports(self):
        if self.tcp_port == self.grpc_port:
            raise ValueError("TCP and gRPC ports must differ")
        if self.state_topic == self.diagnostics_topic:
            raise ValueError("State and diagnostic topics must differ")
        return self


class PicoService:
    def __init__(self):
        self.monitors = {}
        self.bridge = PicoBridgeProcess()
        self.bridge_config = None

    def monitor(self, state_topic, diagnostics_topic):
        key = (state_topic, diagnostics_topic)
        if key not in self.monitors:
            # REST snapshots retain a small discovery cache. Session and websocket
            # readers own separate leases, so evicting a REST lease cannot stop them.
            if len(self.monitors) >= 4:
                self.monitors.pop(next(iter(self.monitors))).release()
            self.monitors[key] = PicoInputMonitor.acquire(*key)
        return self.monitors[key]

    def close(self):
        self.bridge.stop()
        for monitor in self.monitors.values():
            monitor.release()
        self.monitors.clear()


def service():
    st = get_state()
    with st.lock:
        if st.pico is None:
            st.pico = PicoService()
        return st.pico


def input_payload(monitor, sides, stale_timeout_s: float) -> dict:
    """Snapshot for the input websocket.

    Both calls block: ``monitor.snapshot`` reads the ROS/DDS monitor and
    ``service`` takes ``st.lock``, which request handlers hold while they read the
    bridge.  Websocket handlers therefore run this in a worker thread — the event
    loop must never wait on either, or the whole server stops answering.
    """
    snapshot = monitor.snapshot(sides, stale_timeout_s=stale_timeout_s, require_diagnostics=True)
    current = service()
    return {**snapshot, "dependencies_ready": True, "process": current.bridge.snapshot()}


@router.get("/status")
def status(
    state_topic: str = Query("/pico/state", pattern=TOPIC_PATTERN),
    diagnostics_topic: str = Query("/pico/input_status", pattern=TOPIC_PATTERN),
    side: Literal["left", "right", "both"] = "both",
    stale_timeout_s: Annotated[float, Query(gt=0, allow_inf_nan=False)] = 0.5,
):
    st = get_state()
    try:
        with st.lock:
            current = service()
            monitor = current.monitor(state_topic, diagnostics_topic)
            snapshot = monitor.snapshot(
                ("left", "right") if side == "both" else (side,),
                stale_timeout_s=stale_timeout_s,
                require_diagnostics=True,
            )
            return {**snapshot, "dependencies_ready": True, "process": current.bridge.snapshot()}
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        return {
            "fresh": False,
            "bridge_running": False,
            "dependencies_ready": False,
            "fault": str(exc),
            "controllers": {},
            "tracking_validity": "unknown",
        }


@router.post("/bridge/start")
def start_bridge(body: BridgeRequest):
    st = get_state()
    with st.lock:
        if st.session is not None and st.session.alive:
            raise HTTPException(409, "请先停止 Session，再修改接收服务")
        current = service()
        try:
            if current.bridge.owned and current.bridge_config != body.model_dump():
                raise ValueError("接收服务正在使用其他参数，请先停止接收")
            monitor = current.monitor(body.state_topic, body.diagnostics_topic)
            current.bridge.start(
                monitor,
                tcp_port=body.tcp_port,
                grpc_port=body.grpc_port,
                udp_port=body.udp_port,
                log_path=st.data.root / "logs" / "pico-bridge.log",
            )
            current.bridge_config = body.model_dump()
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return status(body.state_topic, body.diagnostics_topic, stale_timeout_s=0.5)


@router.post("/bridge/stop")
def stop_bridge():
    st = get_state()
    with st.lock:
        if st.session is not None and st.session.alive:
            raise HTTPException(409, "Session 使用期间不能停止 Pico 接收")
        current = service()
        owned = current.bridge.owned
        current.bridge.stop()
        return {"stopped": owned, "message": "接收已停止" if owned else "没有本工作台拥有的接收进程"}


@router.get("/bridge/log")
def bridge_log():
    return {"log": service().bridge.log_tail()}


@router.get("/mapping")
def mapping():
    return mapping_catalog()


@router.websocket("/input/ws")
async def input_ws(
    websocket: WebSocket,
    state_topic: str = Query("/pico/state", pattern=TOPIC_PATTERN),
    diagnostics_topic: str = Query("/pico/input_status", pattern=TOPIC_PATTERN),
    side: Literal["left", "right", "both"] = "both",
    stale_timeout_s: Annotated[float, Query(gt=0, allow_inf_nan=False)] = 0.5,
):
    if not websocket_origin_allowed(websocket):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    monitor = None
    try:
        monitor = PicoInputMonitor.acquire(state_topic, diagnostics_topic)
        sides = ("left", "right") if side == "both" else (side,)
        while True:
            await websocket.send_json(await asyncio.to_thread(input_payload, monitor, sides, stale_timeout_s))
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=0.1)
                return
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        return
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        from contextlib import suppress

        with suppress(WebSocketDisconnect, RuntimeError):
            await websocket.send_json(
                {
                    "fresh": False,
                    "bridge_running": False,
                    "dependencies_ready": False,
                    "fault": str(exc),
                    "controllers": {},
                    "tracking_validity": "unknown",
                }
            )
            await websocket.close()
    finally:
        if monitor is not None:
            monitor.release()
