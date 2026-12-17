"""Operator endpoint used by the SimService teleop_remote.v1 Pico client."""

from __future__ import annotations

import asyncio
import time
from urllib.parse import urlsplit

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


async def _check_origin(socket):
    origin = socket.headers.get("origin")
    if origin is None:
        return True  # Native clients do not send an Origin header.
    try:
        source = urlsplit(origin)
        if source.scheme in {"http", "https"} and source.netloc.lower() == socket.headers.get("host", "").lower():
            return True
    except ValueError:
        pass
    await socket.close(1008, "Pico origin does not match workbench")
    return False


@router.websocket("/api/sim/xr/{session_id}/view")
async def headset_view(socket: WebSocket, session_id: str):
    """One head pose yields one JPEG containing both eyes from the bound live world."""
    import json

    from fastapi import HTTPException

    from linker_lerobot.sim_workbench.preview import XR_EYE_SIZES, jpeg
    from linker_lerobot.web.routers.session import _station_scene

    if not await _check_origin(socket):
        return
    await socket.accept()
    try:
        session = _station_scene(session_id)
        world = session.robot.simulation
        next_frame = 0.0
        while True:
            event = await asyncio.wait_for(socket.receive(), timeout=30)
            if event["type"] == "websocket.disconnect":
                return
            payload = event.get("text")
            if not payload or len(payload) > 8192:
                raise ValueError("Expected two WebXR eye views")
            request = json.loads(payload)
            if not isinstance(request, dict) or not isinstance(request.get("views"), list):
                raise ValueError("Expected WebXR views")
            # Clients built before the selector requested a 640 px square per eye.
            size = request.get("eyeSize", 640)
            if type(size) is not int or size not in XR_EYE_SIZES:
                await socket.close(1008, "Unsupported Pico eye resolution")
                return
            await asyncio.sleep(max(0.0, next_frame - time.monotonic()))
            next_frame = time.monotonic() + 1 / 30
            if _station_scene(session_id) is not session:
                raise ValueError("Simulation session ended")
            pixels = await asyncio.to_thread(world.render_xr, request["views"], size, size)
            encoded = await asyncio.to_thread(jpeg, pixels, quality=90)
            if _station_scene(session_id) is not session:
                raise ValueError("Simulation session ended")
            await socket.send_bytes(encoded)
    except WebSocketDisconnect:
        return
    except (ValueError, TypeError, HTTPException, TimeoutError, RecursionError):
        await socket.close(1008, "Invalid eye views, timeout or expired simulation session")
    except RuntimeError:
        await socket.close(1011, "Simulation renderer unavailable")


@router.websocket("/api/sim/pico/operator/{session_id}")
async def operator(socket: WebSocket, session_id: str):
    # Import only for simulation clients. Other workbench modes do not require protobuf.
    from google.protobuf.message import DecodeError

    from linker_lerobot.pico.sim_remote import SimPicoMonitor
    from linker_lerobot.pico.teleop_remote import envelope, teleop_remote_pb2 as pb

    if not await _check_origin(socket):
        return

    monitor = SimPicoMonitor.lookup(session_id)
    await socket.accept()
    if monitor is None:
        await socket.close(1008, "Simulation session ended")
        return

    async def read():
        event = await socket.receive()
        if event["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(event["code"])
        wire = event.get("bytes")
        if not wire or len(wire) > 1024 * 1024:
            raise ValueError("Expected binary teleop_remote.v1 frame")
        message = envelope.parse_envelope(wire)
        if message.v != 1 or message.role != pb.OPERATOR or message.session_id != session_id:
            raise ValueError("Incorrect Pico operator or session")
        return message

    def reply():
        return pb.Envelope(v=1, role=pb.ROBOT, session_id=session_id, ts=time.time())

    async def send(message):
        await socket.send_bytes(message.SerializeToString())

    try:
        first = await asyncio.wait_for(read(), timeout=5)
        if first.WhichOneof("body") != "hello":
            raise ValueError("Expected operator hello")
        if not monitor.attach(socket):
            error = reply()
            error.error.code = "role_conflict"
            error.error.message = "Operator already connected"
            await send(error)
            raise ValueError(error.error.message)
        ack = reply()
        ack.hello_ack.paired = True
        await send(ack)
        status = reply()
        status.peer_status.connected = True
        status.peer_status.peer_role = pb.ROBOT
        await send(status)
        started = time.monotonic()
        next_telemetry = started + 1
        while monitor.owns(socket):
            if time.monotonic() >= next_telemetry:
                telemetry = reply()
                telemetry.data.telemetry.connected = True
                telemetry.data.telemetry.bridge_uptime_s = time.monotonic() - started
                await send(telemetry)
                next_telemetry = time.monotonic() + 1
            try:
                message = await asyncio.wait_for(
                    read(), timeout=max(0.001, next_telemetry - time.monotonic())
                )
            except TimeoutError:
                continue
            body = message.WhichOneof("body")
            if body == "data":
                data = message.data
                kind = data.WhichOneof("payload")
                if kind not in {"pico", None}:
                    raise ValueError("This simulation teleoperator expects Pico tracking")
                stamp_ms = envelope.control_timestamp_ms(data)
                monitor.receive(socket, data.pico if kind else None, stamp_ms)
                if stamp_ms > 0:
                    await send(envelope.make_control_status(session_id, pb.ROBOT, stamp_ms))
            elif body == "ping":
                await send(envelope.make_pong(session_id, pb.ROBOT, message.ping.ping_id, message.ts))
            elif body == "bye":
                break
            elif body != "pong":
                raise ValueError("Unexpected operator message")
        monitor.detach(socket)
        status.peer_status.connected = False
        await send(status)
        await socket.close()
    except WebSocketDisconnect:
        pass
    except (DecodeError, ValueError, TimeoutError) as error:
        monitor.detach(socket)
        await socket.close(1008, str(error)[:120] or "Invalid Pico session")
    finally:
        monitor.detach(socket)
