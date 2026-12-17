"""Serve the optional MuJoCo scene tools under the station's origin and lifecycle."""

import asyncio
import os
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

PREFIX = "/simulation-tools"


def _connected_assets():
    from linker_lerobot.web.deps import get_state

    world = getattr(getattr(get_state().session, "robot", None), "simulation", None)
    if world is not None:
        return (
            Path(world.config.urdf_path).expanduser().resolve(),
            Path(world.config.workcell).expanduser().resolve() if world.config.workcell else None,
        )
    return None


def _station_snapshot(default_scene):
    from linker_lerobot.web.deps import get_state

    active = get_state().session
    world = getattr(getattr(active, "robot", None), "simulation", None)
    robot = getattr(world, "robot", None)
    if robot is None or active.status.state not in {"teleop", "recording"}:
        return {"scene": default_scene, "connected": False, "object_positions": {}, "joints": []}
    observed = active.status.last_observation
    joints = [
        {"name": name, "value": observed[name], "min": low, "max": high}
        for name, (low, high) in robot.action_limits.items()
        if name in observed
    ]
    return {
        "scene": world.config.scene,
        "connected": True,
        "recording": active.status.state == "recording",
        "motion": world.demo_active,
        "object_positions": world.object_positions,
        "joints": joints,
    }


def add_simulation_tools(app: FastAPI):
    # Real hardware stations can start without the optional simulator dependencies.
    stack = None
    client = None
    address = None
    lock = asyncio.Lock()
    assets = None

    async def start():
        nonlocal stack, client, address, assets
        async with lock:
            if stack is not None:
                return
            from aiohttp import ClientSession, ClientTimeout, web

            from linker_lerobot.sim_workbench.config import WorkbenchConfig
            from linker_lerobot.sim_workbench.server import create_app, lock_workbench_roots

            default = Path(__file__).resolve().parents[3] / "configs/simulation/dual_o6_durian_in_box.toml"
            cfg = WorkbenchConfig.read(Path(os.environ.get("LINKER_SIM_CONFIG", default)))
            assets = _connected_assets() or (cfg.urdf, cfg.workcell)
            cfg = replace(cfg, urdf=assets[0], workcell=assets[1])
            async with AsyncExitStack() as pending:
                pending.enter_context(lock_workbench_roots(cfg))
                workbench = create_app(
                    cfg, public_prefix=PREFIX, station_snapshot=lambda: _station_snapshot(cfg.scene)
                )
                runner = web.AppRunner(workbench, access_log=None)
                await runner.setup()
                pending.push_async_callback(runner.cleanup)
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                address = f"http://127.0.0.1:{runner.addresses[0][1]}"
                client = await pending.enter_async_context(
                    ClientSession(auto_decompress=False, timeout=ClientTimeout(total=None, sock_connect=10))
                )
                stack = pending.pop_all()

    @app.api_route(PREFIX + "/{path:path}", methods=["GET", "HEAD", "POST"], include_in_schema=False)
    async def simulation(request: Request, path: str):
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and origin != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Cross-origin command")
        try:
            await start()
            if path.startswith("api/placement/") or (path == "api/jobs" and request.method == "POST"):
                active = _connected_assets()
                if active and active != assets:
                    raise ValueError("仿真资产已切换。请重启工作台并连接新预设后再打开模型评测。")
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(503, f"仿真工具启动失败：{exc}") from exc
        headers = {
            key: value
            for key, value in request.headers.items()
            if key in {"range", "if-range", "if-none-match", "if-modified-since", "content-type"}
        }
        # All requests stay on the private runner, including media byte ranges.
        upstream = await client.request(
            request.method,
            address + request.scope["raw_path"].decode("ascii")[len(PREFIX) :],
            params=request.query_params.multi_items(),
            headers=headers,
            data=request.stream() if request.method == "POST" else None,
            allow_redirects=False,
        )
        response_headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() not in {"connection", "transfer-encoding", "keep-alive", "date", "server"}
        }
        return StreamingResponse(
            upstream.content.iter_chunked(128 * 1024),
            status_code=upstream.status,
            headers=response_headers,
            background=BackgroundTask(upstream.release),
        )

    @app.on_event("shutdown")
    async def close_simulation():
        if stack is not None:
            await stack.aclose()
