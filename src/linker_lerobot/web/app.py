"""FastAPI application factory for the linker_lerobot workbench."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from linker_lerobot import __version__
from linker_lerobot.realtime import memory_locked_kib, permissions, threads
from linker_lerobot.runtime_resources import ResourceBusy, resources
from linker_lerobot.web.deps import get_state, init_state
from linker_lerobot.web.origin import DEV_ORIGINS, origin_allowed

logger = logging.getLogger(__name__)
STATIC_DIR = Path(os.environ.get("LINKER_WEB_STATIC_DIR", str(Path(__file__).parent / "static")))

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _allowed_hosts() -> list[str]:
    configured = os.environ.get("LINKER_WEB_ALLOWED_HOSTS")
    if configured:
        return [host.strip() for host in configured.split(",") if host.strip()]
    # testserver is used by Starlette's TestClient; it is not a resolvable public host.
    return [*LOOPBACK_HOSTS, "testserver"]


class OriginGuardMiddleware(BaseHTTPMiddleware):
    """Reject browser cross-site state changes while keeping local CLI tools usable."""

    async def dispatch(self, request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin:
                if not origin_allowed(origin, request.headers.get("host")):
                    return JSONResponse({"detail": "cross-origin request rejected"}, status_code=403)
            elif request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "cross-site request rejected"}, status_code=403)
        return await call_next(request)


def _static_candidate(full_path: str) -> Path | None:
    """Return a file only when it resolves inside the built SPA directory."""
    root = STATIC_DIR.resolve()
    candidate = (root / full_path).resolve()
    if full_path and candidate.is_relative_to(root) and candidate.is_file():
        return candidate
    return None


def create_app(data_root: Path | None = None, mock: bool | None = None, cors_dev: bool = True) -> FastAPI:
    init_state(data_root, mock)
    monitor = None
    app = FastAPI(title="linker_lerobot workbench", version=__version__)
    if cors_dev:  # Vite dev server on :5173 talks to :8899
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(DEV_ORIGINS),
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts())
    app.add_middleware(OriginGuardMiddleware)

    from linker_lerobot.web.routers import (
        devices,
        episodes,
        gamepad_input,
        gestures,
        glove,
        jobs,
        pico,
        process,
        review,
        session,
        sim_pico,
        tasks,
    )

    for r in (
        devices,
        episodes,
        gamepad_input,
        gestures,
        glove,
        jobs,
        process,
        pico,
        review,
        session,
        sim_pico,
        tasks,
    ):
        app.include_router(r.router)

    from linker_lerobot.web.simulation import add_simulation_tools

    add_simulation_tools(app)

    @app.exception_handler(ResourceBusy)
    async def resource_busy(request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.get("/api/runtime/resources")
    def runtime_status():
        status = resources().status()
        status["realtime"] = permissions()
        status["validation"] = monitor.snapshot() if monitor else {}
        for holder in status["holders"]:
            if holder.get("kind") == "driver":
                holder["threads"] = threads(holder["pid"])
                holder["memory_locked_kib"] = memory_locked_kib(holder["pid"])
        return status

    @app.get("/api/status")
    def status():
        st = get_state()
        return {
            "version": __version__,
            "mock": st.mock,
            "data_root": str(st.data.root),
            "session": st.session.snapshot() if st.session is not None else {"state": "idle"},
            "jobs_running": sum(1 for j in st.jobs.list() if j.status == "running"),
        }

    @app.on_event("startup")
    async def _startup():
        nonlocal monitor
        if not get_state().mock:
            try:
                from linker_lerobot.web.validation_monitor import ValidationMonitor

                monitor = ValidationMonitor()
            except (ImportError, RuntimeError):
                logger.exception("Native validation diagnostics unavailable")
        # Runs in the loop's own thread, which is where faulthandler has to be armed.
        from linker_lerobot.web import watchdog

        watchdog.note_serving()
        watchdog.watchdog_from_env(asyncio.get_running_loop(), get_state().data.root)

    @app.on_event("shutdown")
    def _shutdown():
        st = get_state()
        st.preview_shutdown.set()
        if monitor is not None:
            monitor.close()
        if st.session is not None:
            st.session.stop()
        if st.pico is not None:
            st.pico.close()
        if st.glove is not None:
            st.glove.close()
        if st.mock_camera is not None:
            st.mock_camera.stop()

    @app.get("/api/{api_path:path}", include_in_schema=False)
    def unknown_api(api_path: str):
        # A missing API must not fall through to index.html with HTTP 200.
        return JSONResponse(status_code=404, content={"detail": f"API endpoint not found: /api/{api_path}"})

    if (STATIC_DIR / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            candidate = _static_candidate(full_path)
            if candidate is not None:
                return FileResponse(candidate)
            return FileResponse(STATIC_DIR / "index.html")
    else:

        @app.get("/", include_in_schema=False)
        def no_ui():
            return JSONResponse(
                {
                    "message": "UI not built. Run `cd web && npm ci && npm run build`, or use the Vite dev server (npm run dev). API docs at /docs."
                }
            )

    return app
