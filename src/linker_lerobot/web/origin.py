"""Shared Origin and cross-origin response policy for the local web API."""

from __future__ import annotations

from starlette.websockets import WebSocket

DEV_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")
MEDIA_HEADERS = {"Cross-Origin-Resource-Policy": "same-origin"}


def origin_allowed(origin: str | None, host: str | None) -> bool:
    """Return whether a browser Origin matches this host or the Vite dev server.

    A missing Origin is accepted for local command-line clients. Browser
    requests always carry Origin; HTTP state changes additionally require the
    ``Sec-Fetch-Site`` check in :class:`OriginGuardMiddleware`.
    """
    if not origin:
        return True
    if origin in DEV_ORIGINS:
        return True
    if not host:
        return False
    return origin in {f"http://{host}", f"https://{host}"}


def websocket_origin_allowed(websocket: WebSocket) -> bool:
    """Check a WebSocket handshake before accepting it."""
    return origin_allowed(websocket.headers.get("origin"), websocket.headers.get("host"))
