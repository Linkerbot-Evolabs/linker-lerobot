"""Serve the immersive display over TLS while the full station listens on loopback."""

import argparse
import asyncio
import ssl
from contextlib import suppress
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web


_CLIENT = web.AppKey("station_client", ClientSession)
_STATIC = Path(__file__).resolve().parents[1] / "web" / "static"


async def _forward(source, destination):
    while True:
        message = await source.receive()
        if message.type == WSMsgType.BINARY:
            await destination.send_bytes(message.data)
        elif message.type == WSMsgType.TEXT:
            await destination.send_str(message.data)
        elif message.type == WSMsgType.CLOSE:
            await destination.close(code=message.data, message=message.extra.encode())
            return
        else:
            await destination.close(code=1001)
            return


def make_app(station_port, static_dir=_STATIC):
    app = web.Application()
    station = f"http://127.0.0.1:{station_port}"
    viewers = set()

    async def close_viewers(app):
        await asyncio.gather(*(viewer.close(code=1001) for viewer in tuple(viewers)))

    async def client_lifetime(app):
        async with ClientSession() as client:
            app[_CLIENT] = client
            yield

    async def session():
        try:
            async with app[_CLIENT].get(
                station + "/api/session/status", allow_redirects=False, timeout=ClientTimeout(total=5)
            ) as response:
                response.raise_for_status()
                data = await response.json()
        except (ClientError, OSError, TimeoutError, ValueError) as exc:
            raise web.HTTPServiceUnavailable(text="采集工作台暂时无法连接") from exc
        if not data.get("simulation") or data.get("state") not in {"teleop", "recording"}:
            return {"state": "idle", "simulation": None}
        teleop = data.get("teleop") or {}
        allowed = ("session_id", "operator_path", "engaged", "transport", "operator_connected")
        return {
            "state": data["state"],
            "session_id": data["session_id"],
            "simulation": {"scene": data["simulation"].get("scene")},
            "robot": {"sides": data["robot"]["sides"]},
            "teleop_type": data.get("teleop_type"),
            "teleop": {key: teleop[key] for key in allowed if key in teleop}
            if teleop.get("transport") == "simservice_ws" else {},
        }

    async def status(request):
        return web.json_response(await session(), headers={"Cache-Control": "no-store"})

    async def headset_page(request):
        return web.FileResponse(static_dir / "pico-vr.html", headers={"Cache-Control": "no-cache"})

    async def websocket(request):
        origin = request.headers.get("Origin")
        if origin is not None and origin.lower() != f"https://{request.host}".lower():
            raise web.HTTPForbidden(text="头显 WebSocket 需要同源连接")
        data = await session()
        view_path = f"/api/sim/xr/{data.get('session_id')}/view"
        operator_path = data.get("teleop", {}).get("operator_path")
        if not data["simulation"] or request.path not in {view_path, operator_path}:
            raise web.HTTPConflict(text="当前仿真会话已变化")
        if request.query_string:
            raise web.HTTPBadRequest(text="未知的头显连接参数")
        downstream = web.WebSocketResponse(max_msg_size=1024 * 1024)
        if not downstream.can_prepare(request).ok:
            raise web.HTTPBadRequest(text="需要 WebSocket 连接")
        try:
            upstream = await app[_CLIENT].ws_connect(
                station + request.path, origin=station, max_msg_size=8 * 1024 * 1024
            )
        except (ClientError, OSError) as exc:
            raise web.HTTPBadGateway(text="无法连接工作台头显通道") from exc
        async with upstream:
            await downstream.prepare(request)
            viewers.add(downstream)
            pumps = [
                asyncio.create_task(_forward(downstream, upstream)),
                asyncio.create_task(_forward(upstream, downstream)),
            ]
            try:
                await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
            finally:
                viewers.discard(downstream)
                for task in pumps:
                    task.cancel()
                await asyncio.gather(*pumps, return_exceptions=True)
                with suppress(ConnectionError):
                    await downstream.close()
        return downstream

    app.on_shutdown.append(close_viewers)
    app.cleanup_ctx.append(client_lifetime)
    app.router.add_get("/pico-vr.html", headset_page)
    app.router.add_static("/assets", static_dir / "assets")
    app.router.add_get("/api/session/status", status)
    app.router.add_get("/api/sim/xr/{sid}/view", websocket)
    app.router.add_get("/api/sim/pico/operator/{sid}", websocket)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="Headset-facing bind address")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--station-port", type=int, default=8899, help="Local workbench HTTP port")
    parser.add_argument("--certfile", required=True, help="Trusted TLS certificate chain (PEM)")
    parser.add_argument("--keyfile", required=True, help="TLS private key (PEM)")
    args = parser.parse_args()
    if not (_STATIC / "pico-vr.html").is_file():
        parser.error("请先构建工作台网页：npm --prefix web run build")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(args.certfile, args.keyfile)
    web.run_app(make_app(args.station_port), host=args.host, port=args.port, ssl_context=tls)


if __name__ == "__main__":
    main()
