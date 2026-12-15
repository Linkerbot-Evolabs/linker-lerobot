import asyncio
import ssl
import subprocess

import pytest
from aiohttp import ClientSession, WSServerHandshakeError, web
from aiohttp.test_utils import TestServer

from linker_lerobot.scripts.headset_gateway import make_app


def test_tls_headset_can_only_access_active_simulation(tmp_path):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256",
            "-nodes", "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1",
            "-days", "1", "-keyout", str(key), "-out", str(cert),
        ],
        check=True, capture_output=True,
    )
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    trust = ssl.create_default_context(cafile=cert)
    (tmp_path / "assets").mkdir()
    (tmp_path / "pico-vr.html").write_text("headset")
    (tmp_path / "assets/view.js").write_text("view()")
    operator = "/api/sim/pico/operator/sim-vr-123"
    view = "/api/sim/xr/station-123/view"
    snapshot = {
        "state": "teleop", "simulation": {"scene": "durian_in_box"},
        "session_id": "station-123", "robot": {"sides": ["right"]},
        "data_root": "/workstation-only", "teleop_type": "linker_pico",
        "teleop": {"transport": "simservice_ws", "operator_path": operator, "engaged": {"right": False}},
    }

    async def backend_status(request):
        return web.json_response(snapshot)

    async def backend_websocket(request):
        assert request.headers["Origin"] == f"http://{request.host}"
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        async for message in ws:
            if isinstance(message.data, bytes):
                await ws.send_bytes(message.data)
            else:
                await ws.send_bytes(message.data.encode())
        return ws

    async def check():
        backend = web.Application()
        backend.router.add_get("/api/session/status", backend_status)
        backend.router.add_get(view, backend_websocket)
        backend.router.add_get(operator, backend_websocket)
        async with TestServer(backend) as station:
            gateway = TestServer(make_app(station.port, tmp_path), scheme="https")
            await gateway.start_server(ssl=tls)
            async with gateway, ClientSession() as client:
                origin = str(gateway.make_url("/").origin())

                async def get(path):
                    return await client.get(gateway.make_url(path), ssl=trust)

                assert await (await get("/pico-vr.html")).text() == "headset"
                assert await (await get("/assets/view.js")).text() == "view()"
                assert (await get("/api/session/start")).status == 404
                data = await (await get("/api/session/status")).json()
                assert "data_root" not in data
                assert data["teleop"]["operator_path"] == operator
                for path, outbound in ((view, "two eyes"), (operator, b"operator hello")):
                    async with client.ws_connect(gateway.make_url(path), ssl=trust, origin=origin) as ws:
                        if isinstance(outbound, str):
                            await ws.send_str(outbound)
                            assert await ws.receive_bytes(timeout=2) == outbound.encode()
                        else:
                            await ws.send_bytes(outbound)
                            assert await ws.receive_bytes(timeout=2) == outbound
                with pytest.raises(WSServerHandshakeError) as invalid:
                    await client.ws_connect(gateway.make_url(view), origin="https://other", ssl=trust)
                assert invalid.value.status == 403
                snapshot["simulation"] = None
                assert await (await get("/api/session/status")).json() == {"state": "idle", "simulation": None}
                for path in (operator, view):
                    with pytest.raises(WSServerHandshakeError) as inactive:
                        await client.ws_connect(gateway.make_url(path), ssl=trust, origin=origin)
                    assert inactive.value.status == 409

    asyncio.run(check())
