"""Application diagnostics retain their protocol without a framework reverse import."""

import threading
from dataclasses import asdict
from types import SimpleNamespace

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.helpers import RemotePolicyConfig
from lerobot.async_inference.policy_server import PolicyServer
from lerobot.utils.telemetry import NullTelemetry
from linker_lerobot import diagnostics


def _setup(server):
    server.policy = SimpleNamespace(reset=lambda: None)
    specs = RemotePolicyConfig("pi05", "fixture", {}, 1, "cpu")
    server._apply_rtc_setup(specs, None)
    return specs


def test_default_server_has_resource_free_telemetry(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("default server called application diagnostics")

    monkeypatch.setattr(diagnostics, "emit", unexpected)
    server = PolicyServer(PolicyServerConfig())
    assert isinstance(server.telemetry, NullTelemetry)
    assert not server.telemetry.enabled()
    _setup(server)


def test_linker_sink_preserves_endpoint_and_event_fields(monkeypatch):
    endpoint = diagnostics.endpoint()
    events = []
    monkeypatch.setattr(diagnostics, "emit", lambda kind, **fields: events.append((kind, fields)))
    server = PolicyServer(PolicyServerConfig(), telemetry=diagnostics)
    specs = _setup(server)
    assert server.telemetry is diagnostics
    assert diagnostics.endpoint() == endpoint
    assert events == [
        (
            "server_setup",
            {
                "setup": asdict(specs),
                "model_load_count": 0,
                "rtc_ready": False,
                "rtc_warmup_ms": 0.0,
                "model_thread_id": threading.get_ident(),
            },
        )
    ]
