"""Bridge launch preflight with loopback sockets and a fake child, without ROS."""

import errno
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from linker_lerobot.pico import bridge


@pytest.fixture
def launch(monkeypatch):
    state = {"running": False, "now": 0.0}
    monitor = SimpleNamespace(
        key=("/test/pico/state", "/test/pico/status"),
        snapshot=lambda: {"bridge_running": state["running"]},
    )
    process = Mock()
    process.poll.return_value = None

    def spawn(*args, **kwargs):
        state["running"] = True
        return process

    def advance(seconds):
        state["now"] += seconds

    popen = Mock(side_effect=spawn)
    monkeypatch.setattr(bridge.subprocess, "Popen", popen)
    monkeypatch.setattr(bridge.time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(bridge.time, "sleep", advance)
    return SimpleNamespace(manager=bridge.PicoBridgeProcess(), monitor=monitor, popen=popen, state=state)


def start(launch, **overrides):
    # Port zero gives each irrelevant probe its own unused ephemeral port.
    ports = {"tcp_port": 0, "grpc_port": 0, "udp_port": 0}
    ports.update(overrides)
    launch.manager.start(launch.monitor, **ports)


@pytest.mark.parametrize("port_name", ["tcp_port", "grpc_port"])
def test_restart_accepts_closed_connection_in_time_wait(launch, port_name):
    with socket.socket() as listener, socket.socket() as client:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.settimeout(2)
        client.settimeout(2)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        listener.listen(1)
        client.connect(("127.0.0.1", port))
        with listener.accept()[0] as accepted:
            accepted.settimeout(2)
            # The local server closes first, leaving its port in TIME_WAIT.
            accepted.shutdown(socket.SHUT_WR)
            assert client.recv(1) == b""
            client.close()
            assert accepted.recv(1) == b""
        listener.close()
        with socket.socket() as old_probe:
            with pytest.raises(OSError) as caught:
                old_probe.bind(("0.0.0.0", port))
            assert caught.value.errno == errno.EADDRINUSE
        start(launch, **{port_name: port})
    launch.popen.assert_called_once()
    assert launch.manager.owned


@pytest.mark.parametrize("port_name,label", [("tcp_port", "TCP"), ("grpc_port", "gRPC")])
@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_reusable_tcp_listener_still_blocks_second_server(launch, port_name, label, host):
    with socket.socket() as occupied:
        occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        occupied.bind((host, 0))
        occupied.listen(1)
        port = occupied.getsockname()[1]
        with pytest.raises(RuntimeError, match=f"{label}.*{port}") as caught:
            start(launch, **{port_name: port})
        assert launch.manager.error == str(caught.value)
        # The owner remains usable; the failed check must not disturb it.
        assert occupied.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1
        assert occupied.getsockname()[1] == port
    launch.popen.assert_not_called()


def test_udp_conflict_reports_exact_port_without_starting_child(launch):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        with pytest.raises(RuntimeError, match=f"UDP.*{port}") as caught:
            start(launch, udp_port=port)
        assert launch.manager.error == str(caught.value)
    launch.popen.assert_not_called()


def test_existing_external_bridge_is_reused_without_claiming_ownership(launch, monkeypatch):
    launch.state["running"] = True
    probe = Mock(side_effect=AssertionError("must not probe an existing bridge"))
    monkeypatch.setattr(bridge.socket, "socket", probe)
    start(launch)
    assert not launch.manager.owned
    launch.popen.assert_not_called()
    probe.assert_not_called()


def test_bridge_discovered_during_conflict_wait_is_reused(launch):
    snapshots = iter((False, True))
    launch.monitor.snapshot = lambda: {"bridge_running": next(snapshots)}
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        start(launch, tcp_port=occupied.getsockname()[1])
    assert not launch.manager.owned
    assert launch.manager.error == ""
    launch.popen.assert_not_called()


@pytest.fixture
def web_bridge(monkeypatch):
    """Exercise real web ownership/shutdown with fake bridge IO and no ROS nodes."""
    from linker_lerobot.pico.input_monitor import PicoInputMonitor
    from linker_lerobot.ros2.context import Ros2Context
    from linker_lerobot.web import validation_monitor

    state = SimpleNamespace(external=False, tracking=False, children=[], monitors=[], validations=[])

    class Child:
        exited = False

        def poll(self):
            return 0 if self.exited else None

        def terminate(self):
            self.exited = True
            state.tracking = False

        def wait(self, timeout=None):
            assert self.exited
            return 0

    def spawn(*args, **kwargs):
        child = Child()
        state.children.append(child)
        return child

    def acquire(state_topic, diagnostics_topic):
        def snapshot(*args, **kwargs):
            running = state.external or any(not child.exited for child in state.children)
            return {"bridge_running": running, "fresh": running and state.tracking, "controllers": {}}

        monitor = SimpleNamespace(key=(state_topic, diagnostics_topic), snapshot=snapshot, release=Mock())
        state.monitors.append(monitor)
        return monitor

    def validation():
        monitor = SimpleNamespace(snapshot=Mock(return_value={}), close=Mock())
        state.validations.append(monitor)
        return monitor

    monkeypatch.setattr(PicoInputMonitor, "acquire", acquire)
    monkeypatch.setattr(validation_monitor, "ValidationMonitor", validation)
    monkeypatch.setattr(Ros2Context, "acquire", lambda *a, **kw: pytest.fail("must not open ROS"))
    monkeypatch.setattr(bridge.subprocess, "Popen", spawn)
    ports = {}
    sockets = []
    try:
        for key, kind in (
            ("tcp_port", socket.SOCK_STREAM),
            ("grpc_port", socket.SOCK_STREAM),
            ("udp_port", socket.SOCK_DGRAM),
        ):
            sock = socket.socket(socket.AF_INET, kind)
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
            ports[key] = sock.getsockname()[1]
    finally:
        for sock in sockets:
            sock.close()
    state.ports = ports
    return state


def test_workbench_restart_requires_explicit_bridge_start_again(tmp_path, web_bridge):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    for generation in range(2):
        with TestClient(create_app(tmp_path / f"web-{generation}", mock=False)) as client:
            assert len(web_bridge.validations) == generation + 1
            before = client.get("/api/devices/pico/status").json()
            assert not before["bridge_running"] and not before["fresh"]
            assert len(web_bridge.children) == generation  # no automatic launch
            started = client.post("/api/devices/pico/bridge/start", json=web_bridge.ports)
            assert started.status_code == 200 and started.json()["process"]["owned"]
            assert not started.json()["fresh"]  # receiving service alone does not mean input is ready
            web_bridge.tracking = True
            assert client.get("/api/devices/pico/status").json()["fresh"]
            assert client.post("/api/devices/pico/bridge/start", json=web_bridge.ports).status_code == 200
            assert len(web_bridge.children) == generation + 1
        assert web_bridge.children[-1].exited
        web_bridge.monitors[-1].release.assert_called_once()
        web_bridge.validations[-1].close.assert_called_once()


def test_workbench_shutdown_does_not_terminate_external_bridge(tmp_path, web_bridge):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app

    web_bridge.external = web_bridge.tracking = True
    for generation in range(2):
        with TestClient(create_app(tmp_path / f"web-{generation}", mock=False)) as client:
            assert len(web_bridge.validations) == generation + 1
            result = client.post("/api/devices/pico/bridge/start", json=web_bridge.ports)
            assert result.status_code == 200
            assert result.json()["fresh"] and not result.json()["process"]["owned"]
            assert not client.post("/api/devices/pico/bridge/stop").json()["stopped"]
        assert web_bridge.external and not web_bridge.children
        web_bridge.monitors[-1].release.assert_called_once()
        web_bridge.validations[-1].close.assert_called_once()
