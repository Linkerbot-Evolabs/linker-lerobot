"""Input diagnostics must stream raw inputs without entering the control path."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from linker_lerobot.teleoperators.gamepad_arm_hand import LinkerGamepadTeleop, LinkerGamepadTeleopConfig
from linker_lerobot.teleoperators.gamepad_probe import sample_joystick
from linker_lerobot.web.app import create_app
from linker_lerobot.web.deps import get_state
from linker_lerobot.web.routers import gamepad_input


def joystick():
    pygame = pytest.importorskip("pygame")
    # Use the installed API as the spec: inventing methods on a loose test double
    # previously hid a production call to the nonexistent get_attached().
    return Mock(
        spec_set=pygame.joystick.JoystickType,
        get_numaxes=lambda: 6,
        get_axis=lambda i: [-0.8, -0.7, -1, 0.9, -0.6, 0.5][i],
        get_numbuttons=lambda: 11,
        get_button=lambda i: int(i in {0, 5}),
        get_numhats=lambda: 1,
        get_hat=lambda i: (-1, 1),
        get_instance_id=lambda: 8,
        get_name=lambda: "Test Xbox",
        init=Mock(),
        quit=Mock(),
    )


def test_diagnostics_use_the_driver_layout_and_keep_raw_data():
    joy = joystick()
    events = [
        SimpleNamespace(type=1, button=2, instance_id=8),
        SimpleNamespace(type=1, button=1, instance_id=9),
    ]
    sample = sample_joystick(joy, events, 1)
    assert sample["pressed"] == ["x"]  # A quick press/release is visible; another pad is ignored.
    assert sample["values"]["left_left"] == 0.8
    assert sample["values"]["left_up"] == 0.7
    assert sample["values"]["right_right"] == 0.9
    assert sample["values"]["right_up"] == 0.6
    assert sample["values"]["dpad_left"] == sample["values"]["dpad_up"] == 1
    assert sample["values"]["lt"] == 0 and sample["values"]["rt"] == 0.75
    assert sample["axes"][0] == -0.8 and sample["buttons"][0] == 1
    teleop = LinkerGamepadTeleop(LinkerGamepadTeleopConfig(deadzone=0))
    teleop._joy = joy
    assert teleop._input_values() == sample["values"]
    teleop.config.use_triggers = False
    assert teleop._input_values()["rt"] == 0 and sample["values"]["rt"] == 0.75


def test_missing_axes_and_nonfinite_axis_values():
    joy = joystick()
    joy.get_numaxes = lambda: 2
    joy.get_numhats = lambda: 0
    joy.get_numbuttons = lambda: 2
    sample = sample_joystick(joy, [], 1)
    assert sample["values"]["lt"] == sample["values"]["rt"] == sample["values"]["right_up"] == 0
    assert sample["values"]["rs"] == 0
    joy.get_axis = lambda i: float("nan")
    with pytest.raises(ValueError, match="轴数据无效"):
        sample_joystick(joy, [], 1)


@pytest.mark.parametrize("missing", [False, True])
def test_reader_only_reads_inputs_and_releases_sdl(monkeypatch, capsys, missing):
    import sys

    from linker_lerobot.teleoperators import gamepad_probe

    joy = joystick()
    pg = SimpleNamespace(
        init=Mock(),
        quit=Mock(),
        JOYBUTTONDOWN=1,
        JOYDEVICEREMOVED=2,
        joystick=SimpleNamespace(
            init=Mock(), quit=Mock(), get_count=lambda: 0 if missing else 1, Joystick=Mock(return_value=joy)
        ),
        event=SimpleNamespace(
            pump=Mock(),
            get=Mock(
                side_effect=[
                    [],
                    [SimpleNamespace(type=2, instance_id=9)],  # Another pad is unplugged.
                    [SimpleNamespace(type=2, instance_id=8)],  # The selected pad is unplugged.
                ]
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "pygame", pg)
    monkeypatch.setattr(gamepad_probe.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        LinkerGamepadTeleop, "__init__", Mock(side_effect=AssertionError("No teleoperator in input testing"))
    )
    gamepad_probe.run(0)
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    if missing:
        assert messages[0]["kind"] == "error" and "未发现" in messages[0]["message"]
        pg.joystick.Joystick.assert_not_called()
    else:
        assert [message["kind"] for message in messages] == ["sample", "sample", "error"]
        assert messages[0]["device"]["name"] == "Test Xbox"
        assert messages[-1]["kind"] == "error" and "断开" in messages[-1]["message"]
        joy.quit.assert_called_once()
    pg.quit.assert_called_once()
    pg.joystick.quit.assert_called_once()


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(data_root=tmp_path, mock=True)) as c:
        yield c


@pytest.fixture
def probes(monkeypatch):
    processes = []

    async def spawn(index):
        class Probe:
            returncode = None
            stdout = asyncio.StreamReader()

            def terminate(self):
                self.returncode = -15
                self.stdout.feed_eof()

            async def wait(self):
                return self.returncode

        process = Probe()
        process.index = index
        process.stdout.feed_data(json.dumps({"kind": "sample", "values": {"a": 1}}).encode() + b"\n")
        processes.append(process)
        return process

    monkeypatch.setattr(gamepad_input, "spawn_probe", spawn)
    return processes


def test_test_mode_blocks_robot_start_and_other_testers_then_releases(client, probes, monkeypatch):
    from linker_lerobot.recording import Session

    monkeypatch.setattr(Session, "start", Mock(side_effect=AssertionError("Test must not start a robot")))
    with client.websocket_connect("/api/devices/gamepad-input/ws?joystick_index=2") as ws:
        assert ws.receive_json()["values"]["a"] == 1
        assert probes[0].index == 2
        owner = get_state().gamepad_input_owner
        assert owner is not None
        response = client.post("/api/session/start", json={"preset": "mock_right_o6"})
        assert response.status_code == 409 and "输入测试" in response.json()["detail"]
        with client.websocket_connect("/api/devices/gamepad-input/ws") as other:
            assert "另一个页面" in other.receive_json()["message"]
        assert get_state().gamepad_input_owner is owner
        ws.send_json({"kind": "heartbeat"})
        ws.send_json({"kind": "stop"})
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert probes[0].returncode is not None
    assert get_state().gamepad_input_owner is None


def test_active_session_blocks_input_test_before_spawning(client, probes):
    get_state().session = SimpleNamespace(alive=True, stop=lambda: None)
    with client.websocket_connect("/api/devices/gamepad-input/ws") as ws:
        assert "停止当前会话" in ws.receive_json()["message"]
    assert not probes and get_state().gamepad_input_owner is None


def test_browser_disconnect_terminates_reader(client, probes):
    with client.websocket_connect("/api/devices/gamepad-input/ws") as ws:
        assert ws.receive_json()["kind"] == "sample"
    assert probes[0].returncode is not None
    assert get_state().gamepad_input_owner is None


@pytest.mark.parametrize("timeout", ["HEARTBEAT_TIMEOUT", "SAMPLE_TIMEOUT"])
def test_network_or_reader_stall_clears_exclusive_owner(client, probes, monkeypatch, timeout):
    monkeypatch.setattr(gamepad_input, timeout, 0.02)
    with client.websocket_connect("/api/devices/gamepad-input/ws") as ws:
        assert ws.receive_json()["kind"] == "sample"
        assert "超时" in ws.receive_json()["message"]
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert probes[0].returncode is not None
    assert get_state().gamepad_input_owner is None


def test_worker_failure_releases_owner_and_allows_retry(client, monkeypatch, probes):
    spawn = gamepad_input.spawn_probe

    async def fail(index):
        raise OSError("reader failed")

    monkeypatch.setattr(gamepad_input, "spawn_probe", fail)
    with client.websocket_connect("/api/devices/gamepad-input/ws") as ws:
        assert ws.receive_json() == {"kind": "error", "message": "reader failed"}
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert get_state().gamepad_input_owner is None
    monkeypatch.setattr(gamepad_input, "spawn_probe", spawn)
    with client.websocket_connect("/api/devices/gamepad-input/ws") as ws:
        assert ws.receive_json()["kind"] == "sample"


def test_real_child_process_is_reaped_on_websocket_disconnect(client, monkeypatch):
    import sys

    processes = []

    async def spawn(index):
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-u",
            "-c",
            'import time; print(\'{"kind":"sample","values":{}}\', flush=True); time.sleep(30)',
            stdout=asyncio.subprocess.PIPE,
        )
        processes.append(process)
        return process

    monkeypatch.setattr(gamepad_input, "spawn_probe", spawn)
    with client.websocket_connect("/api/devices/gamepad-input/ws") as ws:
        assert ws.receive_json()["kind"] == "sample"
    assert processes[0].returncode is not None
    assert get_state().gamepad_input_owner is None


def test_probe_reads_and_detects_removal_with_real_pygame():
    """Run real pygame/SDL objects in another process, using only a virtual pad."""
    import os
    import subprocess
    import sys

    pytest.importorskip("pygame")
    code = r"""
import ctypes
import json
import pygame
from linker_lerobot.teleoperators import gamepad_probe

sdl = ctypes.CDLL(pygame.base.__file__)
try:
    attach = sdl.SDL_JoystickAttachVirtual
    detach = sdl.SDL_JoystickDetachVirtual
except AttributeError:
    raise SystemExit(77)  # Older SDL without virtual-device support.
attach.argtypes = [ctypes.c_int] * 4
attach.restype = ctypes.c_int
detach.argtypes = [ctypes.c_int]
detach.restype = ctypes.c_int
pygame.init()
index = attach(1, 6, 11, 1)
assert index >= 0
messages = []

def emit(message):
    messages.append(message)
    if message["kind"] == "sample":
        assert len(messages) == 1, "Device removal was not detected"
        assert detach(index) == 0

gamepad_probe.emit = emit
gamepad_probe.run(index)
assert [item["kind"] for item in messages] == ["sample", "error"], messages
assert len(messages[0]["values"]) == 25
assert "断开" in messages[-1]["message"]
assert not pygame.joystick.get_init()
print(json.dumps({"pygame": pygame.version.ver, "messages": messages}, ensure_ascii=False))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={
            **os.environ,
            "PYGAME_HIDE_SUPPORT_PROMPT": "1",
            "SDL_VIDEODRIVER": "dummy",
            "SDL_AUDIODRIVER": "dummy",
            "SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS": "1",
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode == 77:
        pytest.skip("SDL virtual joystick API is unavailable")
    assert result.returncode == 0, result.stdout + result.stderr
    evidence = json.loads(result.stdout)
    assert evidence["messages"][0]["device"]["buttons"] == 11
