"""Offline startup checks and CAN query contract; never opens physical hardware."""

import socket
from types import SimpleNamespace

import pytest

from scripts.check_o6_can import CAN_FRAME, query_version
from scripts.patch_o6_sdk import apply_patch, patch_source

SDK_SOURCE = """import sys
class LinkerHand:
    def _init_hand(self):
        self.embedded_version = self.api.get_embedded_version()
        self.api.set_speed([200, 250, 250, 250, 250, 250])
        self.api.set_torque([250] * 6)
        self.api.finger_move([200, 255, 255, 255, 255, 180])

def main(args=None):
    try:
        node = LinkerHand()
        embedded_version = node.embedded_version
        if len(embedded_version) == 3 or node.hand_joint.upper() == "O6":
            node.sdk_v = 2
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
"""


@pytest.mark.parametrize("version", [None, [], [6, 1, 2]])
def test_sdk_missing_version_prevents_all_initialization_commands(version):
    module = {}
    exec(patch_source(SDK_SOURCE), module)
    commands = []
    hand = module["LinkerHand"]()
    hand.hand_type, hand.hand_joint, hand.can = "right", "O6", "can0"
    hand.api = SimpleNamespace(
        get_embedded_version=lambda: version,
        set_speed=lambda q: commands.append(("speed", q)),
        set_torque=lambda q: commands.append(("torque", q)),
        finger_move=lambda q: commands.append(("pose", q)),
    )
    if version:
        hand._init_hand()
        assert [name for name, _ in commands] == ["speed", "torque", "pose"]
        assert commands[-1][1] == [200, 255, 255, 255, 255, 180]
    else:
        with pytest.raises(ConnectionError, match="before speed, torque and pose"):
            hand._init_hand()
        assert not commands


def test_sdk_main_reports_connection_failure_without_spinning(capsys):
    module = {}
    exec(patch_source(SDK_SOURCE), module)

    def unavailable():
        raise ConnectionError("no hardware response")

    module["LinkerHand"] = unavailable
    module["rclpy"] = SimpleNamespace(spin=lambda node: pytest.fail("must not start control"))
    assert module["main"]() == 1
    assert "no hardware response" in capsys.readouterr().err


def test_sdk_patch_backups_preserves_mode_and_refuses_unknown_order(tmp_path):
    source = tmp_path / "linker_hand.py"
    source.write_text(SDK_SOURCE)
    source.chmod(0o750)
    backup = apply_patch(source)
    assert backup.read_text() == SDK_SOURCE
    assert source.stat().st_mode & 0o777 == 0o750
    assert apply_patch(source) is None
    assert len(list(tmp_path.glob("*.linker-backup-*"))) == 1
    changed = SDK_SOURCE.replace(
        "        self.embedded_version = self.api.get_embedded_version()\n",
        "        self.api.finger_move([0] * 6)\n        self.embedded_version = self.api.get_embedded_version()\n",
    )
    source.write_text(changed)
    with pytest.raises(ValueError, match="initialization order"):
        apply_patch(source)
    assert source.read_text() == changed


class FakeBus:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.sent = []

    def send(self, frame):
        self.sent.append(CAN_FRAME.unpack(frame))

    def settimeout(self, timeout):
        pass

    def recvmsg(self, size):
        frame = next(self.frames, None)
        if frame is None:
            raise TimeoutError
        return frame


def response(can_id, data, flags=0):
    return CAN_FRAME.pack(can_id, len(data), bytes(data)), [], flags, ("can0",)


def test_version_probe_ignores_local_echo_and_unrelated_messages():
    bus = FakeBus(
        [
            response(0x27, [0x64, 6, 1, 2], socket.MSG_DONTROUTE),
            response(0x28, [0x64, 6, 1, 2]),
            response(0x27, [0x01, 0, 0, 0]),
            response(0x27, [0x64]),
            response(0x27, [0x64, 6, 1, 2]),
        ]
    )
    result = query_version(bus, 0x27, 0.1)
    assert result["ok"] and result["version"] == [6, 1, 2]
    assert result["local_echoes"] == 1
    assert [(can_id, dlc, data[:dlc]) for can_id, dlc, data in bus.sent] == [(0x27, 1, b"\x64")]


def test_version_probe_timeout_only_sends_version_queries():
    bus = FakeBus([])
    result = query_version(bus, 0x27, 0.1)
    assert not result["ok"] and result["version"] is None
    assert [(can_id, dlc, data[:dlc]) for can_id, dlc, data in bus.sent] == [
        (0x27, 1, b"\x64"),
        (0x27, 1, b"\xc2"),
    ]
