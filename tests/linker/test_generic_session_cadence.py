"""Session scheduling cadence reaches the backend before any connection or motion."""

import pytest

from linker_lerobot.recording import Session
from linker_lerobot.robots.arm.mock import MockArmBackend
from tests.linker.test_session import config


@pytest.mark.parametrize("hz", [30, 50])
def test_session_supplies_actual_send_period_without_editing_saved_arm_config(tmp_path, monkeypatch, hz):
    cfg = config(tmp_path, fps=hz)
    cfg.robot.arm.control_period_s = 0.01
    observed = []
    original = MockArmBackend.connect

    def connect(backend, ctx=None, *, calibrate=True):
        observed.append(backend._command_period_s)
        assert backend._command_period_s == pytest.approx(1 / hz)
        return original(backend, ctx, calibrate=calibrate)

    monkeypatch.setattr(MockArmBackend, "connect", connect)
    session = Session(cfg)
    try:
        session._connect()
        assert observed == [pytest.approx(1 / hz)]
        assert cfg.robot.arm.control_period_s == 0.01
    finally:
        session._disconnect()
