"""Manual joint targets must be rate limited in the recorded LeRobot actions."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from linker_lerobot.sim_workbench.session import SimSession


def test_recorded_jog_respects_speed_and_retargeting(tmp_path):
    urdf = os.environ.get("LINKER_SIM_WORKCELL_URDF")
    if not urdf:
        pytest.skip("Set LINKER_SIM_WORKCELL_URDF to the exported dual-arm O6 workcell")
    session = SimSession(Path(urdf), tmp_path, width=48, height=48)
    joint = "right_arm.r_joint_1.pos"

    def wait_frames(count):
        target = session.snapshot()["frames"] + count
        deadline = time.monotonic() + 5
        while session.snapshot()["frames"] < target:
            assert time.monotonic() < deadline, session.snapshot()["error"]
            time.sleep(0.01)

    try:
        session.command("set_jog_speed", degrees_per_second=6)
        assert session.command("connect")["jog_speed_deg_s"] == 6
        for invalid in (True, 0, 121, float("nan")):
            with pytest.raises(ValueError):
                session.command("set_jog_speed", degrees_per_second=invalid)
        session.command("record", dataset="jog", task="Move joint slowly then quickly.")
        session.command("jog", joint=joint, value=1.0)
        wait_frames(4)
        session.command("set_jog_speed", degrees_per_second=30)
        wait_frames(4)
        session.command("jog", joint=joint, value=-0.02)
        wait_frames(12)
        session.command("save")
        session.command("reset")
        assert session.snapshot()["jog_speed_deg_s"] == 30
    finally:
        session.close()

    dataset = tmp_path / "jog"
    names = json.loads((dataset / "meta/info.json").read_text())["features"]["action"]["names"]
    actions = pq.read_table(dataset / "data", columns=["action"])["action"].to_pylist()
    trajectory = np.asarray(actions)[:, names.index(joint)]
    rates = np.rad2deg(np.diff(trajectory)) * 30
    assert np.max(np.abs(rates)) <= 30.001
    for expected in (6, 30, -30):
        assert np.count_nonzero(np.isclose(rates, expected, atol=0.001)) >= 2
    assert trajectory[-1] == pytest.approx(-0.02)
