"""A real hold after a control gap stays auditable but is not training supervision."""

import time
from types import SimpleNamespace

import numpy as np

from linker_lerobot.data.capture import load_manifest
from linker_lerobot.data.training import VLASequenceDataset
from linker_lerobot.recording import Session
from tests.linker.test_session import config


def test_control_gap_keeps_sent_hold_but_excludes_demonstration_transition(tmp_path, monkeypatch):
    session = Session(config(tmp_path, teleop_is_joint_space=True))
    session._connect()
    session.status.state = "teleop"
    session.teleop = SimpleNamespace(
        get_action=lambda: {**dict.fromkeys(session.robot.action_features, 0.02), "engaged": 1.0},
        get_teleop_events=lambda: {},
        disconnect=lambda: None,
    )
    original = session.robot.send_action
    counter = [0]

    def hold_after_gap(action):
        counter[0] += 1
        if counter[0] != 3:
            return original(action)
        sent = original(dict.fromkeys(session.robot.action_features, 0.0125))
        session.robot.last_dispatch["right_arm"]["command_discontinuity"] = "gap_hold"
        return sent

    monkeypatch.setattr(session.robot, "send_action", hold_after_gap)
    try:
        start = session.start_episode()
        session._handle_requests()
        start.result()
        for _ in range(7):
            session._tick()
            time.sleep(0.01)
        finish = session.stop_episode(valid=True, outcome="success")
        session._handle_requests()
        finish.result()
    finally:
        session._disconnect()
    records = load_manifest(session.dataset_root)["episodes"]["0"]["records"]
    gap = next(
        i for i, row in enumerate(records) if np.allclose(list(row["action"].values()), [0.0125, 0.0125])
    )
    assert not records[gap]["action_valid"]
    assert not records[gap]["transition_valid"]
    assert records[gap]["dispatch"]["right_arm"]["command_discontinuity"] == "gap_hold"
    assert records[gap]["command_time_ns"] > 0
    sequence = VLASequenceDataset(session.dataset_root, horizon=2)
    assert (0, gap) not in sequence.allowed
    assert len(sequence) > 0

    from linker_lerobot.convert.task_collection import _segments

    groups, _ = _segments(
        records,
        SimpleNamespace(id="gap-test", outcome_frame=None),
        list(session.robot.action_features),
        [],
        30,
    )
    assert gap not in {index for group in groups for index in group}
