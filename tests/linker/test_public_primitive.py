"""The installed public runtime must drive hands and persist real mock commands."""

import json
from pathlib import Path

import numpy as np
import pytest

from tests.linker.conftest import requires_hand

ROOT = Path(__file__).resolve().parents[2]
pytestmark = requires_hand


def test_runtime_is_loaded_from_locked_public_submodule():
    import hand_gesture_primitives
    from hand_gesture_primitives.hand_profile import load_hand_profile

    source = ROOT / "third_party/primitive"
    assert Path(hand_gesture_primitives.__file__).resolve().is_relative_to(source)
    for model in ("o6", "l6", "o20", "l25", "o30", "g20"):
        assert Path(load_hand_profile(model).config_path).resolve().is_relative_to(source)
    lock = json.loads((ROOT / "constraints/hand-gesture-release.json").read_text())
    assert lock["upstream"]["repository"] == "https://github.com/linker-bot/primitive.git"


@pytest.mark.parametrize("side", ["left", "right"])
def test_public_gesture_motion_is_recorded_by_mock_collection(tmp_path, side):
    from linker_lerobot.data.capture import load_manifest
    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig
    from tests.linker.test_session import wait_for

    session = Session(
        SessionConfig(
            robot=LinkerArmHandRobotConfig(
                side=side,
                arm=MockArmConfig(n_joints=2),
                hand=MockHandConfig(model="o6"),
                publish_descriptor=False,
                publish_unified_joint_topics=False,
            ),
            teleop=None,
            hand_mode="inprocess",
            mode="direct",
            data_root=tmp_path,
            use_videos=False,
        )
    )
    try:
        session.start()
        wait_for(lambda: session.status.state != "connecting")
        assert session.status.state == "teleop", session.status.error
        session.start_episode().result(5)
        session.select_primitive(side, "fist").result(5)
        runner = session.gestures.step.runner(side)
        wait_for(lambda: runner.status.done, timeout=15)
        wait_for(lambda: session.status.episode_frames >= 5)
        session.stop_episode(valid=True, outcome="success").result(5)
    finally:
        session.stop()
    assert session.dataset_finalized, session.status.error

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset("linker/direct", root=session.dataset_root)
    assert dataset.num_episodes == 1
    names = dataset.features["action"]["names"]
    indices = [i for i, name in enumerate(names) if name.startswith(f"{side}_hand.")]
    assert len(indices) == 6
    actions = np.stack([dataset[i]["action"].numpy()[indices] for i in range(dataset.num_frames)])
    observations = np.stack(
        [dataset[i]["observation.state"].numpy()[indices] for i in range(dataset.num_frames)]
    )
    assert np.isfinite(actions).all() and np.isfinite(observations).all()
    assert np.ptp(actions, axis=0).max() > 0.05
    assert np.ptp(observations, axis=0).max() > 0.05
    manifest = load_manifest(session.dataset_root)["episodes"]["0"]
    assert manifest["outcome"] == "success"
    assert any(row["action_valid"] and row["observation_valid"] for row in manifest["records"])
