"""Mock robot + synthetic camera -> MCAP -> LeRobot v3.0 -> verify -> load."""

import json
import time

import numpy as np
import pytest

from tests.linker.conftest import requires_rclpy

pytestmark = [requires_rclpy, pytest.mark.timeout(300)]


def test_mcap_record_convert_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("mcap_ros2")
    from linker_lerobot.cameras import Ros2ImageCameraConfig
    from linker_lerobot.cameras.mock_publisher import MockCameraPublisher
    from linker_lerobot.convert import ConvertRequest, convert_mcap, verify_dataset
    from linker_lerobot.recording.mcap_recorder import McapRecorder
    from linker_lerobot.robots import (
        LinkerArmHandRobot,
        LinkerArmHandRobotConfig,
        MockArmConfig,
        MockHandConfig,
    )

    topic = "/camera_head/color/image_raw/compressed"
    cam = MockCameraPublisher(topic=topic, fps=30, width=160, height=120)
    cam.start()
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="right",
            arm=MockArmConfig(n_joints=7),
            hand=MockHandConfig(model="o6"),
            cameras={"head": Ros2ImageCameraConfig(topic=topic, fps=30, width=160, height=120)},
        )
    )
    robot.connect()
    read_hand = robot.hands["right"].read_state

    def known_force():
        state = read_hand()
        state.force = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        return state

    monkeypatch.setattr(robot.hands["right"], "read_state", known_force)
    rec = McapRecorder(tmp_path / "ep", include_images=True, subtasks=["reach", "grasp"])
    rec.start()
    try:
        time.sleep(1.5)
        rec.start_clip()
        tgt = dict.fromkeys(robot.action_features, 0.25)
        t0 = time.time()
        while time.time() - t0 < 2.5:
            robot.get_observation()
            robot.send_action(tgt)
            time.sleep(1 / 30)
        rec.next_subtask()
        clip = rec.stop_clip()
    finally:
        rec.close()
        robot.disconnect()
        cam.stop()
    assert clip is not None and clip.exists()
    root = convert_mcap(
        ConvertRequest(
            mcap=clip, output_root=tmp_path / "ds", repo_id="linker/test", fps=30, single_task="mock reach"
        )
    )
    with open(root / "meta" / "info.json") as f:
        info = json.load(f)
    assert info["codebase_version"] == "v3.0" and info["total_episodes"] == 1 and info["total_frames"] > 30
    names = info["features"]["observation.state"]["names"]
    assert names[0] == "right_arm.joint1.pos" and any(n.startswith("right_hand.") for n in names)
    assert names == [k for k, v in robot.observation_features.items() if v is float]
    assert "right_hand.thumb.force" in names
    assert any(k.startswith("right_hand.") and k.endswith(".vel") for k in names)
    assert "right_arm.joint1.effort" in names
    assert info["features"]["action"]["names"] == list(robot.action_features)
    assert "observation.images.head" in info["features"]
    assert info["features"]["sub_task_index"]["dtype"] == "int64"
    alignment = json.loads((root / "meta/linker/alignment.json").read_text())
    assert alignment["alignment_clock"] == "receive"
    assert alignment["policy"] == "latest_before"
    assert alignment["causal"] is True
    res = verify_dataset(root)
    assert res["ok"], res["errors"]
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("linker/test", root=root)
    sample = ds[5]
    np.testing.assert_allclose(
        sample["observation.state"][
            [
                names.index(f"right_hand.{finger}.force")
                for finger in ("thumb", "index", "middle", "ring", "pinky")
            ]
        ],
        [1, 2, 3, 4, 5],
    )
    assert tuple(sample["observation.images.head"].shape) == (3, 120, 160)
    assert float(sample["action"][0]) > 0.0
