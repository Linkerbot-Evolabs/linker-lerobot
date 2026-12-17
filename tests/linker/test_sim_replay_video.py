"""Exercise native replay rendering and the final MP4 on the same EGL path as policy jobs."""

import os
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from linker_lerobot.robots import DualO6Mujoco, DualO6MujocoConfig
from linker_lerobot.robots.dual_o6_scene import CAMERA_NAMES
from linker_lerobot.sim_workbench.policy_jobs import record_frames
from linker_lerobot.sim_workbench.replay_video import VIDEO_SIZES, replay_frames, video_size


@pytest.mark.parametrize("resolution", [None, True, "3840x2160", "", [1920, 1080]])
def test_invalid_replay_size(resolution):
    with pytest.raises(ValueError, match="录像分辨率"):
        video_size(resolution)


@pytest.mark.parametrize("resolution", VIDEO_SIZES)
def test_replay_dimensions_and_policy_observation_are_independent(tmp_path, resolution):
    urdf = os.environ.get("LINKER_SIM_WORKCELL_URDF")
    if not urdf:
        pytest.skip("Set LINKER_SIM_WORKCELL_URDF for native camera rendering.")
    width, height = VIDEO_SIZES[resolution]
    state = {"model": "test", "video_resolution": resolution}
    config = DualO6MujocoConfig(urdf_path=Path(urdf), scene="durian_in_box", width=224, height=224)
    with DualO6Mujoco(config) as robot, record_frames(tmp_path, state, 30) as encode:
        observation = robot.get_observation()
        with replay_frames(robot, resolution, encode) as snapshot:
            snapshot(observation, 0, None)
            robot.send_action(robot.get_joint_positions())
            snapshot(robot.get_observation(), 1, 1.0)
            before = robot.get_observation()
            qpos = robot.data.qpos.copy()
            snapshot(before, 2, 1.0)
            after = robot.get_observation()
            np.testing.assert_array_equal(qpos, robot.data.qpos)
            for camera in CAMERA_NAMES:
                assert before[camera].shape == (224, 224, 3)
                np.testing.assert_array_equal(before[camera], after[camera])
    with Image.open(tmp_path / "preview.jpg") as image:
        assert image.size == (width, height)
    with av.open(str(tmp_path / "replay.mp4")) as movie:
        stream = movie.streams.video[0]
        assert (stream.width, stream.height, stream.average_rate) == (width, height, 30)
        assert stream.codec_context.name == "h264"
        frames = list(movie.decode(stream))
        assert len(frames) == 2
        rgb = frames[0].to_ndarray(format="rgb24")
        wrist_width = 2 * round(width / 6)
        head = rgb[:, :-wrist_width]
        left = rgb[: height // 2, -wrist_width:]
        right = rgb[height // 2 :, -wrist_width:]
        assert all(view.std() > 5 for view in (head, left, right))
        assert not np.array_equal(left, right)
