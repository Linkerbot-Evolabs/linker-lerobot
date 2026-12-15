"""CPU-only coverage of LeRobot v3 workbench append, discard and video review."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from linker_lerobot.sim_workbench.config import WorkbenchConfig
from linker_lerobot.sim_workbench.recording import Recording
from linker_lerobot.sim_workbench.review import episode_video, list_datasets, list_episodes
from linker_lerobot.sim_workbench.server import create_app


def test_saved_episodes_survive_discard_and_resume(tmp_path):
    joint = "right_arm.r_joint_1.pos"
    camera = "base_0_rgb"
    shape = (32, 32, 3)
    robot = SimpleNamespace(
        name="dual_o6_mujoco",
        config=SimpleNamespace(fps=10),
        action_features={joint: float},
        observation_features={joint: float, camera: shape},
    )
    # Save different pixel intensities and joint targets in each episode. A stale
    # video index or a replaced data shard will therefore be visible to the reader.
    for count, value, task, save in (
        (2, 24, "first", True),
        (3, 96, "discard", False),
        (4, 192, "last", True),
    ):
        recording = Recording(tmp_path, "demo", task, robot)
        for i in range(count):
            obs = {joint: float(value + i), camera: np.full(shape, value, dtype=np.uint8)}
            recording.append(obs, {joint: obs[joint] + 0.5})
        recording.finish(save)

    (summary,) = list_datasets(tmp_path)
    assert (summary["name"], summary["episodes"], summary["frames"]) == ("demo", 2, 6)
    rows = list_episodes(tmp_path, "demo")
    assert [(row["index"], row["task"], row["frames"]) for row in rows] == [(0, "first", 2), (1, "last", 4)]
    reader = LeRobotDataset("local/demo", root=tmp_path / "demo", video_backend="pyav", return_uint8=True)
    for idx, begin, count, level in ((0, 0, 2, 24), (1, 2, 4, 192)):
        video, start, end = episode_video(tmp_path, "demo", idx, camera)
        assert video.is_file()
        assert rows[idx]["videos"][camera] == {"start": start, "end": end}
        assert end - start == pytest.approx(count / robot.config.fps)
        for i in range(count):
            frame = reader[begin + i]
            assert frame["episode_index"].item() == idx
            assert frame["action"].item() == level + i + 0.5
            assert frame["observation.state"].item() == level + i
            image = frame[f"observation.images.{camera}"]
            assert tuple(image.shape) == (3, 32, 32)
            assert image.float().mean().item() == pytest.approx(level, abs=3)

    robot.config.scene = "ball_in_box"
    with pytest.raises(ValueError, match="另一场景"):
        Recording(tmp_path, "demo", "place the ball", robot)


def test_same_name_in_two_locations_replays_the_selected_episode(tmp_path):
    default, custom = tmp_path / "default", tmp_path / "自选 目录"
    config = WorkbenchConfig(tmp_path, default, tmp_path / "runs", tmp_path, tmp_path, tmp_path, tmp_path)
    camera, joint = "base_0_rgb", "right_arm.r_joint_1.pos"
    shape = (32, 32, 3)
    robot = SimpleNamespace(
        name="dual_o6_mujoco",
        config=SimpleNamespace(fps=10),
        action_features={joint: float},
        observation_features={joint: float, camera: shape},
    )

    async def verify():
        async with TestClient(TestServer(create_app(config))) as client:
            response = await client.post("/api/data-locations", json={"path": str(custom)})
            assert response.status == 201
            custom_id = (await response.json())["id"]
            clips = []
            for root, params, level in ((default, {}, 32), (custom, {"location_id": custom_id}, 192)):
                rec = Recording(root, "demo", root.name, robot)
                rec.append({joint: 0.0, camera: np.full(shape, level, dtype=np.uint8)}, {joint: 0.0})
                rec.finish(True)
                rows = await (await client.get("/api/datasets", params=params)).json()
                assert [row["name"] for row in rows] == ["demo"]
                (episode,) = await (await client.get("/api/datasets/demo/episodes", params=params)).json()
                assert episode["task"] == root.name
                clip = await client.get(episode["videos"][camera]["url"])
                assert clip.status == 200
                clips.append(await clip.read())
                assert clips[-1] == episode_video(root, "demo", 0, camera)[0].read_bytes()
            assert clips[0] != clips[1]
            assert (await client.get("/api/datasets?location_id=missing")).status == 404

    asyncio.run(verify())
