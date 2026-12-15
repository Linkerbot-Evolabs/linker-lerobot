"""Initial-condition snapshots survive pose and scene changes and never modify the live robot."""

import asyncio
import json
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from linker_lerobot.sim_workbench.config import WorkbenchConfig
from linker_lerobot.sim_workbench.policy_jobs import PolicyJobs
from linker_lerobot.sim_workbench.server import create_app


def test_dragged_evaluation_layout_is_frozen(tmp_path, monkeypatch):
    urdf = os.environ.get("LINKER_SIM_WORKCELL_URDF")
    if not urdf:
        pytest.skip("Set LINKER_SIM_WORKCELL_URDF and MUJOCO_GL=egl for real camera placement.")
    config = WorkbenchConfig(
        urdf=Path(urdf),
        data_root=tmp_path / "data",
        output_root=tmp_path / "runs",
        base_checkpoint=tmp_path,
        tuned_checkpoint=tmp_path,
        dataset_info=tmp_path,
        tokenizer=tmp_path,
        scene="ball_in_box",
    )
    monkeypatch.setattr(PolicyJobs, "start", lambda self, **request: request)

    async def check():
        async with TestClient(TestServer(create_app(config))) as client:
            response = await client.post("/api/placement/preview", json={"pose_id": "home"})
            assert response.status == 200
            first = response.headers["X-Placement-Id"]
            default_xy = json.loads(response.headers["X-Ball-XY"])
            image = np.asarray(Image.open(BytesIO(await response.read()))).astype(float)
            r, g, b = image.transpose(2, 0, 1)
            y, x = np.where((r > 100) & (g > 60) & (g > 2 * b) & (r > 2 * b))
            origin = [(x.mean() + 0.5) / image.shape[1], (y.mean() + 0.5) / image.shape[0]]
            target = [origin[0] + 0.065, origin[1]]
            miss = await client.post(
                "/api/placement/drag", json={"frame_id": first, "origin": [0, 0], "target": target}
            )
            assert miss.status == 400
            dragged = await client.post(
                "/api/placement/drag", json={"frame_id": first, "origin": origin, "target": target}
            )
            assert dragged.status == 200
            drag_id = dragged.headers["X-Placement-Id"]
            xy = json.loads(dragged.headers["X-Ball-XY"])
            assert xy[1] < default_xy[1] - 0.02
            # Another scene and another pose may be previewed before a saved frame is launched.
            push = await client.post("/api/placement/preview", json={"scene": "push_ball"})
            assert push.headers["X-Scene"] == "push_ball"
            updated = await client.post(
                "/api/placement/preview", json={"pose_id": "durian-episode0-frame0", "previous": drag_id}
            )
            assert json.loads(updated.headers["X-Ball-XY"]) == xy
            for frame, pose, objects in (
                (first, "home", {}),
                (drag_id, "home", {"yellow_ball": xy}),
                (updated.headers["X-Placement-Id"], "durian-episode0-frame0", {"yellow_ball": xy}),
            ):
                job = await client.post("/api/jobs", json={"placement_id": frame})
                assert job.status == 201
                params = await job.json()
                assert (params["scene"], params["initial_pose"]["id"]) == ("ball_in_box", pose)
                assert params["object_positions"] == objects

            live = await (await client.get("/api/session")).json()
            assert not live["connected"] and live["object_positions"] == {}
            default_job = await (await client.post("/api/jobs", json={})).json()
            assert default_job["scene"] == "ball_in_box" and default_job["object_positions"] == {}

    asyncio.run(check())
