"""Real-workcell tests. Set LINKER_SIM_WORKCELL_URDF and MUJOCO_GL=egl for a headless run."""

import os
import time
from io import BytesIO
from pathlib import Path

import av
import numpy as np
import pytest
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from linker_lerobot.robots import DualO6Mujoco, DualO6MujocoConfig
from linker_lerobot.sim_workbench.session import SimSession


@pytest.fixture
def urdf():
    path = os.environ.get("LINKER_SIM_WORKCELL_URDF")
    if not path:
        pytest.skip("Set LINKER_SIM_WORKCELL_URDF to the exported dual-arm O6 workcell.")
    return Path(path)


def test_reset_applies_active_and_mimic_positions_atomically(urdf):
    with DualO6Mujoco(DualO6MujocoConfig(urdf_path=urdf, width=48, height=48)) as robot:
        obs = robot.get_observation()
        home = {name: obs[name] for name in robot.action_features}
        robot.send_action(home)
        overrides = {"left_arm.l_joint_1.pos": 0.31, "right_arm.r_joint_1.pos": -0.21}
        overrides.update({name: 0.22 for name in home if "_hand." in name})
        robot.reset(overrides)
        expected = home | overrides
        actual = robot.get_observation()
        assert {key: actual[key] for key in home} == expected
        assert robot.data.time == 0
        np.testing.assert_array_equal(robot.data.qvel, 0)
        for name, joint in robot._joints.items():
            assert robot.data.ctrl[robot.model.actuator(joint).id] == expected[name]
        model, data = robot.model, robot.data
        assert model.neq == 10
        for i in range(model.neq):
            parent, child = model.eq_obj2id[i], model.eq_obj1id[i]
            offset, ratio = model.eq_data[i, :2]
            assert data.qpos[model.jnt_qposadr[child]] == pytest.approx(
                offset + ratio * data.qpos[model.jnt_qposadr[parent]], abs=1e-12
            )
        robot.send_action(expected)
        before = (data.time, data.qpos.copy(), data.qvel.copy(), data.ctrl.copy())
        thumb = "left_hand.thumb_cmc_pitch.pos"
        for invalid in (
            {"unknown": 0},
            {thumb: float("nan")},
            {thumb: True},
            {thumb: robot.action_limits[thumb][1] + 0.001},
        ):
            with pytest.raises(ValueError):
                robot.reset(invalid)
            assert data.time == before[0]
            np.testing.assert_array_equal(data.qpos, before[1])
            np.testing.assert_array_equal(data.qvel, before[2])
            np.testing.assert_array_equal(data.ctrl, before[3])
        robot.reset()
        actual = robot.get_observation()
        assert {key: actual[key] for key in home} == home


def test_hd_capture_preserves_dimensions_for_all_views_and_rejects_mixed_append(urdf, tmp_path):
    session = SimSession(urdf, tmp_path)
    try:
        state = session.command("connect")
        camera = state["cameras"][0]
        assert Image.open(BytesIO(session.image(camera, "1920x1080"))).size == (1920, 1080)
        session.command("record", dataset="hd", task="Hold position", capture_size="1920x1080")
        deadline = time.monotonic() + 20
        while not session.snapshot()["frames"] and time.monotonic() < deadline:
            assert not session.snapshot()["error"]
            time.sleep(0.05)
        assert Image.open(BytesIO(session.image(camera, "640x480"))).size == (640, 480)
        session.command("save")
        clips = list((tmp_path / "hd/videos").glob("**/*.mp4"))
        assert len(clips) == len(state["cameras"])
        for clip in clips:
            with av.open(clip) as container:
                frame = next(container.decode(video=0))
                assert (frame.width, frame.height) == (1920, 1080)
        with pytest.raises(ValueError, match="1920 × 1080"):
            session.command("record", dataset="hd", task="Hold position", capture_size="224x224")
    finally:
        session.close()


def test_record_preset_and_current_pose_first_rows(urdf, tmp_path):
    session = SimSession(urdf, tmp_path, width=48, height=48)
    overrides = {"right_arm.r_joint_5.pos": 1.4, "left_hand.index_mcp_pitch.pos": 0.55}
    try:
        home = session.command("connect")
        home_q = {j["name"]: j["value"] for j in home["joints"]}
        # Preview and capture use identical reset semantics.
        preview = session.command("apply_pose", positions=overrides)
        assert {j["name"]: j["value"] for j in preview["joints"]} == home_q | overrides
        expected_rows = []
        for params in ({"initial_positions": overrides}, {}):
            result = session.command("record", dataset="poses", task="Hold the pose.", **params)
            if params:
                assert result["sim_time"] == 0
                assert {j["name"]: j["value"] for j in result["joints"]} == home_q | overrides
            else:
                assert result["sim_time"] > 0
            expected_rows.append([j["value"] for j in result["joints"]])
            with pytest.raises(RuntimeError):
                session.command("apply_pose", positions={})
            deadline = time.monotonic() + 5
            while session.snapshot()["frames"] < 2:
                assert time.monotonic() < deadline, session.snapshot()["error"]
                time.sleep(0.01)
            session.command("save")
    finally:
        session.close()

    ds = LeRobotDataset("local/poses", root=tmp_path / "poses", video_backend="pyav")
    for i, expected in enumerate(expected_rows):
        start = ds.meta.episodes[i]["dataset_from_index"]
        row = ds[start]
        assert row["episode_index"].item() == i
        np.testing.assert_array_equal(row["observation.state"].numpy(), np.array(expected, dtype=np.float32))
        if i == 0:
            np.testing.assert_array_equal(row["action"].numpy(), row["observation.state"].numpy())


def test_dragged_layout_in_first_recorded_camera_frame(urdf, tmp_path):
    from io import BytesIO

    from PIL import Image

    def ball_center(image):
        rgb = np.asarray(image).astype(float)
        r, g, b = rgb.transpose(2, 0, 1)
        y, x = np.where((r > 80) & (g > 60) & (r > 2 * b) & (g > 2 * b))
        assert x.size > 15
        return np.array([np.median(x) + 0.5, np.median(y) + 0.5])

    session = SimSession(urdf, tmp_path)
    camera = "base_0_rgb"
    try:
        session.command("connect")
        before, frame = session.camera_frame(camera, "capture", editable=True)
        start = ball_center(Image.open(BytesIO(before))) / 224
        result = session.command("pick_object", frame_id=frame, x=start[0], y=start[1])
        assert result["object"] == "yellow_ball"
        xy = {"x": start[0] + 0.095, "y": start[1]}
        moved = session.command("drag_object", selection=result["selection"], **xy)
        session.command("release_object", selection=result["selection"])
        with pytest.raises(RuntimeError):
            session.command("drag_object", selection=result["selection"], **xy)
        session.command("record", dataset="object_drag", task="Hold", initial_positions={})
        assert session.snapshot()["object_positions"]["yellow_ball"] == moved["position"][:2]
        deadline = time.monotonic() + 5
        while session.snapshot()["frames"] < 3:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        session.command("save")
        assert session.command("reset")["object_positions"] == {}
        with pytest.raises(RuntimeError):
            session.command("pick_object", frame_id=frame, x=start[0], y=start[1])
    finally:
        session.close()

    dataset = LeRobotDataset("local/object_drag", root=tmp_path / "object_drag", video_backend="pyav")
    image = (dataset[0]["observation.images." + camera].permute(1, 2, 0) * 255).numpy()
    first_center = ball_center(image) / 224
    np.testing.assert_allclose(first_center, [xy["x"], xy["y"]], atol=0.018)


def test_ball_in_box_requires_a_grasp_before_a_stable_landing(urdf):
    import mujoco

    with DualO6Mujoco(
        DualO6MujocoConfig(urdf_path=urdf, width=48, height=48, scene="ball_in_box")
    ) as robot:
        model, data = robot.model, robot.data
        ball = model.geom("yellow_ball_geom").id
        assert model.geom_size[ball, 0] == pytest.approx(0.03)
        assert model.body_mass[model.geom_bodyid[ball]] == pytest.approx(0.2)
        target = data.body("target_box").xpos
        joint = model.joint("yellow_ball_free").id
        start = model.jnt_qposadr[joint]
        # A ball dropped directly into the box comes to rest but has no pickup or delivery history.
        data.qpos[start : start + 3] = target + [0, 0, 0.15]
        mujoco.mj_forward(model, data)
        obs = robot.get_observation()
        commands = {name: obs[name] for name in robot.action_features}
        for _ in range(60):
            robot.send_action(commands)
        score = robot.task_status
        assert np.linalg.norm(data.xpos[model.geom_bodyid[ball], :2] - target[:2]) < 0.005
        assert not any(score[stage] for stage in ("grasped", "lifted", "transported", "released", "success"))


@pytest.mark.parametrize(("scene", "diameter"), [("ball_in_box", 0.060), ("durian_in_box", 0.082)])
def test_fixed_fixture_pickup_and_release(urdf, scene, diameter):
    import mujoco

    from linker_lerobot.robots.dual_o6_scene import load_model, reset_scene
    from linker_lerobot.sim_workbench.ball_motion import BallMotion, run_ball_baseline
    from linker_lerobot.sim_workbench.ball_task import BallInBoxScore

    box_model = load_model(urdf, scene=scene)
    data = mujoco.MjData(box_model)
    reset_scene(box_model, data)
    score = BallInBoxScore(box_model, data)
    assert 2 * score.radius == pytest.approx(diameter)
    if scene == "durian_in_box":
        assert len(score.contact_geoms) > 1
        assert np.all(box_model.geom_condim[score.colliders] == 6)
        assert box_model.body_mass[score.ball_body] == pytest.approx(0.2)
        initial_xy = data.body("yellow_ball").xpos[:2].copy()
        mujoco.mj_step(box_model, data, nstep=2000)
        np.testing.assert_allclose(data.body("yellow_ball").xpos[:2], initial_xy, atol=0.0001)
        reset_scene(box_model, data)
    tabletop = box_model.geom("workstation/collision/StaticCollision/TabletopAuthority")
    surface = data.geom_xpos[tabletop.id] + [0, 0, tabletop.size[2]]
    np.testing.assert_allclose(data.body("target_box").xpos, surface, atol=1e-9)
    ball = data.body("yellow_ball").xpos.copy()
    wall = box_model.geom("target_box_wall_y_min")
    assert ball[1] + score.radius < data.geom_xpos[wall.id, 1] - wall.size[1]
    camera_right = data.camera("base_0_rgb").xmat.reshape(3, 3)[:, 0]
    assert (ball - surface) @ camera_right > score.radius

    motion = BallMotion(box_model, data, on_step=lambda: score.update(data))
    run_ball_baseline(motion, data.body("yellow_ball").xpos.copy(), score.center, score.rim_z)
    assert score.success
    assert score.released and score.transported
    assert score.peak_hold_s >= 1
    assert score.settled_s >= 1

    resting_point = data.body("yellow_ball").xpos.copy()
    motion.wait(8)
    assert score.success and score.settled_s >= 9
    assert np.linalg.norm(data.body("yellow_ball").xpos - resting_point) < 0.001
    assert np.linalg.norm(data.qvel[score.ball_dof : score.ball_dof + 3]) < 1e-5
