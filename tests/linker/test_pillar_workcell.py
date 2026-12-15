"""Workcells with translated mounts and separately exported left and right hands."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from linker_lerobot.robots.dual_o6_scene import (
    JOINT_NAMES,
    _mesh_aliases,
    _workstation_offset,
    load_model,
    reset_scene,
)
from linker_lerobot.sim_workbench.ball_task import BallInBoxScore


def test_mesh_aliases_preserve_repeated_references_within_one_hand():
    files = ["left/palm.STL", "right/palm.STL", "right/palm.STL", "link.obj"]
    root = ET.Element("robot")
    meshes = [ET.SubElement(root, "mesh", filename=name) for name in files]
    aliases = _mesh_aliases(root)
    names = [Path(mesh.get("filename")).stem for mesh in meshes]
    assert names[0] != names[1] == names[2]
    assert aliases == {names[1]: "right/palm.STL"}
    assert names[3] == "link"


def test_table_mount_accumulates_fixed_offsets():
    mujoco = pytest.importorskip("mujoco")
    spec = mujoco.MjSpec()
    pillar = spec.worldbody.add_body(pos=(0.1, -0.2, 1.25))
    station = pillar.add_body(pos=(0.2, 0, -0.05))
    top = station.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.5, 0.3, 0.002))
    np.testing.assert_allclose(_workstation_offset(spec, top), [0.3, -0.2, 1.2])
    pillar.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE)
    with pytest.raises(ValueError, match="fixed"):
        _workstation_offset(spec, top)


@pytest.mark.parametrize("scene", ["ball_in_box", "durian_in_box"])
def test_pillar_workcell(scene):
    mujoco = pytest.importorskip("mujoco")
    from linker_lerobot.sim_workbench.ball_motion import BallMotion, run_ball_baseline

    if not os.environ.get("LINKER_SIM_PILLAR_URDF"):
        pytest.skip("Set LINKER_SIM_PILLAR_URDF to the Pillar180 O6 asset")
    path = Path(os.environ["LINKER_SIM_PILLAR_URDF"])
    original = path.read_bytes()
    config = Path(__file__).resolve().parents[2] / "configs/simulation/pillar180_o6.toml"
    model = load_model(path, workcell=config, scene=scene)
    data = mujoco.MjData(model)
    reset_scene(model, data)
    assert path.read_bytes() == original
    assert model.nmesh == len({m.get("filename") for m in ET.fromstring(original).iter("mesh")}) + (
        scene == "durian_in_box"
    )
    assert [model.actuator(i).name for i in range(model.nu)] == list(JOINT_NAMES)
    assert model.neq == 10
    assert model.ncam == 3
    table = model.geom("workstation/collision/StaticCollision/TabletopAuthority")
    top = data.geom_xpos[table.id, 2] + table.size[2]
    assert top == pytest.approx(0.7715)
    assert data.body("target_box").xpos[2] == pytest.approx(top)
    ball = model.geom("yellow_ball_geom")
    assert top <= data.geom_xpos[ball.id, 2] - ball.size[0] + 1e-9 < top + 0.003
    score = BallInBoxScore(model, data)
    assert "middle" in score.hand.values()
    assert model.body("rh_middle_distal").id != model.body("lh_middle_distal").id
    motion = BallMotion(model, data, on_step=lambda: score.update(data))
    run_ball_baseline(motion, score.ball_xyz, score.center, score.rim_z)
    assert score.success, score.status


def test_pillar_station_demo_after_idle(tmp_path, monkeypatch):
    if not os.environ.get("LINKER_SIM_PILLAR_URDF"):
        pytest.skip("Set LINKER_SIM_PILLAR_URDF to the Pillar180 O6 asset")
    import draccus

    from linker_lerobot.recording import Session, SessionConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig
    from linker_lerobot.teleoperators.keyboard_arm_hand import LinkerKeyboardTeleopConfig

    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", str(tmp_path))
    config = draccus.decode(
        LinkerArmHandRobotConfig,
        {
            "side": "both",
            "simulation": {
                "urdf_path": os.environ["LINKER_SIM_PILLAR_URDF"],
                "workcell": str(Path(__file__).resolve().parents[2] / "configs/simulation/pillar180_o6.toml"),
            },
            "publish_descriptor": False,
            "publish_unified_joint_topics": False,
            **{f"{side}_{kind}": {"type": "mujoco"} for side in ("left", "right") for kind in ("arm", "hand")},
        },
    )
    session = Session(
        SessionConfig(
            robot=config,
            teleop=LinkerKeyboardTeleopConfig(sides=["right", "left"], switchable_sides=True, mock_events=True),
            data_root=tmp_path,
            mode="direct",
            use_videos=False,
        )
    )
    try:
        session._connect()
        session.status.state = "teleop"
        for _ in range(90):
            session._tick()
        world = session.robot.simulation
        world.start_demo()
        for _ in range(400):
            session._tick()
            if not world.demo_active:
                break
        assert world.demo_status["result"]["success"], world.demo_status
    finally:
        session._disconnect()
