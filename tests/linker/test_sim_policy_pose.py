"""The selected workcell pose must reach frame zero and the first PI05 state."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("base", [False, True])
def test_reset_precedes_first_render_and_policy_input(monkeypatch, tmp_path, base):
    from linker_lerobot import robots
    from linker_lerobot.sim_workbench import pi05

    names = ["right_arm.r_joint_1.pos", "left_arm.l_joint_1.pos"]
    calls = []

    class Robot:
        action_features = dict.fromkeys(names, float)
        action_limits = dict.fromkeys(names, (-2, 2))
        data = SimpleNamespace(time=0)

        def __init__(self, config):
            self.config = config
            self.positions = dict.fromkeys(names, 0.0)
            self.object_xy = [0.59, 0.58]

        def connect(self):
            pass

        def disconnect(self):
            pass

        def reset(self, positions):
            calls.append("reset")
            self.positions.update(positions)
            self.object_xy = [0.59, 0.58]

        def get_observation(self):
            calls.append("observation")
            return {**self.positions, "cam": np.zeros((2, 2, 3), np.uint8), "object_xy": self.object_xy}

        def send_action(self, targets):
            return targets

    features = {"image": SimpleNamespace(shape=(3, 2, 2))}
    model = SimpleNamespace(
        config=SimpleNamespace(
            chunk_size=1,
            output_features={"action": SimpleNamespace(shape=(2,))},
            image_features=features,
            dtype="float32",
        ),
        predict_action_chunk=lambda batch: torch.zeros((1, 1, 2)),
    )

    def prepare(args, robot):
        return model, lambda obs: obs, lambda action: action, names, names, {"image": "cam"}

    def restore(robot, positions):
        calls.append("restore_objects")
        robot.object_xy = positions["yellow_ball"]
        return {"yellow_ball": robot.object_xy.copy()}

    monkeypatch.setattr(pi05, "restore_object_positions", restore)
    monkeypatch.setattr(robots, "DualO6Mujoco", Robot)
    monkeypatch.setattr(pi05, "prepare", prepare)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    pose = {"name": "custom", "positions": {names[0]: 1.5}}
    args = SimpleNamespace(
        seed=0,
        dataset_info=None,
        base_probe=base,
        steps=1,
        chunk_steps=1,
        urdf=tmp_path / "workcell.urdf",
        checkpoint=tmp_path,
        task="test",
        initial_pose=pose,
        object_positions={"yellow_ball": [0.47, 0.56]},
    )
    frames = []
    report = pi05.rollout(
        args, on_frame=lambda obs, tick, ms: frames.append((tick, obs[names[0]], obs["object_xy"]))
    )
    assert calls[:3] == ["reset", "restore_objects", "observation"]
    assert frames[0] == (0, 1.5, [0.47, 0.56])
    assert report["initial_object_positions"] == report["object_positions"] == args.object_positions
    assert report["initial_pose"] == pose
    measured = {names[0]: 1.5, names[1]: 0.0}
    assert report["initial_positions_rad"] == measured
    first = report["first_policy_input_state"]
    assert first["joint_positions_rad"] == measured
    expected = [0.75] + [0.0] * 31 if base else [1.5, 0.0]
    assert first["preprocessor_input"] == expected
    assert first["processed_state"] == expected


@pytest.mark.parametrize("base,with_preview", [(False, True), (False, False), (True, False)])
def test_finger_feedback_captures_each_executed_row(monkeypatch, tmp_path, base, with_preview):
    from linker_lerobot.sim_workbench import pi05

    index = "right_hand.index_mcp_pitch.pos"
    thumb = "right_hand.thumb_cmc_pitch.pos"
    held = "left_hand.index_mcp_pitch.pos"
    features = dict.fromkeys((index, thumb, held), float)

    class Robot:
        action_features = features
        action_limits = dict.fromkeys(features, (-1, 1))
        config = SimpleNamespace(fps=30, height=4, width=4)
        data = SimpleNamespace(time=0.0)

        def __init__(self):
            self.positions = dict.fromkeys(features, 0.0)
            self.frames = 0

        def get_observation(self):
            self.frames += 1
            return dict(self.positions)

        def get_joint_positions(self):
            return dict(self.positions)

        def send_action(self, targets):
            applied = {name: float(np.clip(v, -1, 1)) for name, v in targets.items()}
            self.positions = {name: v * 0.5 for name, v in applied.items()}
            self.positions[held] = -0.01  # A held servo can move under load.
            return applied

    # The policy emits thumb before index. The middle command is clipped. The final returns to zero.
    policy = SimpleNamespace(
        config=SimpleNamespace(
            chunk_size=3, output_features={"action": SimpleNamespace(shape=(2,))}, dtype="float32"
        ),
        predict_action_chunk=lambda batch: torch.tensor([[[0.5, 0.0], [2.0, -0.25], [0.0, 0.0]]]),
    )
    monkeypatch.setattr(
        pi05,
        "prepare",
        lambda args, robot: (
            policy,
            lambda obs: obs,
            lambda action: action,
            list(features),
            [thumb, index],
            {},
        ),
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    robot = Robot()
    args = SimpleNamespace(
        seed=0,
        steps=3,
        chunk_steps=3,
        base_probe=base,
        single_probe=False,
        task="test",
        checkpoint=tmp_path,
        dataset_info=None,
    )
    report = pi05.run(args, robot, (lambda *_: None) if with_preview else None)
    joints = report["finger_motion"]
    assert robot.frames == (4 if with_preview else 2)
    assert joints[thumb]["control"] == ("hold" if base else "policy")
    assert joints[thumb]["measured_final_rad"] == 0
    assert joints[thumb]["max_measured_excursion_rad"] == (0 if base else 0.5)
    assert joints[thumb]["applied_range_rad"] == [0, 0 if base else 1.0]
    assert joints[thumb]["clipped_steps"] == (0 if base else 1)
    assert joints[index]["measured_range_rad"] == [0 if base else -0.125, 0]
    assert joints[held]["control"] == "hold"
    assert joints[held]["applied_range_rad"] == [0, 0]
    assert joints[held]["measured_range_rad"] == [-0.01, 0]
