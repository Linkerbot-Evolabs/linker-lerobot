"""Native-controller integration contracts, without ROS nodes or robot connections."""

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np
import pytest

from lerobot.robots.config import RobotConfig
from lerobot.teleoperators.config import TeleoperatorConfig
from linker_lerobot.pico.servo_config import model_fingerprint, validate_servo_session
from linker_lerobot.processor import EEDeltaToJointsStep, find_step, make_linker_processors
from linker_lerobot.robots import LinkerArmHandRobot, NoneHandConfig
from linker_lerobot.robots.arm.base import ArmState
from linker_lerobot.robots.arm.pico_servo import PicoServoArmBackend
from linker_lerobot.ros2.context import Ros2Context

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def forbid_devices(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Native controller unit tests must not connect ROS/hardware")

    monkeypatch.setattr(Ros2Context, "acquire", forbidden)
    monkeypatch.setattr(LinkerArmHandRobot, "connect", forbidden)


@pytest.fixture
def configs():
    data = json.loads(
        (ROOT / "configs/teleop/ar507_o6_right_pico_no_camera_servo.json")
        .read_text()
        .replace("@PROJECT_ROOT@", str(ROOT))
    )
    robot = draccus.decode(RobotConfig, data["robot"])
    robot.hand = NoneHandConfig()
    teleop = draccus.decode(TeleoperatorConfig, data["teleop"])
    return robot, teleop


def test_native_configuration_refuses_conflicting_owners(configs):
    robot, teleop = configs
    validate_servo_session(robot, teleop)
    with pytest.raises(ValueError, match="ownership"):
        validate_servo_session(robot, teleop, policy=True)
    teleop.arm_control_backend = "python_ik"
    with pytest.raises(ValueError, match="every arm"):
        validate_servo_session(robot, teleop)


def test_python_dispatch_uses_accepted_command_not_requested_target(configs):
    cfg, _ = configs
    robot = LinkerArmHandRobot(cfg)
    robot._connected = True
    arm = robot.arms["right"]
    q = np.linspace(0.1, 0.7, 7)
    arm.read_state = lambda: ArmState(q=q, dq=None, effort=None, stamp_ns=1, age_s=0)
    accepted = {f"right_arm.{j}.pos": float(q[i] + 0.001) for i, j in enumerate(arm.joint_names)}
    entry = {
        "source": "native_pico_accepted",
        "sequence": 23,
        "command_time_ns": 1234,
        "sent": list(accepted.values()),
        "dispatched": True,
    }
    arm.accepted_snapshot = lambda: (accepted, entry)
    pipeline, _, _ = make_linker_processors(robot)
    assert find_step(pipeline, EEDeltaToJointsStep)._models == {}
    # write_targets() deliberately raises: even extreme Python targets must not reach it.
    sent = robot.send_action(dict.fromkeys(accepted, 999.0))
    assert sent == accepted
    assert robot.last_dispatch["right_arm"]["sequence"] == 23
    assert robot.last_dispatch["right_arm"]["command_time_ns"] == 1234


def test_native_snapshot_rejects_other_session_and_stale_stream(configs):
    cfg, _ = configs
    arm = PicoServoArmBackend(cfg.arm, "right")
    arm._session_id = "ours"
    arm._accepted = SimpleNamespace(
        get=lambda: SimpleNamespace(value=SimpleNamespace(session_id="other")), age_s=lambda: 0
    )
    with pytest.raises(RuntimeError, match="session mismatch"):
        arm.accepted_snapshot()
    arm._accepted.age_s = lambda: 0.3
    with pytest.raises(RuntimeError, match="expired"):
        arm.accepted_snapshot()


def test_native_configure_preserves_effective_side_mapping(configs, monkeypatch):
    from rokae_control_msgs.srv import ConfigurePicoServo

    from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop

    cfg, teleop = configs
    teleop.yaw_offset_deg = 33
    from linker_lerobot.teleoperators.pico.config import PicoSideConfig

    teleop.side_overrides["right"] = PicoSideConfig(rotation_kp=30)
    arm = PicoServoArmBackend(cfg.arm, "right")
    calls = []
    arm._call = lambda request: (
        calls.append(request)
        or ConfigurePicoServo.Response(
            success=True,
            control_hz=100.0,
            protocol_version=2,
            control_mode="position",
            control_profile_fingerprint="",
            control_profile_applied=True,
        )
    )
    arm.configure_servo(teleop, "session")
    request = calls[0]
    assert request.rotation_kp == 30
    expected, _ = LinkerPicoTeleop(teleop)._rotations["right"]
    np.testing.assert_allclose(np.asarray(request.xr_to_robot).reshape(3, 3), expected)
    assert request.model_fingerprint == model_fingerprint(
        cfg.arm.urdf_path, cfg.arm.ee_frame, cfg.arm.joint_names
    )
    assert arm._session_id == "session"


def test_preset_copy_keeps_original_motion_limits_and_adds_accepted_topics():
    source = json.loads((ROOT / "configs/teleop/ar507_o6_dual_pico.json").read_text())
    before = json.dumps(source)
    result = load_script("prepare_pico_servo").native_preset(source)
    assert json.dumps(source) == before
    assert result["fps"] == 30
    assert result["teleop"]["control_hz"] == 100
    assert result["teleop"]["side_overrides"] == source["teleop"]["side_overrides"]
    for side in ("left", "right"):
        assert result["robot"][f"{side}_arm"]["type"] == "ros2_pico_servo"
        assert f"/{side}_arm_controller/accepted" in result["recording"]["ros_topics"]


def test_native_driver_spec_and_model_match(tmp_path):
    config = {
        "urdf_path": str(ROOT / "src/linker_lerobot/assets/ar507_dual_driver.urdf"),
        "update_rate": 100,
        "interpolate_from_desired_state": True,
        "arms": {"left": {}, "right": {}},
    }
    path = tmp_path / "arm.json"
    path.write_text(json.dumps(config))
    run_arm = load_script("run_arm")
    xml, params = run_arm.build_spec(
        path, mock=True, pico_preset=ROOT / "configs/teleop/ar507_o6_dual_pico_no_camera_servo.json"
    )
    assert "linker_pico_servo/MockSystem" in xml
    assert "rokae_hardware/RokaeHardware" not in xml
    for side in ("left", "right"):
        assert (
            params["controller_manager"]["ros__parameters"][f"{side}_arm_controller"]["type"]
            == "linker_pico_servo/PicoServoController"
        )
        assert params[f"{side}_arm_controller"]["ros__parameters"]["control_hz"] == 100
    config["update_rate"] = 30
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="update_rate"):
        run_arm.build_spec(
            path, mock=True, pico_preset=ROOT / "configs/teleop/ar507_o6_dual_pico_no_camera_servo.json"
        )


def test_timing_report_does_not_count_duplicate_acknowledgements():
    module = load_script("pico_servo_probe")
    rows = [
        {
            "side": "right",
            "session_id": "s",
            "sequence": i,
            "input_timestamp_ns": i,
            "ready": True,
            "enabled": True,
            "period_ms": 10,
            "input_to_accept_ms": 20,
        }
        for i in range(1, 11)
    ]
    report = module.summarize(rows + rows)
    assert report["samples"] == 10
    assert report["unique_inputs"] == 10
    assert report["timing_targets_met"]
    rows[-1]["input_to_accept_ms"] = 80
    assert not module.summarize(rows)["timing_targets_met"]


def test_native_fault_requires_input_neutral_before_reengagement(configs):
    from linker_lerobot.teleoperators.pico.teleop_pico import LinkerPicoTeleop

    _, cfg = configs
    teleop = LinkerPicoTeleop(cfg)
    teleop._waiting_for_reengage = False
    teleop._engaged["right"] = True
    teleop.invalidate_input("native control loop stalled")
    assert teleop._waiting_for_reengage
    assert not teleop._engaged["right"]
    assert teleop.status["input_fault"] == "native control loop stalled"


def test_native_readonly_observation_does_not_require_a_control_owner(configs):
    robot, _ = configs
    validate_servo_session(robot, None, observe_only=True)
    with pytest.raises(ValueError, match="every arm"):
        validate_servo_session(robot, None)


def test_rotation_gain_defaults_and_side_inheritance():
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig, PicoSideConfig

    assert LinkerPicoTeleopConfig().side_config("right").rotation_kp == 6
    cfg = LinkerPicoTeleopConfig(rotation_kp=15, side_overrides={"right": PicoSideConfig(rotation_kp=30)})
    assert cfg.side_config("right").rotation_kp == 30
    assert cfg.side_config("left").rotation_kp == 15


@pytest.mark.parametrize("gain", [0, -1, 60.01, float("inf"), float("nan")])
@pytest.mark.parametrize("side_override", [False, True])
def test_invalid_rotation_gain_is_rejected(gain, side_override):
    from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig, PicoSideConfig

    kwargs = (
        {"side_overrides": {"right": PicoSideConfig(rotation_kp=gain)}}
        if side_override
        else {"rotation_kp": gain}
    )
    with pytest.raises(ValueError, match="rotation_kp"):
        LinkerPicoTeleopConfig(**kwargs)


def test_rotation_preset_only_changes_requested_response_settings():
    source = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico_servo.json").read_text())
    source["teleop"]["input_bindings"]["right"]["primary"] = "primitive:named_pose:grasp_the_cube"
    source["teleop"]["input_bindings"]["right"]["secondary_long"] = (
        "primitive:named_pose:grasp_the_water_bottle"
    )
    source["teleop"]["side_overrides"] = {"right": {"rotation_scale": 0.6, "angular_speed_rad_s": 0.06}}
    before = copy.deepcopy(source)
    result = load_script("prepare_pico_servo").native_preset(
        source,
        angular_speed=0.4,
        rotation_kp=30,
        name="real_right_o6_threecam_pico_servo_rot_fast",
    )
    assert source == before
    assert result["name"] == "real_right_o6_threecam_pico_servo_rot_fast"
    assert result["robot"] == source["robot"]
    assert result["fps"] == source["fps"]
    teleop = result["teleop"]
    assert teleop["input_bindings"] == source["teleop"]["input_bindings"]
    teleop["side_overrides"]["right"].pop("rotation_kp")
    teleop["side_overrides"]["right"]["angular_speed_rad_s"] = source["teleop"]["side_overrides"]["right"][
        "angular_speed_rad_s"
    ]
    assert teleop == source["teleop"]


def test_named_rotation_preset_cli_reads_saved_bindings_and_refuses_overwrite(tmp_path):
    source = json.loads((ROOT / "configs/teleop/ar507_o6_right_pico_servo.json").read_text())
    source["teleop"]["input_bindings"]["right"]["primary"] = "primitive:named_pose:grasp_the_cube"
    (tmp_path / "presets.json").write_text(json.dumps([source]))
    output = tmp_path / "fast.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/prepare_pico_servo.py"),
        "--data-root",
        str(tmp_path),
        "--source-preset",
        source["name"],
        "--output",
        str(output),
        "--angular-speed",
        ".4",
        "--rotation-kp",
        "30",
        "--name",
        "fast",
    ]
    first = subprocess.run(command, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    saved = json.loads(output.read_text())
    assert saved["name"] == "fast"
    assert saved["teleop"]["side_overrides"]["right"]["rotation_kp"] == 30
    assert saved["teleop"]["input_bindings"] == source["teleop"]["input_bindings"]
    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode != 0
    assert json.loads(output.read_text()) == saved


def test_rotation_diagnostics_preserve_native_gain_speeds_and_limits(configs):
    from rokae_control_msgs.msg import PicoServoState

    cfg, _ = configs
    arm = PicoServoArmBackend(cfg.arm, "right")
    msg = PicoServoState(
        rotation_kp=30.0,
        effective_rotation_kp=25.0,
        requested_angular_speed_rad_s=0.6,
        commanded_angular_speed_rad_s=0.35,
        rotation_speed_limited=True,
        rotation_lead_limited=True,
        rotation_gain_limited=True,
        joint_limited=True,
        sequence=42,
    )
    arm._accepted = SimpleNamespace(get=lambda: SimpleNamespace(value=msg), age_s=lambda: 0.01)
    diag = arm.diagnostics()
    assert diag["sequence"] == 42
    assert diag["rotation_kp"] == 30
    assert diag["effective_rotation_kp"] == 25
    assert diag["requested_angular_speed_rad_s"] == 0.6
    assert diag["commanded_angular_speed_rad_s"] == 0.35
    for key in ("rotation_speed_limited", "rotation_lead_limited", "rotation_gain_limited", "joint_limited"):
        assert diag[key]


def test_rotation_probe_aggregates_gain_and_constraint_flags():
    module = load_script("pico_servo_probe")
    rows = [
        {
            "side": "right",
            "session_id": "s",
            "sequence": i,
            "rotation_kp": 30.0,
            "requested_angular_speed_rad_s": 0.6,
            "commanded_angular_speed_rad_s": 0.35,
            "rotation_speed_limited": True,
            "rotation_lead_limited": i == 1,
            "joint_limited": False,
        }
        for i in (1, 2)
    ]
    report = module.summarize(rows)
    assert report["rotation_kp_values"] == [30.0]
    assert report["rotation_limits"]["rotation_speed_limited"] == 2
    assert report["rotation_limits"]["rotation_lead_limited"] == 1
    assert report["rotation_limits"]["joint_limited"] == 0
