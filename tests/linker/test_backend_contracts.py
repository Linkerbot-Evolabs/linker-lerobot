"""Hardware-free acceptance of the public backend lifecycle and schema contract."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from linker_lerobot.robots import LinkerArmHandRobot, LinkerArmHandRobotConfig, register_arm_backend
from linker_lerobot.robots.arm import make_arm_backend
from linker_lerobot.robots.arm.base import ArmBackend
from linker_lerobot.robots.arm.mock import MockArmBackend
from linker_lerobot.robots.arm.so101_wrapper import SO101ArmBackend
from linker_lerobot.robots.config import (
    ArmConfig,
    MockArmConfig,
    Ros2JointStateArmConfig,
    Ros2JointTrajectoryArmConfig,
    Ros2PicoServoArmConfig,
    SO101ArmConfig,
)
from linker_lerobot.robots.linker_arm_hand import CalibrationRequiredError
from linker_lerobot.robots.registry import BackendRegistry


@ArmConfig.register_subclass("test_calibration_contract")
@dataclass(kw_only=True)
class CalibratedArmConfig(MockArmConfig):
    n_joints: int = 2


class CalibratedArm(MockArmBackend):
    def __init__(self, config, side):
        super().__init__(config, side)
        self.ready = False
        self.connect_flags = []
        self.reads = self.writes = self.calibrations = 0

    def connect(self, ctx=None, *, calibrate=True):
        self.connect_flags.append(calibrate)
        super().connect(ctx, calibrate=calibrate)
        if calibrate:
            self.calibrate()

    @property
    def is_calibrated(self):
        return self.ready

    def calibrate(self):
        self.calibrations += 1
        self.ready = True

    def read_state(self):
        self.reads += 1
        if not self.ready:
            raise RuntimeError("Normalization requires calibration")
        return super().read_state()

    def write_targets(self, target):
        self.writes += 1
        return super().write_targets(target)


register_arm_backend(CalibratedArmConfig, CalibratedArm)


def make_robot(tmp_path, arm=None, **kwargs):
    return LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            arm=arm or CalibratedArmConfig(),
            calibration_dir=tmp_path,
            publish_descriptor=False,
            publish_unified_joint_topics=False,
            **kwargs,
        )
    )


def test_standard_calibration_sequence_never_reads_or_writes_uncalibrated_state(tmp_path):
    robot = make_robot(tmp_path)
    arm = robot.arms["right"]
    robot.connect(calibrate=False)
    try:
        assert robot.is_connected and not robot.is_calibrated
        assert arm.connect_flags == [False] and arm.reads == arm.writes == arm.calibrations == 0
        for operation in (
            robot.get_observation,
            lambda: robot.send_action(dict.fromkeys(robot.action_features, 0)),
        ):
            with pytest.raises(CalibrationRequiredError):
                operation()
        assert arm.reads == arm.writes == 0
        robot.calibrate()
        assert robot.is_calibrated and arm.calibrations == 1
        assert set(robot.get_observation()) == set(robot.observation_features)
        robot.send_action(dict.fromkeys(robot.action_features, 0))
        assert arm.writes == 1
    finally:
        robot.disconnect()
    assert not robot.is_connected


def test_default_connection_still_calibrates_once(tmp_path):
    robot = make_robot(tmp_path)
    try:
        robot.connect()
        assert robot.is_calibrated
        assert robot.arms["right"].connect_flags == [True]
        assert robot.arms["right"].calibrations == 1
    finally:
        robot.disconnect()


def test_so101_forwards_calibration_and_reports_actual_state():
    arm = SO101ArmBackend.__new__(SO101ArmBackend)
    ArmBackend.__init__(arm, SO101ArmConfig(port="unused"), "right")
    calls = []
    arm._follower = SimpleNamespace(
        is_connected=True,
        is_calibrated=False,
        connect=lambda **kw: calls.append(("connect", kw)),
        calibrate=lambda: calls.append(("calibrate", {})),
        configure=lambda: calls.append(("configure", {})),
    )
    arm.connect(calibrate=False)
    assert calls == [("connect", {"calibrate": False})]
    assert not arm.is_calibrated
    arm._follower.is_calibrated = True
    assert arm.is_calibrated
    arm.calibrate()
    assert [name for name, _ in calls] == ["connect", "calibrate", "configure"]


@pytest.mark.parametrize(
    "config", [Ros2JointStateArmConfig(), Ros2JointTrajectoryArmConfig(), Ros2PicoServoArmConfig()]
)
def test_ros_arm_requires_schema_before_any_connection(config):
    with pytest.raises(ValueError, match="linker-lerobot-check --discover-joints"):
        make_arm_backend(config, "right")


def test_feature_schema_is_stable_and_returned_dictionaries_are_independent(tmp_path):
    robot = make_robot(tmp_path, MockArmConfig(n_joints=2))
    actions, observations = robot.action_features, robot.observation_features
    robot.action_features.clear()
    robot.observation_features.clear()
    for _ in range(2):
        robot.connect(calibrate=False)
        try:
            assert robot.action_features == actions
            assert robot.observation_features == observations
            assert set(robot.get_observation()) == set(observations)
        finally:
            robot.disconnect()
    assert robot.action_features == actions


def test_changed_backend_schema_is_rejected_before_dispatch(tmp_path, monkeypatch):
    robot = make_robot(tmp_path, MockArmConfig(n_joints=2))
    robot.connect()
    writes = []
    monkeypatch.setattr(robot.arms["right"], "write_targets", lambda q: writes.append(q))
    robot.arms["right"].joint_names.reverse()
    try:
        with pytest.raises(ValueError, match="changed its declared joint schema"):
            robot.send_action(dict.fromkeys(robot.action_features, 0.01))
        assert writes == []
    finally:
        robot.disconnect()


def test_registry_does_not_fall_back_to_parent_config_and_rejects_collisions():
    registry = BackendRegistry(ArmConfig, ArmBackend)
    registry.register(MockArmConfig, MockArmBackend)
    with pytest.raises(ValueError, match="exact config type"):
        registry.make(CalibratedArmConfig(), "right")
    registry.register(CalibratedArmConfig, CalibratedArm)
    assert isinstance(registry.make(CalibratedArmConfig(), "right"), CalibratedArm)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(CalibratedArmConfig, MockArmBackend)
    registry = BackendRegistry(ArmConfig, ArmBackend)
    registry.register(MockArmConfig, lambda *_: object())
    with pytest.raises(TypeError, match="must return ArmBackend"):
        registry.make(MockArmConfig(), "right")


def test_feedback_registration_replaces_previous_callback(tmp_path):
    robot = make_robot(tmp_path, MockArmConfig(n_joints=2))
    old, current = [], []
    robot.set_dispatch_feedback(old.append)
    robot.set_dispatch_feedback(current.append)
    robot.connect()
    try:
        robot.send_action(dict.fromkeys(robot.action_features, 0.01))
        assert len(current) == 1 and old == []
        robot.set_dispatch_feedback(None)
        robot.send_action(dict.fromkeys(robot.action_features, 0.01))
        assert len(current) == 1
    finally:
        robot.disconnect()


def test_partial_connection_failure_disconnects_the_other_arm(tmp_path, monkeypatch):
    robot = LinkerArmHandRobot(
        LinkerArmHandRobotConfig(
            side="both",
            left_arm=CalibratedArmConfig(),
            right_arm=CalibratedArmConfig(),
            calibration_dir=tmp_path,
            publish_descriptor=False,
            publish_unified_joint_topics=False,
        )
    )

    def fail_connect(ctx=None, *, calibrate=True):
        raise RuntimeError("transport failure")

    monkeypatch.setattr(robot.arms["right"], "connect", fail_connect)
    with pytest.raises(RuntimeError, match="transport failure"):
        robot.connect()
    assert not robot.is_connected
    assert all(not arm.is_connected and arm.writes == 0 for arm in robot.arms.values())


def test_failed_calibration_keeps_command_gate_closed(tmp_path, monkeypatch):
    robot = make_robot(tmp_path)
    robot.connect(calibrate=False)

    def fail_calibration():
        raise RuntimeError("calibration interrupted")

    monkeypatch.setattr(robot.arms["right"], "calibrate", fail_calibration)
    try:
        with pytest.raises(RuntimeError, match="calibration interrupted"):
            robot.calibrate()
        with pytest.raises(CalibrationRequiredError):
            robot.send_action(dict.fromkeys(robot.action_features, 0))
        assert robot.arms["right"].writes == 0
    finally:
        robot.disconnect()


def test_validation_lanes_cancel_only_their_own_requests(tmp_path):
    from concurrent.futures import Future

    from linker_lerobot.robots.target_validation import PendingValidation, ValidationLane

    robot = make_robot(tmp_path, MockArmConfig(n_joints=2))
    validator = robot.target_validator
    first, second = ValidationLane(), ValidationLane()
    futures = [Future(), Future()]
    for lane, future in zip((first, second), futures, strict=True):
        lane.pending = PendingValidation(0, [], frozenset(), [(future, "request", "profile", None)])
        lane.wait_started = 1.0
    with validator.use_lane(first):
        validator.cancel()
    assert futures[0].cancelled() and not futures[1].cancelled()
    assert first.pending is None and second.pending is not None
    assert second.wait_started == 1.0
    assert validator.lane is validator.default_lane
    assert validator.snapshot()["pending"] is False
    assert "_pending_validated_targets" not in vars(robot)


def test_pico_config_uses_its_exact_backend_before_connection():
    from linker_lerobot.robots.arm.pico_servo import PicoServoArmBackend

    arm = make_arm_backend(Ros2PicoServoArmConfig(joint_names=[f"j{i}" for i in range(7)]), "right")
    assert isinstance(arm, PicoServoArmBackend)
    assert arm.native_control is arm
    assert not arm.is_connected


@pytest.mark.parametrize("change", ["add", "remove", "reorder"])
def test_camera_topology_changes_reject_observation_and_dispatch_before_writes(tmp_path, monkeypatch, change):
    from linker_lerobot.cameras.synthetic import SyntheticCamera, SyntheticCameraConfig

    robot = make_robot(
        tmp_path,
        MockArmConfig(n_joints=2),
        cameras={"front": SyntheticCameraConfig(), "wrist": SyntheticCameraConfig()},
    )
    robot.connect()
    writes = []
    monkeypatch.setattr(robot.arms["right"], "write_targets", lambda q: writes.append(q))
    original = robot.cameras.copy()
    if change == "add":
        robot.cameras["extra"] = SyntheticCamera(SyntheticCameraConfig())
    elif change == "remove":
        robot.cameras.pop("front")
    else:
        robot.cameras = dict(reversed(list(robot.cameras.items())))
    try:
        with pytest.raises(ValueError, match="Camera topology changed"):
            robot.get_observation()
        with pytest.raises(ValueError, match="Camera topology changed"):
            robot.send_action(dict.fromkeys(robot.action_features, 0.01))
        assert writes == []
    finally:
        robot.cameras = original
        robot.disconnect()


def test_cameras_connect_concurrently_and_aggregate_failures(tmp_path, monkeypatch):
    """Camera warmups overlap; one failure reports the camera and leaves nothing connected."""
    from linker_lerobot.cameras.synthetic import SyntheticCameraConfig

    robot = make_robot(
        tmp_path,
        MockArmConfig(n_joints=2),
        cameras={"front": SyntheticCameraConfig(), "wrist": SyntheticCameraConfig()},
    )
    started, release = [], __import__("threading").Event()

    def staged_connect(name, *, fail=False):
        def connect(cam, warmup=True):
            started.append(name)
            assert release.wait(2.0)
            if fail:
                raise RuntimeError(f"{name} link down")
            type(cam)._connected = True

        return connect

    monkeypatch.setattr(
        robot.cameras["front"], "connect", staged_connect("front").__get__(robot.cameras["front"])
    )
    monkeypatch.setattr(
        robot.cameras["wrist"], "connect", staged_connect("wrist").__get__(robot.cameras["wrist"])
    )

    import threading

    result = {}
    worker = threading.Thread(target=lambda: result.setdefault("error", _connect_robot(robot)))
    worker.start()
    try:
        # Both connects must be in flight before either is released: serial startup would deadlock here.
        while len(started) < 2:
            import time

            assert worker.is_alive()
            time.sleep(0.01)
    finally:
        release.set()
        worker.join(5)
    assert set(started) == {"front", "wrist"}
    assert result.get("error") is None


def _connect_robot(robot):
    try:
        robot.connect()
        return None
    except Exception as exc:  # noqa: BLE001 - returned for the assertion
        return exc


def test_camera_connect_failure_names_the_camera(tmp_path, monkeypatch):
    from linker_lerobot.cameras.synthetic import SyntheticCameraConfig

    robot = make_robot(
        tmp_path,
        MockArmConfig(n_joints=2),
        cameras={"front": SyntheticCameraConfig(), "wrist": SyntheticCameraConfig()},
    )

    def broken(cam, warmup=True):
        raise RuntimeError("usb gone")

    monkeypatch.setattr(robot.cameras["wrist"], "connect", broken)
    try:
        with pytest.raises(RuntimeError, match="wrist"):
            robot.connect()
    finally:
        robot.disconnect()
