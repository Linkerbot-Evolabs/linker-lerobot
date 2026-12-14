"""Task configuration and applied-mode handshake without ROS or physical motion."""

import copy
import math
from types import SimpleNamespace

import draccus
import pytest

from linker_lerobot.pico.servo_config import (
    ImpedanceProfile,
    control_contract,
    impedance_profile_fingerprint,
    normalize_impedance_profile,
    validate_servo_session,
)
from linker_lerobot.robots.arm.pico_servo import PicoServoArmBackend
from linker_lerobot.robots.config import ArmConfig, Ros2PicoServoArmConfig


@pytest.fixture
def profile():
    # Synthetic unit-test fixture, never a recommended real task profile.
    return {
        "name": "test-only",
        "joint_stiffness": [100, 100, 100, 100, 50, 50, 50],
        "max_command_velocity": [0.1] * 7,
        "max_external_force_n": 10,
        "max_external_torque_nm": 2,
        "fc_joint_position_safety_threshold_rad": math.radians(3),
    }


def test_profile_fingerprint_normalizes_numeric_types_and_display_name(profile):
    normalized = normalize_impedance_profile(profile)
    assert normalized["joint_stiffness"] == [100.0] * 4 + [50.0] * 3
    assert len(impedance_profile_fingerprint(profile)) == 64
    renamed = ImpedanceProfile(**(profile | {"name": "another name"}))
    assert impedance_profile_fingerprint(renamed) == impedance_profile_fingerprint(profile)
    changed = copy.deepcopy(profile)
    changed["max_command_velocity"][0] = 0.2
    assert impedance_profile_fingerprint(changed) != impedance_profile_fingerprint(profile)


@pytest.mark.parametrize(
    "key,value",
    [
        ("joint_stiffness", [100] * 6),
        ("joint_stiffness", [100] * 6 + [301]),
        ("joint_stiffness", [float("nan")] * 7),
        ("max_command_velocity", [0] * 7),
        ("max_command_velocity", [float("inf")] * 7),
        ("max_command_velocity", [True] * 7),
        ("max_external_force_n", 0),
        ("max_external_torque_nm", float("nan")),
        ("fc_joint_position_safety_threshold_rad", math.radians(1.99)),
        ("fc_joint_position_safety_threshold_rad", math.radians(15.01)),
        ("name", "  "),
    ],
)
def test_profile_rejects_invalid_or_unsupported_parameters(profile, key, value):
    with pytest.raises(ValueError):
        ImpedanceProfile(**(profile | {key: value}))


def test_mode_requires_explicit_profile_and_preserves_position_default(profile):
    assert control_contract({}) == ("position", "")
    assert Ros2PicoServoArmConfig().control_mode == "position"
    with pytest.raises(ValueError, match="requires an explicit"):
        Ros2PicoServoArmConfig(control_mode="joint_impedance")
    with pytest.raises(ValueError, match="must not configure"):
        Ros2PicoServoArmConfig(impedance_profile=ImpedanceProfile(**profile))
    cfg = Ros2PicoServoArmConfig(
        control_mode="joint_impedance", impedance_profile=ImpedanceProfile(**profile)
    )
    assert control_contract(cfg) == ("joint_impedance", impedance_profile_fingerprint(profile))


def test_dual_native_arms_cannot_choose_different_modes(profile):
    arms = {
        "left": Ros2PicoServoArmConfig(),
        "right": Ros2PicoServoArmConfig(
            control_mode="joint_impedance", impedance_profile=ImpedanceProfile(**profile)
        ),
    }
    robot = SimpleNamespace(sides=["left", "right"], arm_for=arms.__getitem__)
    teleop = SimpleNamespace(
        arm_control_backend="pico_servo",
        mapping_profile="dual_collection",
        sides=["left", "right"],
        stale_timeout_s=0.5,
        enable_home=False,
    )
    with pytest.raises(ValueError, match="same control_mode"):
        validate_servo_session(robot, teleop)


def backend(profile):
    cfg = Ros2PicoServoArmConfig(
        joint_names=[f"j{i}" for i in range(7)],
        control_mode="joint_impedance",
        impedance_profile=ImpedanceProfile(**profile),
    )
    return PicoServoArmBackend(cfg, "right")


@pytest.mark.parametrize(
    "change",
    [
        {"protocol_version": 1},
        {"control_mode": "position"},
        {"control_profile_fingerprint": "f" * 64},
        {"control_profile_applied": False},
    ],
)
def test_applied_contract_mismatch_fails_closed(profile, change):
    arm = backend(profile)
    msg = SimpleNamespace(
        **(
            {
                "protocol_version": 2,
                "control_mode": "joint_impedance",
                "control_profile_fingerprint": impedance_profile_fingerprint(profile),
                "control_profile_applied": True,
            }
            | change
        )
    )
    with pytest.raises(RuntimeError, match="mode/profile/protocol mismatch"):
        arm._assert_control_contract(msg)


def test_applied_contract_accepts_exact_driver_identity(profile):
    arm = backend(profile)
    arm._assert_control_contract(
        SimpleNamespace(
            protocol_version=2,
            control_mode="joint_impedance",
            control_profile_fingerprint=impedance_profile_fingerprint(profile),
            control_profile_applied=True,
        )
    )


def test_record_ready_guard_rejects_backend_not_ready(profile):
    arm = backend(profile)
    arm.accepted_snapshot = lambda: ({}, {})
    arm._assert_control_contract = lambda msg: None
    arm._accepted = SimpleNamespace(
        get=lambda: SimpleNamespace(value=SimpleNamespace(ready=False, status="fault"))
    )
    with pytest.raises(RuntimeError, match="not ready: fault"):
        arm.assert_control_ready()


@pytest.mark.parametrize("mode", ["position", "joint_impedance"])
def test_preset_mode_and_nested_profile_decode_roundtrip(profile, mode):
    raw = {"type": "ros2_pico_servo", "control_mode": mode}
    if mode == "joint_impedance":
        raw["impedance_profile"] = profile
    decoded = draccus.decode(ArmConfig, raw)
    assert isinstance(decoded, Ros2PicoServoArmConfig)
    assert control_contract(decoded)[0] == mode
    if mode == "joint_impedance":
        assert isinstance(decoded.impedance_profile, ImpedanceProfile)
        assert control_contract(decoded)[1] == impedance_profile_fingerprint(profile)
    restored = draccus.decode(ArmConfig, draccus.encode(decoded, ArmConfig))
    assert control_contract(restored) == control_contract(decoded)


def test_disabled_external_wrench_stop_needs_no_force_limits(profile):
    import json

    from linker_lerobot.pico.servo_config import impedance_profile_payload

    enabled_hash = impedance_profile_fingerprint(profile)
    profile["external_wrench_stop_enabled"] = False
    profile.pop("max_external_force_n")
    profile.pop("max_external_torque_nm")
    normalized = normalize_impedance_profile(profile)
    assert normalized["external_wrench_stop_enabled"] is False
    assert normalized["max_external_force_n"] is None
    value = ImpedanceProfile(**profile)
    assert value.max_external_torque_nm is None
    cfg = draccus.decode(
        ArmConfig,
        {"type": "ros2_pico_servo", "control_mode": "joint_impedance", "impedance_profile": profile},
    )
    assert cfg.impedance_profile.external_wrench_stop_enabled is False
    payload = json.loads(impedance_profile_payload(profile))
    assert set(payload) == {
        "joint_stiffness",
        "max_command_velocity",
        "fc_joint_position_safety_threshold_rad",
        "external_wrench_stop_enabled",
    }
    assert control_contract(cfg)[1] != enabled_hash
    assert control_contract(draccus.decode(ArmConfig, draccus.encode(cfg, ArmConfig))) == control_contract(
        cfg
    )


@pytest.mark.parametrize("enabled", [None, 0, 1, "false", "true", [], {}])
def test_wrench_stop_requires_an_explicit_boolean(profile, enabled):
    with pytest.raises(ValueError, match="must be true or false"):
        normalize_impedance_profile(profile | {"external_wrench_stop_enabled": enabled})


def test_enabled_external_stop_retains_legacy_fingerprint_and_validation(profile):
    import hashlib
    import json

    normalized = normalize_impedance_profile(profile)
    numeric = {k: v for k, v in normalized.items() if k != "name"}
    original = hashlib.sha256(json.dumps(numeric, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert impedance_profile_fingerprint(profile | {"external_wrench_stop_enabled": True}) == original
    for enabled in (True, False):
        invalid = profile | {
            "external_wrench_stop_enabled": enabled,
            "fc_joint_position_safety_threshold_rad": 0,
        }
        with pytest.raises(ValueError, match="threshold_rad"):
            normalize_impedance_profile(invalid)
    for key in ("max_external_force_n", "max_external_torque_nm"):
        for value in (None, 0, -1, float("nan")):
            with pytest.raises(ValueError, match=key):
                normalize_impedance_profile(profile | {key: value})


def test_disabled_stop_ignores_inactive_limits_in_effective_identity(profile):
    disabled = profile | {"external_wrench_stop_enabled": False}
    different = disabled | {"max_external_force_n": None, "max_external_torque_nm": None}
    assert impedance_profile_fingerprint(disabled) == impedance_profile_fingerprint(different)


@pytest.mark.parametrize("wrench_stop", [True, False])
@pytest.mark.parametrize("representation", ["omitted", "null"])
def test_inherited_controller_threshold_normalizes_and_roundtrips(profile, wrench_stop, representation):
    import json

    from linker_lerobot.pico.servo_config import impedance_profile_payload

    explicit_hash = impedance_profile_fingerprint(profile | {"external_wrench_stop_enabled": wrench_stop})
    inherited = profile | {"external_wrench_stop_enabled": wrench_stop}
    inherited.pop("fc_joint_position_safety_threshold_rad")
    if representation == "null":
        inherited["fc_joint_position_safety_threshold_rad"] = None
    cfg = draccus.decode(
        ArmConfig,
        {"type": "ros2_pico_servo", "control_mode": "joint_impedance", "impedance_profile": inherited},
    )
    assert cfg.impedance_profile.fc_joint_position_safety_threshold_rad is None
    assert json.loads(impedance_profile_payload(inherited))["fc_joint_position_safety_threshold_rad"] is None
    assert impedance_profile_fingerprint(inherited) != explicit_hash
    assert impedance_profile_fingerprint(inherited) == impedance_profile_fingerprint(
        inherited | {"fc_joint_position_safety_threshold_rad": None}
    )
    assert control_contract(draccus.decode(ArmConfig, draccus.encode(cfg, ArmConfig))) == control_contract(
        cfg
    )


@pytest.mark.parametrize("value", [False, True, "", "null", "0.1", -1, 0, float("nan"), float("inf")])
def test_invalid_explicit_controller_threshold_is_not_treated_as_inherited(profile, value):
    with pytest.raises(ValueError, match="threshold_rad"):
        normalize_impedance_profile(profile | {"fc_joint_position_safety_threshold_rad": value})
