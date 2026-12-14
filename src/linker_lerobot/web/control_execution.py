"""Passive native-controller contract probes; never configure or command a device."""

from __future__ import annotations

import time

from linker_lerobot.pico.servo_config import PICO_SERVO_PROTOCOL_VERSION, control_contract


def compare_execution(arm, sample, *, age_s):
    """Require a fresh applied SDK identity before allowing a session connection."""
    mode, fingerprint = control_contract(arm)
    actual = {
        key: getattr(sample, key, None)
        for key in (
            "protocol_version",
            "control_mode",
            "control_profile_fingerprint",
            "control_profile_applied",
        )
    }
    actual["age_s"] = age_s
    actual["expected_mode"] = mode
    actual["expected_fingerprint"] = fingerprint
    actual["matches"] = bool(
        sample is not None
        and age_s is not None
        and age_s <= arm.accepted_timeout_s
        and actual["protocol_version"] == PICO_SERVO_PROTOCOL_VERSION
        and actual["control_mode"] == mode
        and actual["control_profile_fingerprint"] == fingerprint
        and actual["control_profile_applied"]
    )
    return actual


def probe_execution(robot_config, *, duration_s=0.75):
    arms = {
        side: robot_config.arm_for(side)
        for side in robot_config.sides
        if robot_config.arm_for(side).type == "ros2_pico_servo"
    }
    if not arms:
        return {"required": False, "ok": True, "sides": {}}
    ctx, handles = None, {}
    try:
        from rokae_control_msgs.msg import PicoServoState

        from linker_lerobot.ros2.context import Ros2Context

        ctx = Ros2Context.acquire()
        for side, arm in arms.items():
            controller = "/" + (arm.controller_name or f"{side}_arm_controller").strip("/")
            handles[side] = ctx.subscribe(PicoServoState, controller + "/accepted")
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline and any(handle.get() is None for handle in handles.values()):
            time.sleep(0.01)
        sides = {}
        for side, arm in arms.items():
            sample = handles[side].get()
            sides[side] = compare_execution(
                arm,
                sample.value if sample else None,
                age_s=handles[side].age_s() if sample else None,
            )
        return {"required": True, "ok": all(item["matches"] for item in sides.values()), "sides": sides}
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        return {"required": True, "ok": False, "sides": {}, "error": str(exc)}
    finally:
        if ctx is not None:
            for handle in handles.values():
                ctx.unsubscribe(handle)
            ctx.release()
