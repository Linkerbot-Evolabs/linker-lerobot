"""Build the (teleop_action, robot_action, robot_observation) processor triple for a linker robot.

Only ``teleop_action_processor`` is non-trivial: it converts the device-agnostic teleop action
(EE deltas + primitive ids) into joint targets. ``lerobot_record.record()`` derives dataset action
features from ``robot.action_features`` passed through this pipeline, so its ``transform_features``
must map exactly onto ``LinkerArmHandRobot.action_features``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from lerobot.processor import (
    DataProcessorPipeline,
    IdentityProcessorStep,
    RobotAction,
    RobotObservation,
    RobotProcessorPipeline,
)
from lerobot.processor.converters import (
    observation_to_transition,
    robot_action_observation_to_transition,
    transition_to_observation,
    transition_to_robot_action,
)
from linker_lerobot.kinematics import DlsIkConfig
from linker_lerobot.processor.ee_to_joint_step import ArmIkSpec, EEDeltaToJointsStep
from linker_lerobot.processor.hand_command_step import HandCommandStep, HandSpec
from linker_lerobot.processor.safety_step import FillMissingTargetsStep, SafetyClampStep
from linker_lerobot.robots.config import LinkerArmHandRobotConfig, NoneHandConfig, SO101ArmConfig


def make_linker_processors(
    robot: Any,
    *,
    fps: float = 30.0,
    primitive_speed: float = 1.0,
    teleop_is_joint_space: bool = False,
    hand_mode: str = "inprocess",
    ik: DlsIkConfig | None = None,
) -> tuple[
    RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction],
    RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction],
    RobotProcessorPipeline[RobotObservation, RobotObservation],
]:
    """``robot`` is a connected-or-not :class:`LinkerArmHandRobot`.

    ``teleop_is_joint_space=True`` (e.g. SO-101 leader arm) yields identity pipelines.
    """
    cfg: LinkerArmHandRobotConfig = robot.config
    steps: list[Any] = []
    if not teleop_is_joint_space:
        arm_specs = []
        sim_models = robot._fk if getattr(robot, "simulation", None) is not None else {}
        for side in robot.sides:
            acfg = cfg.arm_for(side)
            if (side in sim_models or (acfg.urdf_path and acfg.ee_frame)) and robot.arms[
                side
            ].native_control is None:
                arm_ik = replace(ik) if ik is not None else DlsIkConfig()
                if acfg.max_relative_target is not None:
                    # Plan inside the final per-tick envelope instead of asking
                    # the downstream per-joint clamp to change the IK direction.
                    # Iterations each consume a step; reserve only roundoff here.
                    budget = float(acfg.max_relative_target) * (1.0 - 1e-9)
                    arm_ik.max_joint_step = min(arm_ik.max_joint_step, budget / max(1, arm_ik.iterations))
                if acfg.joint_velocity_limits is not None:
                    budget = min(acfg.joint_velocity_limits.values()) * acfg.control_period_s
                    arm_ik.max_joint_step = min(arm_ik.max_joint_step, budget / max(1, arm_ik.iterations))
                arm_specs.append(
                    ArmIkSpec(
                        side=side,
                        joint_names=[j for j in robot.arms[side].joint_names if j != "gripper"],
                        urdf_path=cfg.simulation.urdf_path if side in sim_models else acfg.urdf_path,
                        ee_frame=robot.arms[side].tcp_name if side in sim_models else acfg.ee_frame,
                        base_frame=acfg.base_frame,
                        tcp_translation=acfg.tcp_translation,
                        tcp_quaternion_xyzw=acfg.tcp_quaternion_xyzw,
                        ik=arm_ik,
                        home=acfg.home_position,
                        max_ee_position_lead_m=acfg.max_ee_position_lead_m,
                        max_ee_rotation_lead_rad=acfg.max_ee_rotation_lead_rad,
                        hold_on_neutral=acfg.hold_on_neutral,
                        joint_limits=acfg.joint_limits if acfg.driver_kind == "external" else None,
                    )
                )
        if arm_specs or any(arm.native_control is not None for arm in robot.arms.values()):
            ik_step = EEDeltaToJointsStep(arms=arm_specs, models=sim_models)
            robot.set_dispatch_feedback(ik_step.reconcile_dispatch)
            steps.append(ik_step)
        from linker_lerobot.hands.capabilities import feedback_capabilities

        hand_specs = [
            HandSpec(
                side=s,
                model=robot.hands[s].model,
                joint_names=robot.hands[s].joint_names,
                feedback_capabilities=feedback_capabilities(cfg.hand_for(s)),
            )
            for s in robot.sides
            if not isinstance(cfg.hand_for(s), NoneHandConfig)
        ]
        gripper_sides = [
            s
            for s in robot.sides
            if isinstance(cfg.arm_for(s), SO101ArmConfig) and cfg.arm_for(s).include_gripper
        ]
        if hand_specs or gripper_sides:
            steps.append(
                HandCommandStep(
                    hands=hand_specs,
                    fps=fps,
                    primitive_speed=primitive_speed,
                    mode=hand_mode,
                    gripper_sides=gripper_sides,
                )
            )
    limits: dict[str, tuple[float, float]] = {}
    max_step: dict[str, float] = {}
    for side in robot.sides:
        for backend, prefix, mrt in (
            (robot.arms[side], f"{side}_arm", cfg.arm_for(side).max_relative_target),
            (robot.hands[side], f"{side}_hand", cfg.hand_for(side).max_relative_target),
        ):
            if not backend.joint_names:
                continue
            lo, hi = backend.limits()
            for i, j in enumerate(backend.joint_names):
                k = f"{prefix}.{j}.pos"
                if not (prefix.endswith("_arm") and backend.guarded):
                    limits[k] = (float(lo[i]), float(hi[i]))
                if mrt is not None:
                    max_step[k] = float(mrt)
    steps.append(FillMissingTargetsStep(action_keys=list(robot.action_features)))
    steps.append(SafetyClampStep(limits=limits, max_step=max_step))

    teleop_action_processor = DataProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=steps,
        name="linker_teleop_action_processor",
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    robot_action_processor = DataProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[IdentityProcessorStep()],
        name="linker_robot_action_processor",
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    robot_observation_processor = DataProcessorPipeline[RobotObservation, RobotObservation](
        steps=[IdentityProcessorStep()],
        name="linker_robot_observation_processor",
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )
    return teleop_action_processor, robot_action_processor, robot_observation_processor


def find_step(pipeline: DataProcessorPipeline, cls: type):
    for step in pipeline.steps:
        if isinstance(step, cls):
            return step
    return None
