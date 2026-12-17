"""Processor step: EE-delta teleop action -> arm joint targets via Pinocchio DLS IK.

Mirrors upstream ``InverseKinematicsEEToJoints`` (so100) but works per side, integrates
deltas into a held target pose (clutch semantics via ``engaged``) and uses our
``RobotModel``/``DlsIkSolver``. Consumes ``{side}_ee.delta.*`` and per-side clutch (falling back to ``engaged``), emits
``{side}_arm.{joint}.pos`` and removes the EE keys so datasets only contain joint targets.
"""

from __future__ import annotations

import logging
from dataclasses import InitVar, dataclass, field

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.processor import RobotAction
from lerobot.processor.pipeline import ProcessorStepRegistry, RobotActionProcessorStep
from linker_lerobot.kinematics import DlsIkConfig, DlsIkSolver, RobotModel
from linker_lerobot.kinematics.filters import (
    Ema,
    limit_pose_lead,
    quat_from_rotvec,
    quat_mul_xyzw,
    quat_normalize,
    quat_to_rotvec,
)
from linker_lerobot.teleoperators.contract import EE_AXES, RelativePoseTarget

logger = logging.getLogger(__name__)


@dataclass
class ArmIkSpec:
    side: str
    joint_names: list[str]
    urdf_path: str
    ee_frame: str
    base_frame: str | None = None
    tcp_translation: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    tcp_quaternion_xyzw: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])
    ik: DlsIkConfig = field(default_factory=DlsIkConfig)
    home: list[float] | None = None
    max_ee_position_lead_m: float | None = None
    max_ee_rotation_lead_rad: float | None = None
    hold_on_neutral: bool = False
    joint_limits: dict[str, list[float]] | None = None


@ProcessorStepRegistry.register("linker_ee_delta_to_joints")
@dataclass
class EEDeltaToJointsStep(RobotActionProcessorStep):
    """Per-side EE delta integration + IK.

    Attributes:
        arms: one :class:`ArmIkSpec` per side that has a URDF (sides without IK are passed through:
            their ``{side}_arm.*.pos`` keys, if any, stay untouched).
        target_filter_alpha: EMA on the integrated target pose (1 = off).
        hold_when_disengaged: when ``engaged`` is 0 the target pose is re-anchored to the current FK pose
            so the arm holds still and re-clutching does not jump.
    """

    arms: list[ArmIkSpec] = field(default_factory=list)
    models: InitVar[dict | None] = field(default=None, kw_only=True)
    target_filter_alpha: float = 1.0
    hold_when_disengaged: bool = True
    _models: dict = field(default_factory=dict, init=False, repr=False)
    _solvers: dict = field(default_factory=dict, init=False, repr=False)
    _target: dict = field(default_factory=dict, init=False, repr=False)  # side -> (pos, quat)
    _filters: dict = field(default_factory=dict, init=False, repr=False)
    last_limit_clamps: dict = field(default_factory=dict, init=False, repr=False)
    tracking_status: dict = field(default_factory=dict, init=False, repr=False)
    _clutch_reference: dict = field(default_factory=dict, init=False, repr=False)
    _relative_input: dict = field(default_factory=dict, init=False, repr=False)
    reversal_sides: set[str] = field(default_factory=set, init=False, repr=False)
    _reversal_increment: dict = field(default_factory=dict, init=False, repr=False)
    _hold_pending_sides: set[str] = field(default_factory=set, init=False, repr=False)
    _hold_dispatch_sides: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self, models=None) -> None:
        for spec in self.arms:
            model = (models or {}).get(spec.side) or RobotModel(
                spec.urdf_path,
                spec.ee_frame,
                spec.joint_names,
                spec.base_frame,
                tcp_translation=spec.tcp_translation,
                tcp_quaternion_xyzw=spec.tcp_quaternion_xyzw,
            )
            q_ref = np.asarray(spec.home, float) if spec.home is not None else None
            self._models[spec.side] = model
            self._solvers[spec.side] = DlsIkSolver(model, spec.ik, q_ref=q_ref)
            if spec.joint_limits is not None:
                solver = self._solvers[spec.side]
                for index, name in enumerate(spec.joint_names):
                    if name in spec.joint_limits:
                        lower, upper = spec.joint_limits[name]
                        solver.lower[index] = max(solver.lower[index], lower)
                        solver.upper[index] = min(solver.upper[index], upper)
                if np.any(solver.lower >= solver.upper):
                    raise ValueError("Configured IK limits do not intersect the URDF limits")
            self._filters[spec.side] = (Ema(self.target_filter_alpha), Ema(self.target_filter_alpha))

    # ------------------------------------------------------------------ core
    def _current_q(self, obs: dict, spec: ArmIkSpec) -> np.ndarray | None:
        try:
            return np.array([float(obs[f"{spec.side}_arm.{j}.pos"]) for j in spec.joint_names])
        except KeyError:
            return None

    def _rebase_clutch(self, side, position, quaternion):
        relative = self._relative_input[side]
        inverse = quat_normalize(relative.quaternion) * np.array([-1.0, -1.0, -1.0, 1.0])
        self._clutch_reference[side] = (
            position - relative.position,
            quat_normalize(quat_mul_xyzw(inverse, quaternion)),
        )

    def _pose_goal(self, side, relative, current_position, current_quaternion):
        self._relative_input[side] = relative
        if side not in self._clutch_reference:
            # First activation and reset start at measured FK even if a consumer
            # attaches after the producer has already accumulated an offset.
            self._rebase_clutch(side, current_position, current_quaternion)
            self._target[side] = (current_position.copy(), current_quaternion.copy())
            for filt in self._filters[side]:
                filt.reset()
        origin_p, origin_q = self._clutch_reference[side]
        return origin_p + relative.position, quat_normalize(quat_mul_xyzw(relative.quaternion, origin_q))

    @staticmethod
    def _bounded_incremental(spec: ArmIkSpec) -> bool:
        return (
            spec.hold_on_neutral
            and spec.max_ee_position_lead_m is not None
            and spec.max_ee_rotation_lead_rad is not None
        )

    @staticmethod
    def _opposes_lead(delta: np.ndarray, lead: np.ndarray) -> bool:
        # Ignore roundoff at an orthogonal turn; a genuine reversal must have
        # a negative projection relative to the size of both vectors.
        tolerance = max(1e-15, 1e-6 * float(np.linalg.norm(delta) * np.linalg.norm(lead)))
        return bool(np.dot(delta, lead) < -tolerance)

    def action(self, action: RobotAction) -> RobotAction:
        # Only a hold submitted through prepare_dispatch starts a handshake.
        # Keep it across pending SDK responses until a real hold is confirmed.
        self._hold_pending_sides.intersection_update(self._hold_dispatch_sides)
        self.reversal_sides.intersection_update(self._hold_pending_sides)
        self._reversal_increment = {
            side: delta
            for side, delta in self._reversal_increment.items()
            if side in self._hold_pending_sides
        }
        self._hold_dispatch_sides.clear()
        self.last_limit_clamps = {}
        self.tracking_status = {}
        obs = self.transition.get(TransitionKey.OBSERVATION) or {}
        any_engaged = float(action.pop("engaged", 1.0)) > 0.5
        explicit_pose_targets = any(key.endswith("_ee.target.active") for key in action)
        for spec in self.arms:
            side = spec.side
            engaged = (
                float(action.pop(f"{side}_ee.engaged", False if explicit_pose_targets else any_engaged)) > 0.5
            )
            delta = np.array([float(action.pop(f"{side}_ee.delta.{a}", 0.0)) for a in EE_AXES])
            relative = RelativePoseTarget.pop_from(action, side)
            if not engaged or relative is None:
                self._clutch_reference.pop(side, None)
                self._relative_input.pop(side, None)
                relative = None
            q = self._current_q(obs, spec)
            if q is None:
                self._clutch_reference.pop(side, None)
                self._relative_input.pop(side, None)
                logger.debug("no joint observation for %s arm; skipping IK", side)
                continue
            model, solver = self._models[side], self._solvers[side]
            if not np.all(np.isfinite(q)) or not np.all(np.isfinite(delta)):
                raise ValueError(f"{side}: joint feedback and TCP increments must be finite")
            cur_pos, cur_quat = model.fk(q)
            # A stationary VR controller still specifies a held pose. Gamepad
            # neutral retains its existing immediate measured-hold semantics.
            holding = spec.hold_on_neutral and (not engaged or relative is None and not np.any(delta != 0.0))
            bounded_incremental = self._bounded_incremental(spec) and relative is None
            if not bounded_incremental:
                self._hold_pending_sides.discard(side)
                self.reversal_sides.discard(side)
                self._reversal_increment.pop(side, None)
            elif holding:
                # Neutral and clutch release must stop at dispatch-time feedback,
                # even when another arm keeps the combined SDK request pending.
                self._hold_pending_sides.add(side)
                self.reversal_sides.discard(side)
                self._reversal_increment.pop(side, None)
            goal = self._pose_goal(side, relative, cur_pos, cur_quat) if relative is not None else None
            if (
                goal is not None
                and np.linalg.norm(goal[0] - cur_pos) < 1e-9
                and np.linalg.norm(quat_to_rotvec(quat_mul_xyzw(goal[1], cur_quat * [-1.0, -1.0, -1.0, 1.0])))
                < 1e-9
            ):
                # At the held pose (including a fresh clutch) do not move joints
                # solely for a null-space posture bias.
                holding = True
            if side not in self._target or (not engaged and self.hold_when_disengaged) or holding:
                self._target[side] = (cur_pos.copy(), cur_quat.copy())
                for f in self._filters[side]:
                    f.reset()
            # Rebound the stored target to fresh FK before adding input. This
            # also removes accumulated error when actual feedback moves away.
            self._target[side] = limit_pose_lead(
                *self._target[side],
                cur_pos,
                cur_quat,
                spec.max_ee_position_lead_m,
                spec.max_ee_rotation_lead_rad,
            )
            if goal is not None:
                # Slew the command, not the operator's reference pose. Lead caps
                # still bound every command against current measured FK.
                pos, quat = limit_pose_lead(*goal, *self._target[side], relative.step_m, relative.step_rad)
                self._target[side] = limit_pose_lead(
                    pos,
                    quat,
                    cur_pos,
                    cur_quat,
                    spec.max_ee_position_lead_m,
                    spec.max_ee_rotation_lead_rad,
                )
            elif engaged and np.any(delta != 0.0):
                pos, quat = self._target[side]
                if bounded_incremental:
                    rotation_lead = quat_to_rotvec(quat_mul_xyzw(quat, cur_quat * [-1.0, -1.0, -1.0, 1.0]))
                    if self._opposes_lead(delta[:3], pos - cur_pos) or self._opposes_lead(
                        delta[3:], rotation_lead
                    ):
                        # Reverse through a measured hold, just like re-clutching.
                        # An old orientation error can otherwise dominate a tiny
                        # reversed translation in the damped IK and move outward.
                        self.reversal_sides.add(side)
                        self._hold_pending_sides.add(side)
                    if side in self._hold_pending_sides:
                        # A hold awaiting another arm's approval remains owed.
                        # Retain only the latest input while waiting; accumulated
                        # motion must not be replayed after the hold finally sends.
                        self._reversal_increment[side] = delta.copy()
                        pos, quat = cur_pos.copy(), cur_quat.copy()
                        for filt in self._filters[side]:
                            filt.reset()
                pos = pos + delta[:3]
                quat = quat_normalize(quat_mul_xyzw(quat_from_rotvec(delta[3:]), quat))
                # Save the bounded target, never an unclamped hidden integral.
                self._target[side] = limit_pose_lead(
                    pos,
                    quat,
                    cur_pos,
                    cur_quat,
                    spec.max_ee_position_lead_m,
                    spec.max_ee_rotation_lead_rad,
                )
            pos, quat = self._target[side]
            fpos, fquat = self._filters[side]
            pos_f, quat_f = fpos(pos), quat_normalize(fquat(quat))
            pos_f, quat_f = limit_pose_lead(
                pos_f,
                quat_f,
                cur_pos,
                cur_quat,
                spec.max_ee_position_lead_m,
                spec.max_ee_rotation_lead_rad,
            )
            if goal is not None:
                self.tracking_status[side] = {
                    "mode": "clutch_relative_pose",
                    "controller_offset_m": relative.position.tolist(),
                    "goal_position_m": goal[0].tolist(),
                    "measured_position_m": cur_pos.tolist(),
                    "command_position_m": pos_f.tolist(),
                    "position_error_m": float(np.linalg.norm(goal[0] - cur_pos)),
                    "rotation_error_rad": float(
                        np.linalg.norm(
                            quat_to_rotvec(quat_mul_xyzw(goal[1], cur_quat * [-1.0, -1.0, -1.0, 1.0]))
                        )
                    ),
                    "slew_limited": bool(
                        np.linalg.norm(goal[0] - pos_f) > 1e-9 or abs(np.dot(goal[1], quat_f)) < 1 - 1e-12
                    ),
                    "joint_limited": False,
                    "joint_step_limited": False,
                }
            if engaged and not holding and side not in self._hold_pending_sides:
                q_next = solver.solve(q, pos_f, quat_f)
                for i, reasons in solver.last_limit_clamps.items():
                    self.last_limit_clamps[f"{side}_arm.{spec.joint_names[i]}.pos"] = list(reasons)
            else:
                q_next = q
            if not np.all(np.isfinite(q_next)):
                raise ValueError(f"{side}: IK returned non-finite joint targets")
            for i, j in enumerate(spec.joint_names):
                action[f"{side}_arm.{j}.pos"] = float(q_next[i])
        # drop EE keys of sides without IK so they never reach the robot
        for k in [k for k in action if "_ee." in k]:
            action.pop(k, None)
        return action

    def prepare_dispatch(self, action: RobotAction, *, active_sides: set[str] | None = None) -> RobotAction:
        """Request fresh measured holds for neutral, release and reversal.

        Missing arm targets let Robot hold its latest feedback. Each request
        remains pending until dispatch confirms that hold, including when a
        different arm is awaiting SDK approval. Policy and Home owners must be
        excluded by the caller through active_sides.
        """
        sides = self._hold_pending_sides if active_sides is None else self._hold_pending_sides & active_sides
        self._hold_dispatch_sides = set(sides)
        prefixes = tuple(f"{side}_arm." for side in sides)
        return {key: value for key, value in action.items() if not key.startswith(prefixes)}

    def reconcile_dispatch(self, dispatch):
        """Cancel infeasible goals; ordinary step limits only slow pose tracking."""
        for spec in self.arms:
            entry = dispatch.get(f"{spec.side}_arm", {})
            if not entry.get("dispatched"):
                continue
            reasons = entry.get("clamp_reasons") or {}
            if spec.side in self._hold_dispatch_sides and np.allclose(
                entry["sent"], entry["measured"], atol=1e-12, rtol=0
            ):
                # Approval of another arm may delay this hold. Rebuild only
                # after it actually sends, using the pose that was held.
                held_p, held_q = self._models[spec.side].fk(np.asarray(entry["sent"]))
                delta = self._reversal_increment.pop(spec.side, None)
                self._target[spec.side] = (held_p, held_q)
                if delta is not None and not reasons:
                    self._target[spec.side] = limit_pose_lead(
                        held_p + delta[:3],
                        quat_normalize(quat_mul_xyzw(quat_from_rotvec(delta[3:]), held_q)),
                        held_p,
                        held_q,
                        spec.max_ee_position_lead_m,
                        spec.max_ee_rotation_lead_rad,
                    )
                self._hold_pending_sides.discard(spec.side)
                self._hold_dispatch_sides.discard(spec.side)
                self.reversal_sides.discard(spec.side)
                for filt in self._filters[spec.side]:
                    filt.reset()
            dispatch_limited = bool(reasons)
            if spec.side in self._relative_input or self._bounded_incremental(spec):
                # A per-tick joint step cap limits the command, not the held
                # pose or bounded gamepad lead. Clearing either on every rate
                # limit repeatedly pulls the next target behind the moving arm.
                # Actual joint/SDK bounds still cancel unreachable targets.
                self.tracking_status.get(spec.side, {})["joint_step_limited"] = any(
                    "step" in values for values in reasons.values()
                )
                dispatch_limited = any(reason != "step" for values in reasons.values() for reason in values)
            if dispatch_limited or any(k.startswith(f"{spec.side}_arm.") for k in self.last_limit_clamps):
                # Even the final target may not yet have been reached. Anchor to measurement.
                measured = self._models[spec.side].fk(np.asarray(entry["measured"]))
                self._target[spec.side] = measured
                if spec.side in self._relative_input:
                    # Hard joint/dispatch protection cancels unreachable pose error,
                    # rather than accumulating motion to replay after recovery.
                    self._rebase_clutch(spec.side, *measured)
                    self.tracking_status.get(spec.side, {})["joint_limited"] = True
                for filt in self._filters[spec.side]:
                    filt.reset()

    def validation_pending(self, reason: str) -> None:
        """Keep bounded intent during approval and outstanding holds until dispatch.

        Measurement/guard changes still discard motion targets; their pending
        stop request remains conservative. Explicit reset clears both states.
        """
        preserved = {
            spec.side
            for spec in self.arms
            if reason == "response_pending"
            and self._bounded_incremental(spec)
            and spec.side not in self._relative_input
            and not any(key.startswith(f"{spec.side}_arm.") for key in self.last_limit_clamps)
        }
        self._reset(preserve_clutch=True, preserved_targets=preserved, preserve_holds=True)

    def reset(self, *, preserve_clutch: bool = False) -> None:
        self._reset(preserve_clutch=preserve_clutch)

    def _reset(
        self,
        *,
        preserve_clutch: bool,
        preserved_targets: set[str] | None = None,
        preserve_holds: bool = False,
    ) -> None:
        preserved_targets = preserved_targets or set()
        if not preserve_holds:
            self.reversal_sides.clear()
            self._reversal_increment.clear()
            self._hold_pending_sides.clear()
            self._hold_dispatch_sides.clear()
        self.last_limit_clamps = {}
        self.tracking_status.clear()
        self._target = {side: target for side, target in self._target.items() if side in preserved_targets}
        if not preserve_clutch:
            self._clutch_reference.clear()
            self._relative_input.clear()
        for side, filters in self._filters.items():
            if side not in preserved_targets:
                for filt in filters:
                    filt.reset()

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        act = features[PipelineFeatureType.ACTION]
        for k in list(act):
            if "_ee." in k or k == "engaged":
                act.pop(k, None)
        for spec in self.arms:
            for j in spec.joint_names:
                act[f"{spec.side}_arm.{j}.pos"] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))
        return features

    def home_pose_targets(self, side: str) -> dict[str, float] | None:
        spec = next((s for s in self.arms if s.side == side), None)
        if spec is None or spec.home is None:
            return None
        return {f"{side}_arm.{j}.pos": float(v) for j, v in zip(spec.joint_names, spec.home, strict=True)}
