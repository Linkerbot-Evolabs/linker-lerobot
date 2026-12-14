"""Processor step: hand primitive selection / progress -> hand joint targets.

Consumes ``{side}_hand.primitive_id`` (index into the primitive catalog, -1 = keep),
``{side}_hand.progress`` (0..1 or -1) and ``{side}_hand.gripper`` (simple grippers) and emits
``{side}_hand.{joint}.pos`` (radians) or ``{side}_arm.gripper.pos``. Runs
:class:`HandPrimitiveRunner` in-process by default; ``mode="gesture_node"`` publishes
``/{side}_hand/gesture_cmd`` strings instead and leaves hand joints untouched (the external
gesture_node is then the only writer).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.processor import RobotAction
from lerobot.processor.pipeline import ProcessorStepRegistry, RobotActionProcessorStep
from linker_lerobot.teleoperators.contract import PrimitiveMenu

logger = logging.getLogger(__name__)


@dataclass
class HandSpec:
    side: str
    model: str
    joint_names: list[str]
    feedback_capabilities: tuple[str, ...] | None = None


@ProcessorStepRegistry.register("linker_hand_command")
@dataclass
class HandCommandStep(RobotActionProcessorStep):
    hands: list[HandSpec] = field(default_factory=list)
    fps: float = 30.0
    primitive_speed: float = 1.0
    mode: str = "inprocess"  # inprocess | gesture_node
    gripper_sides: list[str] = field(
        default_factory=list
    )  # sides whose "hand" is an SO-101 style gripper joint
    _runners: dict = field(default_factory=dict, init=False, repr=False)
    _menu: PrimitiveMenu = field(default_factory=PrimitiveMenu, init=False, repr=False)
    _last_pid: dict = field(default_factory=dict, init=False, repr=False)
    _last_target: dict = field(default_factory=dict, init=False, repr=False)
    feedback_samples: dict = field(default_factory=dict, init=False, repr=False)
    _clients: dict = field(default_factory=dict, init=False, repr=False)
    menus: dict = field(default_factory=dict, init=False, repr=False)
    pose_entries: dict = field(default_factory=dict, init=False, repr=False)
    pose_errors: dict = field(default_factory=dict, init=False, repr=False)
    notices: dict = field(default_factory=dict, init=False, repr=False)
    accepted_inputs: set = field(default_factory=set, init=False, repr=False)
    progress_inputs: set = field(default_factory=set, init=False, repr=False)
    absolute_progress_sides: set[str] = field(default_factory=set, init=False, repr=False)
    # Sides where a trigger pulls a button-selected primitive: the button only arms
    # it and the hand holds its measured pose until progress rises above the threshold.
    trigger_gated_sides: set[str] = field(default_factory=set, init=False, repr=False)
    _pending_primitive: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _last_progress: dict = field(default_factory=dict, init=False, repr=False)
    validity: dict = field(default_factory=dict, init=False, repr=False)
    feedback_updated_at: float = 0.0
    feedback_timeout: float = 1.0
    track_feedback_age: bool = False
    used_poses: dict = field(default_factory=dict, init=False, repr=False)
    _last_hold: dict = field(default_factory=dict, init=False, repr=False)
    _held_names: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.hands and self.mode in {"inprocess", "gesture_node"}:
            return
        if self.mode == "inprocess":
            from linker_lerobot.hands.primitive_runner import HandPrimitiveRunner

            for spec in self.hands:
                self._runners[spec.side] = HandPrimitiveRunner(
                    spec.model,
                    spec.side,
                    self.fps,
                    spec.joint_names,
                    speed_scale=self.primitive_speed,
                )
        elif self.mode == "gesture_node":
            from linker_lerobot.hands.gesture_node_client import GestureNodeClient

            try:
                for spec in self.hands:
                    self._clients[spec.side] = GestureNodeClient(
                        spec.side, speed_scale=self.primitive_speed, expected_model=spec.model
                    )
            except Exception:
                self.close()
                raise
        else:
            raise ValueError(f"unknown hand command mode {self.mode!r}")

    def snapshot(self) -> dict:
        """Return the hand status exposed to the workbench without exposing executors."""
        states = {
            side: {
                "active": runner.active_name,
                "execution_kind": runner.status.execution_kind,
                "done": runner.status.done,
                "feasible": runner.status.feasible,
                "hold_reason": runner.status.hold_reason,
                "progress": runner.status.progress,
                "supports_progress": runner.status.supports_progress,
                "playback_state": runner.status.playback_state,
                "overall_progress": runner.status.overall_progress,
                "keyframe": runner.status.keyframe,
                "settle_status": runner.status.settle_status,
                "primitive_backend": "inprocess",
                "primitive_speed": runner.speed_scale,
                "effective_control_rate": runner.control_rate,
                "notice": self.notices.get(side),
            }
            for side, runner in self._runners.items()
        }
        states.update(
            {
                side: {**client.snapshot(), "notice": self.notices.get(side)}
                for side, client in self._clients.items()
            }
        )
        return states

    def observe_external_hands(self, hands: dict) -> dict:
        """Attach feedback and return controllers whose stop lifecycle the robot owns."""
        for side, client in self._clients.items():
            client.observe_commands(hands[side])
        return dict(self._clients)

    def command_snapshot(
        self, joint_names: dict[str, list[str]], *, strict: bool = True
    ) -> tuple[dict, dict]:
        """Read externally owned hand targets; strict recording rejects missing feedback."""
        targets, samples = {}, {}
        for side, client in self._clients.items():
            try:
                command, sample = client.command_snapshot(joint_names[side])
                targets.update(command)
                samples[side] = sample
            except ValueError:
                if strict:
                    raise
        return targets, samples

    def runner(self, side: str):
        return self._runners.get(side)

    def refresh_library(self, side, names=None):
        from linker_lerobot.hands import poses

        spec = self.spec(side)
        return self.install_library(side, poses.load_library(spec.model, side), names)

    def install_library(self, side, snapshot, names=None):
        spec = self.spec(side)
        library = snapshot["entries"]
        self.pose_entries[side], self.pose_errors[side] = library, snapshot["errors"]
        menu = self.menus.setdefault(side, PrimitiveMenu(spec.model))
        preferences = names if names is not None else snapshot["preferences"]
        menu.configure(
            preferences if preferences is not None else menu.menu, [f"named_pose:{name}" for name in library]
        )
        return menu

    def spec(self, side):
        from linker_lerobot.hands.poses import PrimitiveRejectedError

        spec = next((h for h in self.hands if h.side == side), None)
        if spec is None:
            raise PrimitiveRejectedError("当前侧没有配置可执行原语的机械手")
        return spec

    def signals(self, side, obs):
        spec = self.spec(side)
        keys = [f"{side}_hand.{j}.pos" for j in spec.joint_names]
        position = all(k in obs and np.isfinite(obs[k]) and self.validity.get(k, True) for k in keys)
        if self.track_feedback_age:
            position = position and time.monotonic() - self.feedback_updated_at <= self.feedback_timeout
        force = self._valid_force(obs, side)
        from linker_lerobot.hands.capabilities import available_signals

        return available_signals(
            spec.feedback_capabilities,
            {
                "position": position,
                "tactile": position and force is not None,
            },
        )

    def reason(self, side, name, obs):
        from hand_gesture_primitives.workbench_support import pose_revision, primitive_reason

        from linker_lerobot.hands.catalog import profile

        spec = self.spec(side)
        signals = self.signals(side, obs)
        prof = profile(spec.model)
        if name.startswith("named_pose:"):
            pose_name = name.split(":", 1)[1]
            entry = self.pose_entries.get(side, {}).get(pose_name)
            if entry is None:
                return "自定义姿态不存在或已删除，请刷新原语库"
            if pose_name in self.pose_errors.get(side, {}):
                return self.pose_errors[side][pose_name]
            if not prof.is_primitive_supported("named_pose"):
                return "当前手型不支持自定义姿态回放"
            if not signals["position"]:
                return "等待有效、未过期的关节位置反馈"
            if self.mode == "gesture_node":
                report = self._clients[side].capabilities()
                if (
                    not report
                    or report.get("version") != 2
                    or report.get("model") != spec.model
                    or report.get("side") != side
                ):
                    return "外部原语节点未提供匹配的能力状态，请升级节点并重启"
                if report.get("mode") != "primitive":
                    return "外部节点未处于原语模式"
                if entry.unit == "rad" and not report.get("pose_capabilities", {}).get("radian_converter"):
                    return "此弧度姿态需要 URDF radian_converter，外部节点尚未配置"
                if report.get("library_error"):
                    return report["library_error"]
                if report.get("poses", {}).get(pose_name) != pose_revision(entry):
                    return "外部节点未加载相同版本姿态，请共享 HAND_GESTURE_POSE_DIR 并等待刷新"
            return ""
        if self.mode == "gesture_node":
            client = self._clients[side]
            report = client.capabilities()
            if report is not None:
                from linker_lerobot.hands.capabilities import external_report_reason

                mismatch = external_report_reason(spec.model, side, report)
                if mismatch:
                    return mismatch
                if not signals["position"]:
                    return "等待有效、未过期的关节位置反馈"
                return report.get("reasons", {}).get(name, "外部节点未声明此原语")
            # Old nodes remain compatible with basic model-supported gestures only.
            from hand_gesture_primitives.primitive_catalog import PRIMITIVE_CATALOG

            builtin = PRIMITIVE_CATALOG.get(name)
            if builtin and builtin.category in {"force", "vision"}:
                return "此感知原语需要升级外部节点及 v2 执行确认"
            if getattr(client, "_node_id", None):
                return "外部节点状态未确认，请检查节点后停止手势"

            reason = primitive_reason(prof, name, signals)
            if reason:
                return reason
            return "" if client.status.age_s() <= 2.0 else "等待外部原语节点状态"
        return primitive_reason(prof, name, signals)

    def catalogue(self, side, obs, observe_only=False):
        from linker_lerobot.hands.catalog import builtin_catalog
        from linker_lerobot.hands.poses import snapshot

        spec = self.spec(side)
        items = builtin_catalog(spec.model)
        for name, entry in self.pose_entries.get(side, {}).items():
            items.append(
                {
                    "name": f"named_pose:{name}",
                    "label": name,
                    "supported": True,
                    "category": "custom",
                    "group": "custom",
                    "description": entry.description,
                    "keyframe_count": len(entry.effective_keyframes()),
                    "revision": snapshot(entry)["revision"],
                    "supports_hold": True,
                    "hold_reason": "",
                }
            )
        for item in items:
            reason = self.reason(side, item["name"], obs)
            if not reason and observe_only:
                reason = "只读观察模式不接受动作指令"
            item.update(available=not bool(reason), reason=reason)
            if self.mode == "gesture_node" and not self._clients[side].supports_motion():
                item.update(supports_hold=False, hold_reason="外部节点需升级以支持按住推进")
        menu = self.menus.get(side, self._menu)
        return {
            "motion_controls": 1 if self.mode == "inprocess" or self._clients[side].supports_motion() else 0,
            "model": spec.model,
            "side": side,
            "primitives": items,
            "menu": menu.menu,
            "id_map": menu.order,
            "notice": self.notices.get(side),
        }

    def reject(self, side, exc):
        self.notices[side] = {
            "code": getattr(exc, "code", "primitive_failed"),
            "message": str(exc),
            "sequence": self.notices.get(side, {}).get("sequence", 0) + 1,
        }

    def select(self, side, name, obs, *, entry=None, preview=False, held=False):
        from linker_lerobot.hands.poses import PrimitiveRejectedError, snapshot

        reason = self.reason(side, name, obs) if entry is None else self.reason(side, "open", obs)
        if reason:
            raise PrimitiveRejectedError(reason)
        if held:
            from hand_gesture_primitives.workbench_motion import hold_reason

            reason = hold_reason(self.spec(side).model, name)
            if reason:
                raise PrimitiveRejectedError(reason)
        if entry is None and name.startswith("named_pose:"):
            entry = self.pose_entries[side][name.split(":", 1)[1]]
        if self.mode == "gesture_node":
            if preview:
                self._clients[side].preview(entry)
            else:
                self._clients[side].send_primitive(name, entry, held=held)
        else:
            q = self._hand_q(obs, self.spec(side))
            try:
                if not self._runners[side].select(
                    name, q, entry=entry, execution_kind="preview" if preview else None, held=held
                ):
                    raise PrimitiveRejectedError("此手型不支持该原语")
            except PrimitiveRejectedError:
                raise
            except Exception as exc:
                raise PrimitiveRejectedError(f"原语初始化失败：{exc}", "primitive_init_failed") from exc
            self._last_target.pop(side, None)
        self.notices.pop(side, None)
        self._held_names.pop(side, None)
        if held:
            self._held_names[side] = name
        self.accepted_inputs.add(side)
        if entry is not None and not preview and self.mode != "gesture_node":
            value = snapshot(entry)
            self.used_poses[f"{side}:{entry.name}:{value['revision']}"] = value

    def collect_confirmed_poses(self):
        from linker_lerobot.hands.poses import snapshot

        for side, client in self._clients.items():
            for entry in client.take_accepted_poses():
                value = snapshot(entry)
                self.used_poses[f"{side}:{entry.name}:{value['revision']}"] = value

    def cancel_pending(self, side=None):
        """Drop an armed-but-not-triggered gesture, e.g. when handing back to policy."""
        if side is None:
            self._pending_primitive.clear()
        else:
            self._pending_primitive.pop(side, None)

    def _hold_for_trigger(self, side, q, *, first):
        """Keep the measured pose while a trigger-gated gesture is armed.

        The gesture itself is not selected until the trigger moves, so primitives
        without progress support (``open`` and other static gestures) cannot start
        on the button press.
        """
        if self.mode == "gesture_node":
            if first:
                client = self._clients.get(side)
                if client is not None:
                    client.stop()
            return
        runner = self._runners.get(side)
        if runner is None:
            return
        target = runner.hold(q)
        if target is not None:
            self._last_target[side] = target
        else:
            self._last_target.pop(side, None)

    def stop_hand(self, side, obs, reason=""):
        self.spec(side)
        self._held_names.pop(side, None)
        self.cancel_pending(side)
        if self.mode == "gesture_node":
            self._clients[side].stop()
        else:
            target = self._runners[side].hold(self._hand_q(obs, self.spec(side)), reason)
            self._last_target.pop(side, None)
            if target is not None:
                self._last_target[side] = target
        if reason:
            self.reject(side, ValueError(reason))

    def live_target(self, side, positions, obs):
        from linker_lerobot.hands.poses import validate_q

        q = validate_q(self.spec(side).model, positions)
        self._held_names.pop(side, None)
        if self.mode == "gesture_node":
            from linker_lerobot.robots.hand.joint_tables import active_to_controller

            self._clients[side].live(active_to_controller(self.spec(side).model, q, side).tolist())
        else:
            runner = self._runners[side]
            self._last_target[side] = runner.live_target(q)

    def _hold_input(self, side, pid, previous, obs):
        from linker_lerobot.hands.poses import PrimitiveRejectedError

        menu = self.menus.get(side, self._menu)
        name = menu.name_of(pid) if pid >= 0 else None
        runner = self._runners.get(side)
        client = self._clients.get(side)
        if pid >= 0 and pid != previous:
            if name is None:
                raise PrimitiveRejectedError("按住推进的原语已失效，请重新选择")
            state = runner.status.playback_state if runner else client.snapshot().get("playback_state")
            if self._held_names.get(side) != name or state in {"completed", "idle", "failed"}:
                self.cancel_pending(side)
                self.select(side, name, obs, held=True)
        if side in self._held_names:
            running = name == self._held_names[side]
            if runner:
                runner.set_running(running)
            else:
                client.playback(running)

    def _valid_force(self, obs, side):
        keys = [f"{side}_hand.{f}.force" for f in ("thumb", "index", "middle", "ring", "pinky")]
        if all(k in obs and self.validity.get(k, True) and np.isfinite(obs[k]) for k in keys):
            return np.array([float(obs[k]) for k in keys])
        return None

    def action(self, action: RobotAction) -> RobotAction:
        from linker_lerobot.hands.poses import PrimitiveRejectedError

        obs = self.transition.get(TransitionKey.OBSERVATION) or {}
        self.accepted_inputs.clear()
        self.progress_inputs.clear()
        self.collect_confirmed_poses()
        for spec in self.hands:
            side = spec.side
            pid = int(round(float(action.pop(f"{side}_hand.primitive_id", -1))))
            hold_pid = int(round(float(action.pop(f"{side}_hand.hold_primitive_id", -1))))
            previous_hold = self._last_hold.get(side, -1)
            self._last_hold[side] = hold_pid
            progress = float(action.pop(f"{side}_hand.progress", -1.0))
            progress_changed = progress >= 0 and (
                (side in self.absolute_progress_sides or side in self.trigger_gated_sides)
                and pid >= 0
                or progress != self._last_progress.get(side, -1.0)
            )
            self._last_progress[side] = progress
            action.pop(f"{side}_hand.gripper", None)
            q = self._hand_q(obs, spec)
            menu = self.menus.get(side, self._menu)
            name = menu.name_of(pid) if pid >= 0 else None
            gated = side in self.trigger_gated_sides
            triggered = progress > 0.05
            selected_here = False
            if pid >= 0:
                try:
                    if name is None:
                        raise PrimitiveRejectedError("原语菜单项已失效，请重新选择")
                    if gated and not triggered:
                        # Arm only: hold the measured pose until the trigger moves.
                        self.accepted_inputs.add(side)
                        first = self._pending_primitive.get(side) != name
                        self._pending_primitive[side] = name
                        self._hold_for_trigger(side, q, first=first)
                    else:
                        self._pending_primitive.pop(side, None)
                        self.select(side, name, obs)
                        selected_here = True
                except PrimitiveRejectedError as exc:
                    self.cancel_pending(side)
                    self.reject(side, exc)
            elif gated and side in self._pending_primitive:
                # The button was released while armed; the trigger starts it.
                self.accepted_inputs.add(side)
                if triggered:
                    pending_name = self._pending_primitive.pop(side)
                    try:
                        self.select(side, pending_name, obs)
                        selected_here = True
                    except PrimitiveRejectedError as exc:
                        self.reject(side, exc)
                else:
                    self._hold_for_trigger(side, q, first=False)
            self._last_pid[side] = pid
            try:
                if pid < 0:
                    self._hold_input(side, hold_pid, previous_hold, obs)
            except PrimitiveRejectedError as exc:
                self.reject(side, exc)
            if side in self._held_names:
                progress_changed = False
            if self.mode == "gesture_node":
                client = self._clients[side]
                active = client.snapshot().get("active")
                if progress_changed and (selected_here or active not in {None, "hold"}):
                    client.progress(progress)
                    self.progress_inputs.add(side)
                continue
            runner = self._runners[side]
            if runner.active_name:
                # A preview is an immutable draft, not a saved library item.
                active_name = "open" if runner.status.execution_kind == "preview" else runner.active_name
                reason = self.reason(side, active_name, obs)
                if reason:
                    self.stop_hand(side, obs, reason)
            try:
                if progress_changed and runner._active is not None and runner.status.supports_progress:
                    runner.set_progress(progress)
                    self.progress_inputs.add(side)
                target = (
                    runner.tick(q, self._valid_force(obs, side), feedback_id=self.feedback_samples.get(side))
                    if q is not None
                    else None
                )
            except Exception as exc:
                target = runner.hold(q, f"原语执行失败：{exc}")
            if runner.status.settle_status == "failed":
                message = runner.status.hold_reason
                if self.notices.get(side, {}).get("message") != message:
                    self.reject(side, ValueError(message))
            if target is None:
                target = self._last_target.get(side)
            if target is not None:
                self._last_target[side] = target
                for i, j in enumerate(spec.joint_names):
                    action[f"{side}_hand.{j}.pos"] = float(target[i])
        for side in self.gripper_sides:
            action.pop(f"{side}_hand.hold_primitive_id", None)
            g = float(action.pop(f"{side}_hand.gripper", -1.0))
            action.pop(f"{side}_hand.primitive_id", None)
            action.pop(f"{side}_hand.progress", None)
            if g >= 0:
                action[f"{side}_arm.gripper.pos"] = float(np.clip(g, 0.0, 1.0))
        return action

    @staticmethod
    def _hand_q(obs: dict, spec: HandSpec) -> np.ndarray | None:
        try:
            return np.array([float(obs[f"{spec.side}_hand.{j}.pos"]) for j in spec.joint_names])
        except KeyError:
            return None

    @staticmethod
    def _force(obs: dict, side: str) -> np.ndarray | None:
        keys = [f"{side}_hand.{f}.force" for f in ("thumb", "index", "middle", "ring", "pinky")]
        if all(k in obs for k in keys):
            return np.array([float(obs[k]) for k in keys])
        return None

    def transform_features(self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]):
        act = features[PipelineFeatureType.ACTION]
        for k in list(act):
            if k.endswith((".primitive_id", ".hold_primitive_id", ".progress", "_hand.gripper")):
                act.pop(k, None)
        for spec in self.hands:
            for j in spec.joint_names:
                act[f"{spec.side}_hand.{j}.pos"] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))
        for side in self.gripper_sides:
            act[f"{side}_arm.gripper.pos"] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))
        return features

    @property
    def has_external_executors(self) -> bool:
        """Whether stopping a gesture requires an external acknowledgement."""
        return bool(self._clients)

    def reset(self) -> None:
        for r in self._runners.values():
            r.stop()
        self._last_pid.clear()
        self._last_progress.clear()
        self.cancel_pending()
        # Retain the input level: a reset/Home must not look like a fresh press.
        self._held_names.clear()
        self._last_target.clear()

    def close(self) -> None:
        """Stop every executor before releasing resources, retaining cleanup failures."""
        errors = []
        for runner in self._runners.values():
            try:
                runner.stop()
            except Exception as exc:
                errors.append(exc)
        self._last_pid.clear()
        self._last_progress.clear()
        self.cancel_pending()
        self._last_target.clear()
        stopping = []
        # Send both sides' stops before waiting for either acknowledgement.
        deadline = time.monotonic() + 2.0
        for client in self._clients.values():
            try:
                client.stop()
                stopping.append(client)
            except Exception as exc:
                errors.append(exc)
        for client in stopping:
            try:
                client.wait_stopped(timeout_s=max(0.0, deadline - time.monotonic()))
            except Exception as exc:
                errors.append(exc)
        if self._clients:
            try:
                self.collect_confirmed_poses()
            except Exception as exc:
                errors.append(exc)
        for client in self._clients.values():
            try:
                client.close()
            except Exception as exc:
                errors.append(exc)
        self._clients.clear()
        if errors:
            raise RuntimeError("Hand shutdown failed: " + "; ".join(map(str, errors))) from errors[0]
