"""Save measured right arm/hand joints and restore them through the existing drivers."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import time
import uuid
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

import draccus
import numpy as np
from filelock import FileLock

from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.robots.arm import make_arm_backend
from linker_lerobot.robots.config import LinkerArmHandRobotConfig
from linker_lerobot.robots.hand import make_hand_backend

LOG = logging.getLogger(__name__)
SCHEMA = "linker_right_initial_pose_v1"
SIDE_SCHEMA = "linker_side_initial_pose_v1"
# Each controller scales SDK motion by its own speed_override (read 2026-11-18:
# left 0.31, right 0.80). A shared jointSpeed therefore moves the right arm
# about 2.6x faster; scale the right command to the left arm's effective speed.
SIDE_VELOCITY_SCALE = {"left": 1.0, "right": 0.31 / 0.80}


def device_side(device):
    return getattr(device, "side", "right")


def side_label(device):
    return "左" if device_side(device) == "left" else "右"


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("必须是有限正数")
    return value


def load_config(path: Path) -> LinkerArmHandRobotConfig:
    root = Path(__file__).resolve().parents[3]
    text = path.read_text(encoding="utf-8")
    text = text.replace("@PROJECT_ROOT@", str(root)).replace("@STATION_ROOT@", str(path.resolve().parent))
    source = json.loads(text)
    if not isinstance(source, dict) or not isinstance(source.get("robot", source), dict):
        raise ValueError("配置必须是 robot 对象或包含 robot 的预设对象")
    robot = copy.deepcopy(source.get("robot", source))
    if robot.get("side", "right") not in {"right", "both"}:
        raise ValueError("配置中没有右臂")
    arm = robot.get("right_arm") or robot.get("arm")
    hand = robot.get("right_hand") or robot.get("hand")
    if not isinstance(arm, dict) or not isinstance(hand, dict) or hand.get("type") == "none":
        raise ValueError("需要同时配置右臂和右手")
    if arm.get("type") not in {"mock", "ros2_joint_trajectory", "ros2_pico_servo"}:
        raise ValueError("支持 mock 或 Rokae 的 ros2_joint_trajectory / ros2_pico_servo 后端")
    if hand.get("type") not in {"mock", "ros2_control_forward", "linkerhand_cb"}:
        raise ValueError("不支持此右手后端")
    if (arm["type"] == "mock") != (hand["type"] == "mock"):
        raise ValueError("初始位姿工具要求臂手均为真机，或均为 mock")
    if arm["type"] != "mock" and not arm.get("joint_names"):
        raise ValueError("真机必须明确指定右臂 joint_names")
    if arm.get("urdf_path"):
        arm["urdf_path"] = str((path.resolve().parent / arm["urdf_path"]).resolve())
    # Only right-side backends are instantiated; camera/teleop configuration is irrelevant here.
    robot.update(
        side="right",
        arm=arm,
        hand=hand,
        cameras={},
        publish_descriptor=False,
        publish_unified_joint_topics=False,
    )
    for key in ("left_arm", "right_arm", "left_hand", "right_hand"):
        robot.pop(key, None)
    robot.pop("type", None)
    result = draccus.decode(LinkerArmHandRobotConfig, robot)
    for value in (result.stale_timeout_s, result.connect_timeout_s):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("反馈过期阈值和连接超时必须是有限正数")
    return result


def read_joints(backend, stale_timeout_s):
    state = backend.read_state()
    if state is None or not math.isfinite(state.age_s) or not 0 <= state.age_s <= stale_timeout_s:
        raise RuntimeError("臂/手反馈缺失或过期，请检查驱动")
    values = np.asarray(state.q, dtype=float)
    names = backend.joint_names
    if (
        not names
        or len(set(names)) != len(names)
        or values.shape != (len(names),)
        or not np.isfinite(values).all()
    ):
        raise ValueError("关节反馈维度、名称或数值无效")
    return values.copy()


def measured(device):
    return {key: read_joints(getattr(device, key), device.config.stale_timeout_s) for key in ("arm", "hand")}


def check_targets(device, values):
    device.arm.guard().check(values["arm"], safe=True)
    lo, hi = device.hand.limits()
    if np.any(values["hand"] < lo - 1e-6) or np.any(values["hand"] > hi + 1e-6):
        raise ValueError("手部位姿超出关节范围")


def model_hash(device):
    path = device.arm.config.urdf_path
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


def capture_pose(device, timeout_s=10.0):
    """Require a stable, fresh window; never save a command as an observation."""
    deadline = time.monotonic() + timeout_s
    anchor = None
    stable_since = 0.0
    while time.monotonic() < deadline:
        device.check_ready()
        values = measured(device)
        check_targets(device, values)
        now = time.monotonic()
        if anchor is None or any(np.max(np.abs(values[k] - anchor[k])) > 0.01 for k in values):
            anchor, stable_since = values, now
        if now - stable_since >= 0.4:
            return {
                "schema": SCHEMA if device_side(device) == "right" else SIDE_SCHEMA,
                "side": device_side(device),
                "units": "rad",
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "robot_id": device.robot_id,
                "urdf_sha256": model_hash(device),
                "arm": {"joint_names": list(device.arm.joint_names), "positions": values["arm"].tolist()},
                "hand": {
                    "model": device.hand.model,
                    "joint_names": list(device.hand.joint_names),
                    "positions": values["hand"].tolist(),
                },
            }
        time.sleep(0.02)
    raise TimeoutError(
        f"位姿未稳定：请停止拖动/遥操，保持{side_label(device)}臂和{side_label(device)}手静止后重新保存"
    )


def validate_pose(pose, *, side="right"):
    if (
        side not in {"left", "right"}
        or not isinstance(pose, dict)
        or pose.get("schema") != (SCHEMA if side == "right" else SIDE_SCHEMA)
        or pose.get("side") != side
        or pose.get("units") != "rad"
    ):
        raise ValueError(f"初始位姿文件格式错误（要求 {side} / rad / v1）")
    for key in ("arm", "hand"):
        group = pose.get(key)
        if not isinstance(group, dict):
            raise ValueError(f"初始位姿缺少 {key}")
        names, values = group.get("joint_names"), group.get("positions")
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(n, str) or not n for n in names)
            or len(set(names)) != len(names)
            or not isinstance(values, list)
            or len(names) != len(values)
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
        ):
            raise ValueError(f"{key} 关节名称/角度无效，不能包含重复项、NaN 或 Infinity")
    if not isinstance(pose.get("robot_id"), str) or not pose["robot_id"]:
        raise ValueError("位姿缺少 robot_id")
    if not isinstance(pose["hand"].get("model"), str):
        raise ValueError("位姿缺少手型")
    return pose


def pose_targets(device, pose):
    validate_pose(pose, side=device_side(device))
    if pose["robot_id"] != device.robot_id:
        raise ValueError("位姿所属机械臂与当前驱动不一致，请在当前设备重新保存")
    if pose.get("urdf_sha256") != model_hash(device):
        raise ValueError("机械臂模型已变化，请重新保存初始位姿")
    if pose["hand"]["model"] != device.hand.model:
        raise ValueError(f"位姿手型与当前{side_label(device)}手不一致")
    result = {}
    for key in ("arm", "hand"):
        group, backend = pose[key], getattr(device, key)
        if set(group["joint_names"]) != set(backend.joint_names):
            raise ValueError(f"{key} 关节名称与当前设备不一致")
        by_name = dict(zip(group["joint_names"], group["positions"], strict=True))
        result[key] = np.array([by_name[n] for n in backend.joint_names], dtype=float)
    check_targets(device, result)
    return result


def save_pose(path, pose, *, overwrite=False):
    validate_pose(pose, side=pose.get("side", "right") if isinstance(pose, dict) else "right")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=0):
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} 已存在；更新初始位姿请加 --overwrite")
        atomic_write_json(path, pose)


def wait_until_arrived(device, targets, timeout_s, arm_tolerance, hand_tolerance=None):
    deadline, stable_since = time.monotonic() + timeout_s, None
    while time.monotonic() < deadline:
        device.check_ready()
        values = measured(device)
        reached = np.max(np.abs(values["arm"] - targets["arm"])) <= arm_tolerance
        if hand_tolerance is not None:
            reached &= np.max(np.abs(values["hand"] - targets["hand"])) <= hand_tolerance
        now = time.monotonic()
        stable_since = (now if stable_since is None else stable_since) if reached else None
        if stable_since is not None and now - stable_since >= 0.4:
            return values
        time.sleep(0.02)
    raise TimeoutError("实测关节未到达预设位姿；请检查障碍物、手部负载和驱动状态")


def hand_joint_diagnostic(hand, target, measured, command, index):
    """Describe one measured joint without treating ROS publication as device acknowledgement."""
    from linker_lerobot.robots.hand import joint_tables

    name = hand.joint_names[index]
    spec = next((item for item in joint_tables.joint_specs(hand.model) if item.name == name), None)

    def value(rad):
        if spec is None:
            return f"{rad:.6f} rad"
        ratio = (rad - spec.lower) / (spec.upper - spec.lower)
        sdk = 255 * (1 - ratio if spec.invert else ratio)
        return f"{rad:.6f} rad / {sdk:.1f} SDK"

    return f"{name} 目标 {value(target[index])}；实测 {value(measured[index])}；命令 {value(command[index])}"


def hold_hand_after_failure(device):
    """Request a fresh measured hold while the CLI still owns a valid ROS context."""
    device.hand.write_targets(read_joints(device.hand, device.config.stale_timeout_s))
    delivery = getattr(device.hand, "wait_for_command_delivery", None)
    if delivery is not None:
        if not delivery(timeout_s=1.0):
            raise RuntimeError(f"{side_label(device)}手保持指令的 ROS 交付未确认")
        LOG.info(f"{side_label(device)}手保持指令已交付到 ROS 订阅者；机械停止状态仍需现场核对")
    else:
        LOG.info(f"{side_label(device)}手保持指令已提交；机械停止状态仍需现场核对")


def restore_pose(
    device,
    pose,
    *,
    velocity_scale=0.2,
    acceleration_scale=0.5,
    hand_speed=0.3,
    timeout_s=120.0,
    arm_tolerance=0.02,
    hand_tolerance=0.035,
    stall_timeout_s=5.0,
    dry_run=False,
):
    for value in (
        velocity_scale,
        acceleration_scale,
        hand_speed,
        timeout_s,
        arm_tolerance,
        hand_tolerance,
        stall_timeout_s,
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("运动参数必须是有限正数")
    if velocity_scale > 0.2 or hand_speed > 1.0:
        raise ValueError("初始位姿恢复限制：velocity-scale <= 0.2，hand-speed <= 1 rad/s")
    if not 0.2 <= acceleration_scale <= 1.5:
        raise ValueError("初始位姿恢复限制：acceleration-scale 必须在 [0.2, 1.5]")
    period = 0.02
    step = hand_speed * period
    limit = device.hand.config.max_relative_target
    if limit is not None:
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError(f"{side_label(device)}手 max_relative_target 必须为有限正数")
        step = min(step, limit)
    # Arrival accuracy and command tracking lead serve different purposes:
    # tying lead to tolerance can stall a hand whose deadband exceeds tolerance.
    # Use the configured bound without increasing the ramp speed or relaxing
    # measured arrival. With no configured bound, retain the conservative lead
    # instead of letting commands accumulate arbitrarily far from feedback.
    arrival_tolerance = hand_tolerance if limit is None else min(hand_tolerance, limit)
    lead = limit if limit is not None else max(step, arrival_tolerance)
    device.check_ready()
    targets = pose_targets(device, pose)
    current = measured(device)
    check_targets(device, current)
    device.ensure_exclusive()
    LOG.info(
        f"{side_label(device)}臂最大偏差 %.4f rad；{side_label(device)}手最大偏差 %.4f rad",
        np.max(np.abs(current["arm"] - targets["arm"])),
        np.max(np.abs(current["hand"] - targets["hand"])),
    )
    if dry_run:
        return current
    if hasattr(device.arm, "pose_replay"):
        from linker_lerobot.sim_workbench.pose_replay import replay_group

        replay_group(
            device, device.arm, targets["arm"], velocity_scale, acceleration_scale, timeout_s, arm_tolerance
        )
        replay_group(
            device, device.hand, targets["hand"], hand_speed, acceleration_scale, timeout_s, arrival_tolerance
        )
        return wait_until_arrived(device, targets, min(timeout_s, 10.0), arm_tolerance, arrival_tolerance)
    # Keep the current hand shape while the arm moves. No gesture runner is started.
    if np.max(np.abs(current["arm"] - targets["arm"])) > arm_tolerance:
        device.move_arm(targets["arm"], velocity_scale, acceleration_scale, timeout_s)
    wait_until_arrived(device, targets, min(timeout_s, 10.0), arm_tolerance)
    LOG.info(
        f"{side_label(device)}臂已到位，正在恢复{side_label(device)}手（到位容差 %.4f rad，命令 lead %.4f rad）",
        arrival_tolerance,
        lead,
    )
    deadline, stable_since = time.monotonic() + timeout_s, None
    values = measured(device)
    command = values["hand"].copy()
    lower, upper = device.hand.limits()
    progress_quantum = np.maximum((np.asarray(upper) - np.asarray(lower)) / 510.0, 1e-8)
    best_error = np.abs(command - targets["hand"])
    last_progress = np.full(len(command), time.monotonic())
    next_status = time.monotonic()
    try:
        while time.monotonic() < deadline:
            device.check_ready()
            device.ensure_exclusive()
            values = measured(device)
            if np.max(np.abs(values["arm"] - targets["arm"])) > arm_tolerance:
                raise RuntimeError(
                    f"恢复{side_label(device)}手期间{side_label(device)}臂偏离初始位姿，已停止"
                )
            # Rate-limit against both the previous command and measured feedback;
            # a stalled finger must not accumulate a distant target.
            low = np.maximum(command - step, values["hand"] - lead)
            high = np.minimum(command + step, values["hand"] + lead)
            if np.any(low > high + 1e-6):
                raise RuntimeError(f"{side_label(device)}手反馈突然变化，已停止恢复")
            command = np.clip(targets["hand"], low, high)
            # A cancellation can arrive while feedback/targets are prepared.
            device.check_ready()
            device.hand.write_targets(command)
            now = time.monotonic()
            error = np.abs(values["hand"] - targets["hand"])
            improved = error < best_error - progress_quantum
            best_error[improved] = error[improved]
            last_progress[improved] = now
            # Judge a stalled actuator only once the bounded command is waiting
            # at its tracking envelope or final target. Slow ramps must not be
            # mistaken for a stall before they can cross hardware quantization.
            saturated = (np.abs(command - targets["hand"]) < 1e-8) | (
                np.abs(command - values["hand"]) >= lead - 1e-8
            )
            waiting = saturated & (error > arrival_tolerance)
            last_progress[~waiting] = now
            stuck = np.flatnonzero(waiting & (now - last_progress >= stall_timeout_s))
            worst = int(np.argmax(error))
            if now >= next_status:
                LOG.info(
                    f"{side_label(device)}手恢复进度：%s；无进展 %.1f s",
                    hand_joint_diagnostic(device.hand, targets["hand"], values["hand"], command, worst),
                    now - last_progress[worst],
                )
                next_status = now + 1.0
            if len(stuck):
                index = int(stuck[np.argmax(error[stuck])])
                raise TimeoutError(
                    f"{side_label(device)}手恢复停滞，未确认到位："
                    + hand_joint_diagnostic(device.hand, targets["hand"], values["hand"], command, index)
                    + f"；目标受 lead {lead:.4f} rad 约束且实测已 {now - last_progress[index]:.1f} s 无进展"
                )
            reached = np.max(error) <= arrival_tolerance
            # Reach the exact target command too; loose tolerances must not truncate the ramp.
            reached &= np.max(np.abs(command - targets["hand"])) < 1e-8
            stable_since = (now if stable_since is None else stable_since) if reached else None
            if stable_since is not None and now - stable_since >= 0.4:
                return values
            time.sleep(period)
        worst = int(np.argmax(np.abs(values["hand"] - targets["hand"])))
        raise TimeoutError(
            f"{side_label(device)}手恢复超时，未确认到位："
            + hand_joint_diagnostic(device.hand, targets["hand"], values["hand"], command, worst)
            + f"；实测差 {values['hand'][worst] - targets['hand'][worst]:+.4f} rad，"
            + f"命令差 {command[worst] - targets['hand'][worst]:+.4f} rad，"
            + f"到位容差 {arrival_tolerance:.4f} rad，lead {lead:.4f} rad"
        )
    except BaseException:
        try:
            hold_hand_after_failure(device)
        except Exception:
            LOG.error(f"{side_label(device)}手保持指令未确认，请检查设备", exc_info=True)
        raise


def wait_future(future, timeout_s, tick=lambda: None):
    deadline = time.monotonic() + timeout_s
    while not future.done():
        if time.monotonic() >= deadline:
            raise TimeoutError("驱动请求超时")
        tick()
        time.sleep(0.02)
    return future.result()


class RightDevice:
    """Connect only the right feedback/hand interfaces and the existing Rokae action."""

    def __init__(self, config, *, cancellation=None):
        self.side = "right"
        self.config = config
        self.cancellation = cancellation
        self.arm = make_arm_backend(config.arm, "right")
        self.hand = make_hand_backend(config.hand, "right")
        self.mock = config.arm.type == "mock"
        self.robot_id = "mock" if self.mock else ""
        self.ctx = self.safety = None
        self._cleanup = ExitStack()

    def __enter__(self):
        try:
            if not self.mock:
                from linker_lerobot.robots.arm.recovery_client import RosRecoveryClient
                from linker_lerobot.ros2.context import Ros2Context

                self.ctx = Ros2Context.acquire(
                    node_name="right_initial_pose_" + uuid.uuid4().hex[:8],
                    install_signal_handlers=self.cancellation is None,
                )
                self._cleanup.callback(self.ctx.release)
                self.safety = RosRecoveryClient(self.ctx, "right")
                self._cleanup.callback(self.safety.close)
            for backend in (self.arm, self.hand):
                self._cleanup.callback(backend.disconnect)
                backend.connect(self.ctx)
            deadline = time.monotonic() + self.config.connect_timeout_s
            while True:
                try:
                    self.check_ready()
                    measured(self)
                    break
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            if self.safety:
                self.arm.install_controller_limits(self.safety.profile)
                self.robot_id = self.safety.profile.robot_id
                if not self.robot_id or len(self.arm.joint_names) != 7:
                    raise ValueError("需要具有有效设备标识的 Rokae 七轴机械臂")
            return self
        except BaseException:
            self._cleanup.close()
            raise

    def __exit__(self, *args):
        self._cleanup.close()

    def _check_cancelled(self):
        cancellation = getattr(self, "cancellation", None)
        if cancellation is not None:
            cancellation.check()

    def check_ready(self):
        self._check_cancelled()
        if self.safety:
            self.safety.poll()
            if not self.safety.control_ready or self.safety.dragging:
                raise RuntimeError(
                    f"{side_label(self)}臂尚未就绪，请结束拖动/恢复流程：" + self.safety.detail
                )
            if self.robot_id and self.safety.profile.robot_id != self.robot_id:
                raise RuntimeError("驱动设备标识已改变")

    def ensure_exclusive(self):
        self._check_cancelled()
        if self.ctx is None:
            return
        node = self.ctx.node
        arm_topic = getattr(
            self.arm, "command_topic", f"/{device_side(self)}_arm_controller/joint_trajectory"
        )
        hand_topic = getattr(self.hand, "command_topic", getattr(self.hand, "cmd_topic", ""))
        controller = getattr(self.arm, "controller", f"/{device_side(self)}_arm_controller")
        topics = [
            arm_topic,
            hand_topic,
            controller + "/session",
            self.config.ros_namespace.rstrip("/") + "/joint_commands",
        ]
        for topic in filter(None, topics):
            publishers = node.get_publishers_info_by_topic(topic)
            own_name = (node.get_name(), node.get_namespace())
            if hasattr(node, "publishers"):
                own_count = sum(pub.topic_name == topic for pub in node.publishers)
                same_name = sum((info.node_name, info.node_namespace) == own_name for info in publishers)
                if same_name > own_count:
                    raise RuntimeError(f"{topic} 仍有同名节点控制发布者；请停止其他控制进程")
            for info in publishers:
                if (info.node_name, info.node_namespace) != (node.get_name(), node.get_namespace()):
                    raise RuntimeError(
                        f"{topic} 仍有控制发布者 {info.node_name}；请在录制界面使用初始位姿，或通过 --session-url 交给 Session 执行；独立控制进程需停止"
                    )

    def move_arm(self, target, velocity_scale, acceleration_scale, timeout_s):
        if self.mock:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                self.check_ready()
                self.ensure_exclusive()
                current = read_joints(self.arm, self.config.stale_timeout_s)
                command = current + np.clip(target - current, -velocity_scale * 0.02, velocity_scale * 0.02)
                self.arm.write_targets(command)
                if np.max(np.abs(current - target)) < 0.005:
                    self.arm.write_targets(target)
                    return
                time.sleep(0.02)
            self.arm.write_targets(current)
            raise TimeoutError(f"Mock {side_label(self)}臂恢复超时")
        from rclpy.action import ActionClient
        from rokae_control_msgs.action import ExecuteArmSdk

        velocity_scale = float(velocity_scale) * SIDE_VELOCITY_SCALE.get(self.side, 1.0)
        action_name = f"/{device_side(self)}_arm/sdk/execute"
        action = ActionClient(self.ctx.node, ExecuteArmSdk, action_name)
        self._cleanup.callback(action.destroy)
        if not action.wait_for_server(timeout_sec=self.config.connect_timeout_s):
            raise RuntimeError(f"缺少 {action_name}；请使用本仓库匹配版本的臂驱动")
        self.check_ready()
        self.ensure_exclusive()
        goal = ExecuteArmSdk.Goal()
        goal.command.operation = "move_abs_j"
        goal.command.positions = target.tolist()
        # The controller derives a base joint velocity from this end-effector
        # speed and then scales it by jointSpeed, so the default 50 (10% bucket)
        # made every velocity_scale change ~10x smaller than intended.
        goal.command.speed = 200.0
        # ROS float64 setters can skip Python type checks. In a release build,
        # assigning an int can silently serialize as a subnormal double.
        goal.command.velocity_scale = float(velocity_scale)
        goal.command.acceleration_scale = float(acceleration_scale)
        goal.command.zone = 0.0
        goal.command.timeout_sec = float(timeout_s)
        LOG.info(
            "开始恢复%s臂（SDK 关节速度比例 %.1f%%，加速度比例 %.1f%%）",
            side_label(self),
            100 * velocity_scale,
            100 * acceleration_scale,
        )
        execute_arm_goal(action, goal, timeout_s, self.ensure_exclusive, side=device_side(self))
        # CM feedback is intentionally unavailable during SDK handover. Require
        # a new recovery-state reply after the action before checking arrival.
        self.safety._last_state = 0.0
        deadline = time.monotonic() + self.config.connect_timeout_s
        while True:
            try:
                self.check_ready()
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)


def execute_arm_goal(action, goal, timeout_s, tick, *, side="right"):
    """Cancel a pending goal directly, while its action client is still alive."""
    tick()  # Refuse a new SDK goal when cancellation/conflict is already known.
    started = time.monotonic()
    accepted = action.send_goal_async(goal)
    handle = result = None
    try:
        handle = wait_future(accepted, 5.0, tick)
        if not handle.accepted:
            raise RuntimeError("驱动拒绝恢复指令；未执行运动")
        result = handle.get_result_async()
        response = wait_future(result, timeout_s + 20.0, tick)
        LOG.info(
            "%s臂 SDK 结果：status=%s code=%s stop_confirmed=%s elapsed=%.2fs %s",
            "左" if side == "left" else "右",
            response.status,
            response.result.code,
            response.result.stop_confirmed,
            time.monotonic() - started,
            response.result.message,
        )
        if response.status != 4 or response.result.code != 0 or not response.result.stop_confirmed:
            raise RuntimeError(("左" if side == "left" else "右") + "臂恢复失败：" + response.result.message)
    except BaseException:
        try:
            # An acceptance timeout is uncertain. Allow a late reply while the
            # client is alive, then cancel synchronously from this worker. rclpy
            # schedules done callbacks on its executor, even for completed
            # futures, so those callbacks may otherwise run after destruction.
            if handle is None:
                handle = wait_future(accepted, 5.0)
            if handle.accepted:
                if result is None:
                    result = handle.get_result_async()
                if not result.done():
                    handle.cancel_goal_async()
                response = wait_future(result, 10.0)
                if not response.result.stop_confirmed:
                    raise RuntimeError(getattr(response.result, "message", "停止未确认"))
        except BaseException:
            LOG.error(
                "%s臂停止未确认，请检查驱动/急停；不要自动重试恢复",
                "左" if side == "left" else "右",
                exc_info=True,
            )
        raise


def build_parser():
    parser = argparse.ArgumentParser(description="保存/恢复右臂与右手初始位姿；只连接已有驱动")
    parser.add_argument("operation", choices=("save", "restore", "show"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--station", type=Path, help="站点目录，读取 preset.json；默认使用 STATION_DIR")
    source.add_argument("--config", type=Path, help="采集预设 JSON 或 robot JSON（双臂配置只使用右侧）")
    parser.add_argument("--file", type=Path, help="位姿文件；默认 <station>/right_initial_pose.json")
    parser.add_argument(
        "--session-url", help="通过运行中的网页 Session 执行，例如 http://127.0.0.1:8899；站点默认自动发现"
    )
    parser.add_argument("--overwrite", action="store_true", help="save 时替换已有初始位姿")
    parser.add_argument("--dry-run", action="store_true", help="restore 时读取并校验，不发运动指令")
    parser.add_argument(
        "--velocity-scale", type=positive, default=0.2, help="SDK 关节速度比例，默认 0.2，最大 0.2"
    )
    parser.add_argument(
        "--acceleration-scale",
        type=positive,
        default=0.5,
        help="SDK 加速度比例，范围 0.2-1.5，默认 0.5",
    )
    parser.add_argument(
        "--hand-speed", type=positive, default=0.3, help="手部目标速度上限 rad/s，默认 0.3，最大 1"
    )
    parser.add_argument("--timeout", type=positive, default=120.0, help="各运动阶段超时秒数")
    parser.add_argument("--arm-tolerance", type=positive, default=0.02, help="右臂到位容差 rad")
    parser.add_argument("--hand-tolerance", type=positive, default=0.035, help="右手到位容差 rad")
    return parser


def session_operation(args, station, path):
    """Delegate to the owning Session; never fall back after a request was sent."""
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    url = args.session_url
    if not url and station and (station / "station.json").is_file():
        metadata = json.loads((station / "station.json").read_text(encoding="utf-8"))
        port = metadata.get("ui_port")
        if port:
            url = f"http://127.0.0.1:{int(port)}"
    if not url:
        return False
    url = url.rstrip("/")

    def call(route, body=None):
        request = Request(
            url + route,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=15 if body is not None else 2) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Session 请求失败：{exc.read().decode()}") from exc

    try:
        status = call("/api/session/status")
    except (URLError, TimeoutError):
        if args.session_url:
            raise RuntimeError("无法连接指定 Session 服务") from None
        return False
    if status.get("state") not in {"teleop", "recording"}:
        if args.session_url:
            raise RuntimeError("没有已连接的 Session")
        if status.get("state") in {"connecting", "stopping"}:
            raise RuntimeError("Session 正在连接/断开，请稍后重试")
        return False
    state = status.get("initial_pose")
    if not state:
        raise RuntimeError("运行中的网页服务尚未支持初始位姿；请更新并重启网页服务一次")
    if station and state.get("station") != str(station.resolve()):
        raise ValueError("运行中的 Session 不属于指定站点，未执行操作")
    pose_file = (state.get("sides") or {}).get("right", state)
    if (station or args.file) and Path(pose_file["path"]).resolve() != path.resolve():
        raise ValueError(f"Session 使用 {pose_file['path']}；在线操作请使用该位姿文件")
    session_id = status["session_id"]
    body = {
        "operation": args.operation,
        "side": "right",
        "expected_session_id": session_id,
        "overwrite": args.overwrite,
        "dry_run": args.dry_run,
        "velocity_scale": args.velocity_scale,
        "acceleration_scale": args.acceleration_scale,
        "hand_speed": args.hand_speed,
        "timeout_s": args.timeout,
        "arm_tolerance": args.arm_tolerance,
        "hand_tolerance": args.hand_tolerance,
    }
    accepted = call("/api/session/initial-pose", body)
    operation_id = accepted["operation_id"]
    LOG.info("由采集 Session 执行，保持设备连接：%s", pose_file["path"])
    deadline = time.monotonic() + 2 * args.timeout + 90
    try:
        while time.monotonic() < deadline:
            status = call("/api/session/status")
            state = status.get("initial_pose") or {}
            if status.get("session_id") != session_id or state.get("operation_id") != operation_id:
                raise RuntimeError("Session 或位姿操作已改变，请在录制界面核对状态")
            if not state.get("busy"):
                if state.get("success") is False or state.get("stage") == "failed":
                    raise RuntimeError(state.get("error") or "初始位姿操作失败")
                print(state.get("message", "操作完成"))
                if state.get("paused"):
                    print("遥操作仍暂停：请松开手柄输入，并在录制界面核对状态")
                return True
            time.sleep(0.2)
        raise TimeoutError("等待初始位姿操作超时，请在录制界面核对状态")
    except BaseException:
        try:
            call(
                "/api/session/initial-pose",
                {
                    "operation": "cancel",
                    "side": "right",
                    "expected_session_id": session_id,
                    "expected_operation_id": operation_id,
                },
            )
        except Exception:
            LOG.error("取消请求未确认，请在录制界面检查停止状态")
        raise


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    station = args.station
    station_env = os.environ.get("LINKER_STATION_DIR") or os.environ.get("STATION_DIR")
    if station is None and args.config is None and station_env:
        station = Path(station_env)
    path = args.file or (
        (station / "right_initial_pose.json") if station else Path("outputs/right_initial_pose.json")
    )
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Importing the robot stack installs a root handler at WARNING, which makes
    # basicConfig a no-op. Set this tool's logger explicitly so the long hand
    # ramp and its arrival diagnostics remain visible in the launch log.
    LOG.setLevel(logging.INFO)
    try:
        if args.operation == "show":
            print(
                json.dumps(
                    validate_pose(json.loads(path.read_text(encoding="utf-8"))), ensure_ascii=False, indent=2
                )
            )
            return
        config_path = args.config or (station / "preset.json" if station else None)
        if args.overwrite and args.operation != "save" or args.dry_run and args.operation != "restore":
            raise ValueError("--overwrite 仅用于 save；--dry-run 仅用于 restore")
        if session_operation(args, station, path):
            return
        if config_path is None:
            raise ValueError("请指定 --station 或 --config，或设置 STATION_DIR")
        if args.operation == "save" and path.exists() and not args.overwrite:
            raise FileExistsError(f"{path} 已存在；更新请加 --overwrite")
        pose = (
            validate_pose(json.loads(path.read_text(encoding="utf-8")))
            if args.operation == "restore"
            else None
        )
        config = load_config(config_path)
        from linker_lerobot.scripts.pose_cancellation import PoseCancellation

        with PoseCancellation() as cancellation, RightDevice(config, cancellation=cancellation) as device:
            if args.operation == "save":
                pose = capture_pose(device, timeout_s=min(args.timeout, 10.0))
                save_pose(path, pose, overwrite=args.overwrite)
                print(
                    f"已保存右臂 {len(pose['arm']['positions'])} 轴 + 右手 {len(pose['hand']['positions'])} 轴实测初始位姿：{path}"
                )
            else:
                restore_pose(
                    device,
                    pose,
                    velocity_scale=args.velocity_scale,
                    acceleration_scale=args.acceleration_scale,
                    hand_speed=args.hand_speed,
                    timeout_s=args.timeout,
                    arm_tolerance=args.arm_tolerance,
                    hand_tolerance=args.hand_tolerance,
                    dry_run=args.dry_run,
                )
                print(
                    "检查通过，未发送运动指令"
                    if args.dry_run
                    else "右臂与右手已恢复到预设初始位姿（实测反馈确认）"
                )
    except KeyboardInterrupt:
        raise SystemExit("恢复已中断，请核对上方停止状态") from None
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"错误：{exc}\n")


if __name__ == "__main__":
    main()
