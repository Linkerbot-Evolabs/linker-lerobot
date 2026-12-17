"""Teleop session control: connect robot + teleop, live status, camera preview, recording."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response, StreamingResponse

from linker_lerobot.data.preset_policy import FixedPresetConflictError, PresetPolicyError, load_policy
from linker_lerobot.data.recording import RecordingSelection
from linker_lerobot.recording.session import SessionConflict
from linker_lerobot.web.deps import get_state
from linker_lerobot.web.origin import MEDIA_HEADERS, websocket_origin_allowed
from linker_lerobot.web.schemas import (
    ArmRecoveryRequest,
    InitialPoseRequest,
    MarkInvalidRequest,
    PolicyActionRequest,
    PrimitiveRequest,
    RecordStartRequest,
    RecordStopRequest,
    ReleaseControlRequest,
    RolloutRequest,
    SessionStartRequest,
    SessionValidateRequest,
    SimulationDragRequest,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/session", tags=["session"])


def _await_request(future, timeout=10):
    from linker_lerobot.hands.poses import PrimitiveRejectedError

    try:
        return future.result(timeout=timeout)
    except PrimitiveRejectedError as exc:
        raise HTTPException(
            409 if exc.code == "revision_conflict" else 400, {"code": exc.code, "message": exc.reason}
        ) from exc
    except SessionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except TimeoutError as exc:
        future.cancel()
        raise HTTPException(504, "Session operation timed out; check session status") from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc


def _decode_configs(body: SessionStartRequest):
    import draccus

    import linker_lerobot.teleoperators  # noqa: F401
    from lerobot.robots.config import RobotConfig
    from lerobot.teleoperators.config import TeleoperatorConfig
    from linker_lerobot.robots import LinkerArmHandRobotConfig

    st = get_state()
    robot_d, teleop_d, fps = body.robot, body.teleop, body.fps
    primitive_speed = body.primitive_speed
    if body.preset:
        preset = st.data.presets.get(body.preset)
        if preset is None:
            from linker_lerobot.web.presets import BUILTIN_PRESETS

            preset = next((p for p in BUILTIN_PRESETS if p.name == body.preset), None)
        if preset is None:
            raise HTTPException(404, f"preset {body.preset!r} not found")
        robot_d = robot_d or preset.robot
        teleop_d = teleop_d if "teleop" in body.model_fields_set else preset.teleop
        fps = body.fps if "fps" in body.model_fields_set else preset.fps
        primitive_speed = (
            body.primitive_speed if "primitive_speed" in body.model_fields_set else preset.primitive_speed
        )
        if "hand_mode" not in body.model_fields_set:
            body.hand_mode = preset.hand_mode
        if "recording" not in body.model_fields_set:
            body.recording = preset.recording.model_copy(deep=True)
        if "include_images" not in body.model_fields_set:
            body.include_images = preset.include_images
    if not robot_d:
        raise HTTPException(400, "robot config or preset required")
    try:
        load_policy(st.data.root).require_session(body, robot_d, teleop_d, fps, primitive_speed)
    except PresetPolicyError as exc:
        raise HTTPException(503, str(exc)) from exc
    except FixedPresetConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    try:
        # decode through the registry base when a `type` key is present (draccus rejects `type` on concrete classes)
        robot_d = {"type": "linker_arm_hand", **robot_d} if "type" not in robot_d else robot_d
        robot_cfg = draccus.decode(RobotConfig, robot_d)
        teleop_cfg = draccus.decode(TeleoperatorConfig, teleop_d) if teleop_d else None
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"invalid config: {exc}") from exc
    if not isinstance(robot_cfg, LinkerArmHandRobotConfig):
        raise HTTPException(400, f"robot.type must be linker_arm_hand, got {robot_d.get('type')!r}")
    return robot_cfg, teleop_cfg, fps, primitive_speed


def _pico_site_validation(
    body: SessionStartRequest, teleop_cfg, robot_cfg
) -> tuple[list[str], list[str], dict | None]:
    """Validate a Pico config against the station baseline and its saved preset.

    A saved, non-locked preset is the operator's explicit acceptance: its own
    saved mapping is authoritative, while a difference from the station baseline
    is only a warning.  Unsaved drafts still need to be saved first, and pose
    library regressions stay blocking because the pose library is station-shared.
    """
    from linker_lerobot import site_config

    site_warnings: list[str] = []
    site_errors: list[str] = []
    saved = None
    locked = False
    policy_error = ""
    if body.preset:
        state = get_state()
        saved = state.data.presets.get(body.preset)
        try:
            locked = body.preset in load_policy(state.data.root).presets
        except PresetPolicyError as exc:
            # Fail closed: without a readable policy we cannot know whether the
            # named preset is a locked station template.
            policy_error = str(exc)
            locked = True
    if policy_error:
        site_errors.append(f"站点固定预设规则读取失败：{policy_error}")
    saved_teleop = site_config.decode_pico_teleop(saved.teleop) if saved is not None and not locked else None
    accepted_saved = saved_teleop is not None
    if saved is not None and not locked and saved_teleop is None:
        site_errors.append(f"已保存预设 {body.preset!r} 不是 Pico 遥操作配置；请另存为新的 Pico 预设")

    saved_mapping = None
    submitted_mapping = None
    if accepted_saved:
        try:
            saved_mapping = site_config.mapping_from_preset(saved.model_dump(mode="json"))
            submitted_mapping = site_config.pico_mapping(
                teleop_cfg, site_config.hand_models_from_robot(robot_cfg)
            )
        except (ValueError, KeyError, TypeError) as exc:
            site_errors.append(f"无法校验已保存预设 {body.preset!r} 的 Pico 映射：{exc}")
            accepted_saved = False
        else:
            if saved_mapping is None:
                site_errors.append(f"已保存预设 {body.preset!r} 不是 Pico 遥操作配置；请另存为新的 Pico 预设")
                accepted_saved = False
    if accepted_saved and submitted_mapping != saved_mapping:
        differences = site_config.compare_mappings(saved_mapping, submitted_mapping)
        detail = " ".join(site_config.format_difference_lines(differences, limit=5))
        site_errors.append(
            f"当前 Pico 映射与已保存预设 {body.preset!r} 不一致；请先保存配置，再连接。"
            + (f" {detail}" if detail else "")
        )

    report = None
    try:
        report = site_config.check_session_site(teleop_cfg, robot_cfg)
        if report.get("missing_baseline"):
            site_warnings.append(str(report.get("message", "")))
        elif not report.get("ok"):
            differences = list(report.get("differences") or [])
            mapping_diffs, pose_diffs, other_diffs = site_config.split_differences(differences)
            if pose_diffs:
                site_errors.append(
                    site_config.format_differences(
                        pose_diffs,
                        hint="请恢复站点姿态库或重新导入站点配置后再连接。",
                    )
                )
            if other_diffs:
                site_errors.append(site_config.format_differences(other_diffs))
            if mapping_diffs:
                mapping_matches_saved = (
                    accepted_saved and saved_mapping is not None and submitted_mapping == saved_mapping
                )
                if mapping_matches_saved:
                    detail = " ".join(site_config.format_difference_lines(mapping_diffs, limit=5))
                    site_warnings.append(
                        f"已保存的预设 {body.preset!r} 与站点基线映射不同；连接将使用该预设保存的映射。"
                        + (f" {detail}" if detail else "")
                    )
                elif not accepted_saved:
                    site_errors.append(str(report.get("message", "")))
        report = site_config.public_report(report)
    except ValueError as exc:
        site_errors.append(f"Pico 站点映射基线校验失败：{exc}")
    return site_warnings, site_errors, report


def _validate_config(body: SessionStartRequest, decoded=None) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        robot_cfg, teleop_cfg, fps, primitive_speed = decoded or _decode_configs(body)
    except HTTPException as exc:
        return {"ok": False, "save_ok": False, "errors": [str(exc.detail)], "warnings": [], "summary": {}}
    try:
        from linker_lerobot.pico.servo_config import validate_servo_session
        from linker_lerobot.teleoperators.hand_models import bind_robot_hands

        bind_robot_hands(teleop_cfg, robot_cfg)
        validate_servo_session(
            robot_cfg,
            teleop_cfg,
            policy=bool(body.policy_id or body.policy),
            joint_space=body.teleop_is_joint_space,
            observe_only=body.observe_only,
        )
    except ValueError as exc:
        errors.append(str(exc))
    if fps <= 0 or fps > 240:
        errors.append("FPS 必须在 1 到 240 之间")
    if not 0.25 <= primitive_speed <= 3.0:
        errors.append("手势原语速度必须在 0.25x 到 3.0x 之间")
    if body.hand_mode not in {"inprocess", "gesture_node"}:
        errors.append("hand_mode must be inprocess or gesture_node")
    if body.mode not in ("mcap", "direct"):
        errors.append("采集模式必须是 mcap 或 direct")
    try:
        body.recording.validate_for(robot_cfg.cameras, body.mode)
    except ValueError as exc:
        errors.append(str(exc))
    robot_sides = list(robot_cfg.sides)
    if any(robot_cfg.hand_for(side).type != "none" for side in robot_sides):
        from linker_lerobot.hands.storage import require_pose_directory

        try:
            require_pose_directory()
        except ValueError as exc:
            return {"ok": False, "save_ok": False, "errors": [str(exc)], "warnings": warnings, "summary": {}}
    teleop_sides = list(getattr(teleop_cfg, "sides", []) or [])
    if teleop_cfg is not None and (not teleop_sides or not set(teleop_sides).issubset(robot_sides)):
        errors.append(f"遥操侧别 {teleop_sides!r} 必须是机器人侧别 {robot_sides!r} 的非空子集")
    if getattr(teleop_cfg, "type", "") == "linker_gamepad" and teleop_cfg.input_bindings:
        from linker_lerobot.teleoperators.gamepad_mapping import resolve_bindings

        names = {
            action.split(":", 1)[1]
            for action in resolve_bindings(teleop_cfg.input_bindings).values()
            if action.startswith(("primitive:", "primitive_hold:"))
        }
        if names and teleop_cfg.control_hand:
            for side in set(teleop_sides) & set(robot_sides):
                try:
                    from linker_lerobot.hands import poses
                    from linker_lerobot.hands.catalog import builtin_catalog

                    hand = robot_cfg.hand_for(side)
                    if hand.type == "none":
                        errors.append(f"{side} 未配置机械手，不能绑定手势原语")
                        continue
                    model = hand.model
                    allowed = {
                        p["name"] for p in builtin_catalog(model) if p["supported"] and not p["template"]
                    }
                    allowed.update(
                        f"named_pose:{p['name']}" for p in poses.load_library(model, side)["public"]["poses"]
                    )
                    if names - allowed:
                        errors.append(f"{side} 不可用的手柄手势绑定：{', '.join(sorted(names - allowed))}")
                    from hand_gesture_primitives.workbench_motion import hold_reason

                    for action in resolve_bindings(teleop_cfg.input_bindings).values():
                        if action.startswith("primitive_hold:"):
                            name = action.split(":", 1)[1]
                            reason = hold_reason(model, name)
                            if reason:
                                errors.append(f"{side} {name} 不能按住推进：{reason}")
                except (ImportError, ValueError, KeyError, OSError) as exc:
                    errors.append(f"无法校验手柄手势：{exc}")
    if getattr(teleop_cfg, "type", "") == "linker_pico":
        from linker_lerobot.teleoperators.pico.mapping import resolve_bindings

        for side, bindings in resolve_bindings(teleop_cfg.mapping_profile, teleop_cfg.input_bindings).items():
            if side not in teleop_sides or side not in robot_sides:
                continue
            names = {
                action.split(":", 1)[1] for action in bindings.values() if action.startswith("primitive:")
            }
            if names:
                try:
                    from linker_lerobot.hands import poses
                    from linker_lerobot.hands.catalog import builtin_catalog

                    hand = robot_cfg.hand_for(side)
                    if hand.type == "none":
                        errors.append(f"{side} 未配置机械手，不能绑定手势原语")
                        continue
                    allowed = {
                        p["name"] for p in builtin_catalog(hand.model) if p["supported"] and not p["template"]
                    }
                    allowed.update(
                        f"named_pose:{p['name']}"
                        for p in poses.load_library(hand.model, side)["public"]["poses"]
                    )
                    if names - allowed:
                        errors.append(f"{side} 不可用的 Pico 手势绑定：{', '.join(sorted(names - allowed))}")
                except (ImportError, ValueError, AttributeError, OSError) as exc:
                    errors.append(f"无法校验 {side} Pico 手势：{exc}")
            if (
                teleop_cfg.enable_home
                and "home" in bindings.values()
                and not body.observe_only
                and any(robot_cfg.arm_for(s).home_position is None for s in robot_sides)
            ):
                target = errors if teleop_cfg.mapping_profile == "dual_collection" else warnings
                target.append("Pico Home 绑定需要所有执行侧的有效 Home 目标，或关闭 enable_home")
    import os

    if os.environ.get("LINKER_PROFILE") == "core" and any(
        robot_cfg.hand_for(side).type != "none" for side in robot_sides
    ):
        errors.append("core 环境不提供机械手手势，请使用无手预设或安装 full profile")
    simulation = getattr(robot_cfg, "simulation", None)
    if simulation is not None:
        if not Path(simulation.urdf_path).is_file():
            errors.append(f"仿真工作站 URDF 文件不存在: {simulation.urdf_path}")
        if simulation.workcell and not Path(simulation.workcell).expanduser().is_file():
            errors.append(f"仿真资产配置文件不存在: {simulation.workcell}")
        if body.hand_mode != "inprocess":
            errors.append("仿真 O6 手势请使用工作台进程内执行")
    real_hardware = simulation is None and any(
        robot_cfg.arm_for(side).type != "mock" or robot_cfg.hand_for(side).type not in {"mock", "none"}
        for side in robot_sides
    )
    ee_teleop = getattr(teleop_cfg, "type", "") in {
        "linker_keyboard",
        "linker_gamepad",
        "linker_pico",
    } and getattr(teleop_cfg, "control_arm", True)
    for side in robot_sides:
        arm = robot_cfg.arm_for(side)
        if arm.urdf_path and not Path(arm.urdf_path).is_file():
            errors.append(f"{side} URDF 文件不存在: {arm.urdf_path}")
        if (
            ee_teleop
            and simulation is None
            and side in teleop_sides
            and not body.observe_only
            and not body.teleop_is_joint_space
            and (not arm.urdf_path or not arm.ee_frame)
        ):
            errors.append(f"{side} 末端遥操需要 URDF 和 ee_frame")
        if arm.max_relative_target is None:
            warnings.append(f"{side} 关节相对限幅已关闭")
        if arm.joint_limit_margin_rad or arm.joint_limit_slowdown_rad or arm.joint_constraints:
            try:
                from linker_lerobot.robots.arm import make_arm_backend

                make_arm_backend(arm, side).guard()
            except (ValueError, KeyError, RuntimeError) as exc:
                errors.append(f"{side} 关节保护配置无效: {exc}")
            if not arm.joint_constraints:
                warnings.append(f"{side} 尚未配置耦合约束，当前仅保护独立关节边界")
        if arm.recovery_enabled and arm.type not in {"mock", "ros2_joint_trajectory", "ros2_pico_servo"}:
            errors.append(f"{side} 当前臂后端不支持在线恢复")
        if (
            arm.recovery_enabled
            and teleop_cfg is not None
            and (
                getattr(teleop_cfg, "type", "") not in {"linker_gamepad", "linker_keyboard", "linker_pico"}
                or not getattr(teleop_cfg, "require_clutch", True)
            )
        ):
            errors.append(f"{side} 在线恢复要求支持输入暂停与回中检查，并启用 clutch")
    for group, path in robot_cfg.calibration_files.items():
        if not Path(path).is_file():
            errors.append(f"{group} 标定文件不存在: {path}")
    for path in body.latency_profiles:
        if not Path(path).is_file():
            errors.append(f"延迟标定文件不存在: {path}")
    if body.dataset_repo_id and (
        len(body.dataset_repo_id.split("/")) != 2
        or any(part in {"", ".", ".."} for part in body.dataset_repo_id.split("/"))
    ):
        errors.append("数据集 ID 必须是 org/name")
    if body.policy is None and body.policy_id:
        # Mock mode also covers external-policy contract tests: the browser
        # supplies proposals directly, so no model service or runtime is needed.
        from linker_lerobot.web.deps import get_state

        if not get_state().mock:
            # Validate against the served contract, mirroring what /start will adopt.
            from linker_lerobot.policy_service_binding import ready_service_policy

            served = ready_service_policy()
            if served is None:
                errors.append("没有已就绪的模型服务；请先运行 start_policy_model.py，或显式填写策略配置 JSON")
            else:
                body.policy = served
    if body.policy is not None:
        from linker_lerobot.recording.policy import PolicyConfig, PolicyContract
        from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot

        try:
            policy_config = PolicyConfig(**body.policy)
            policy_config.validate()
            PolicyContract.build(policy_config, LinkerArmHandRobot(robot_cfg), fps)
            if real_hardware and policy_config.backend == "test":
                errors.append("Test policy cannot control real hardware")
            if body.hand_mode != "inprocess":
                errors.append("Managed policy requires Session-owned inprocess hands")
        except (TypeError, ValueError, KeyError, OSError) as exc:
            errors.append(f"策略配置无效: {exc}")
    if body.observe_only and (body.policy_id or body.policy is not None):
        errors.append("只读观察不能同时启用策略控制")
    if body.policy_id and body.hand_mode != "inprocess":
        errors.append("策略控制需要 inprocess 手部处理")
    if body.policy_id and not getattr(teleop_cfg, "require_clutch", True):
        errors.append("策略控制需要 require_clutch=True")
    for key, camera in robot_cfg.cameras.items():
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", key) or key in {
            "__proto__",
            "constructor",
            "prototype",
        }:
            errors.append(f"相机名称 {key!r} 无效：只能包含字母、数字、下划线、短横线和点")
        for field in ("width", "height", "fps"):
            value = getattr(camera, field, None)
            if value is not None and value <= 0:
                errors.append(f"相机 {key} 的 {field} 必须为正数")
        if getattr(camera, "type", "") == "ros2_image" and not getattr(camera, "topic", "").strip():
            errors.append(f"相机 {key} 缺少 ROS topic")
        if getattr(camera, "type", "") == "opencv":
            device = getattr(camera, "index_or_path", "")
            if isinstance(device, int) and device < 0 or not str(device).strip() or str(device) == ".":
                errors.append(f"相机 {key} 缺少有效的设备索引或路径")
        if getattr(camera, "type", "") == "intelrealsense" and not str(camera.serial_number_or_name).strip():
            errors.append(f"相机 {key} 缺少序列号或设备名称")
    if not robot_cfg.cameras:
        warnings.append("未配置相机")
    if body.mode == "direct":
        warnings.append("direct 会直接写入 LeRobot 数据集，默认推荐使用 MCAP")
    if body.observe_only:
        warnings.append("只读观察模式不会发送动作，也不能录制 episode")
    site_mapping = None
    site_errors: list[str] = []
    if simulation is None and getattr(teleop_cfg, "type", "") == "linker_pico":
        site_warnings, site_errors, site_mapping = _pico_site_validation(body, teleop_cfg, robot_cfg)
        warnings.extend(site_warnings)
    summary = {
        "robot_sides": robot_sides,
        "teleop_type": getattr(teleop_cfg, "type", None) if teleop_cfg else None,
        "teleop_sides": teleop_sides,
        "fps": fps,
        "primitive_speed": primitive_speed,
        "mode": body.mode,
        "cameras": sorted(robot_cfg.cameras),
        "observe_only": body.observe_only,
        "policy_id": body.policy_id,
        "real_hardware": real_hardware,
        "site_mapping": site_mapping,
    }
    return {
        # A saved, non-locked preset is accepted by saving it; its baseline
        # mapping differences are warnings.  Unsaved Pico changes, locked fixed
        # templates and pose-library regressions still block connecting, but
        # must not block saving the preset itself.
        "ok": not errors and not site_errors,
        "save_ok": not errors,
        "errors": errors + site_errors,
        "warnings": warnings,
        "summary": summary,
    }


@router.post("/validate")
def validate_session(body: SessionValidateRequest):
    """Validate config without touching hardware or creating a recorder/dataset."""
    return _validate_config(body)


@router.post("/control-execution")
def control_execution(body: SessionValidateRequest):
    """Read the applied controller mode without acquiring a command session."""
    from linker_lerobot.web.control_execution import probe_execution

    robot_cfg, _, _, _ = _decode_configs(body)
    return probe_execution(robot_cfg)


@router.post("/start")
def start_session(body: SessionStartRequest):
    from linker_lerobot.recording import Session, SessionConfig

    st = get_state()
    try:
        fixed = load_policy(st.data.root)
    except PresetPolicyError as exc:
        raise HTTPException(503, str(exc)) from exc
    if fixed.presets and not body.preset:
        raise HTTPException(409, "本站已固定采集预设，请刷新网页并选择已保存预设；修改参数请先另存。")
    if body.fps <= 0 or body.mode not in ("direct", "mcap"):
        raise HTTPException(400, "fps must be positive and mode must be direct or mcap")
    with st.lock:
        if st.gamepad_input_owner is not None:
            raise HTTPException(409, "手柄输入测试正在运行，请先停止测试再连接机器人")
        if st.session is not None and st.session.alive:
            raise HTTPException(409, f"session already {st.session.status.state}")
        robot_cfg, teleop_cfg, fps, primitive_speed = _decode_configs(body)
        validation = _validate_config(body, (robot_cfg, teleop_cfg, fps, primitive_speed))
        if not validation["ok"]:
            raise HTTPException(400, "; ".join(validation["errors"]))
        if validation["summary"]["real_hardware"] and not body.observe_only and not body.operator_ack:
            raise HTTPException(428, "operator_ack is required before starting a real action session")
        if body.mode == "direct" and not body.observe_only and not body.direct_ack:
            raise HTTPException(428, "direct_ack is required before starting direct mode")
        mock_hardware = st.mock and robot_cfg.simulation is None
        if mock_hardware and getattr(teleop_cfg, "type", None) == "linker_keyboard":
            teleop_cfg.mock_events = True
        if mock_hardware and st.mock_camera is None:
            try:
                from linker_lerobot.cameras.mock_publisher import MockCameraPublisher

                st.mock_camera = MockCameraPublisher()
                st.mock_camera.start()
            except Exception as exc:  # noqa: BLE001
                logger.warning("mock camera unavailable: %s", exc)
        if body.policy is None and body.policy_id and not st.mock:
            # Adopt the served model contract so operators never copy cache paths.
            # Mock mode is the external-policy contract path: the test client
            # submits proposals itself and no model runtime is desired.
            from linker_lerobot.policy_service_binding import ready_service_policy

            served = ready_service_policy()
            if served is None:
                raise HTTPException(
                    409,
                    "没有已就绪的模型服务；请先运行 start_policy_model.py，或在策略配置 JSON 中显式填写",
                )
            body.policy = served
        session = st.session = Session(
            SessionConfig(
                robot=robot_cfg,
                teleop=teleop_cfg,
                fps=fps,
                primitive_speed=primitive_speed,
                mode=body.mode,  # type: ignore[arg-type]
                include_images=body.include_images,
                recording=body.recording,
                dataset_repo_id=body.dataset_repo_id,
                hand_mode=body.hand_mode,
                teleop_is_joint_space=body.teleop_is_joint_space,
                preset_name=body.preset,
                browser_keyboard=robot_cfg.simulation is not None,
                policy=body.policy,
                policy_id=body.policy_id,
                policy_groups=body.policy_groups,
                policy_timeout_s=body.policy_timeout_s,
                latency_profiles=body.latency_profiles,
                observe_only=body.observe_only,
            ),
            data_root=st.data,
        )
        session.start()
    deadline = time.monotonic() + 30
    while session.status.state == "connecting" and time.monotonic() < deadline:
        time.sleep(0.1)
    if session.status.state == "connecting":
        raise HTTPException(504, "Session connection timed out; check session status")
    if session.status.state == "error":
        code = (
            409
            if isinstance(session.failure, SessionConflict)
            else 400
            if isinstance(session.failure, ValueError)
            else 500
        )
        raise HTTPException(code, session.status.error or "session failed")
    return session.snapshot()


@router.put("/recording")
def configure_recording(body: RecordingSelection):
    s = _require_session()
    _await_request(s.request("recording_selection", selection=body.model_dump()))
    return s.recording_plan()


@router.put("/task")
def select_task(body: RecordStartRequest):
    task = get_state().data.tasks.get(body.task_id) if body.task_id else None
    if body.task_id and task is None:
        raise HTTPException(404, "Task not found")
    session = _require_session()
    _await_request(session.request("select_task", task=task))
    return {"task_id": task.id if task else None}


@router.post("/stop")
def stop_session():
    st = get_state()
    with st.lock:
        if st.session is None:
            return {"state": "idle"}
        recovery = st.session.arm_recovery
        if (
            recovery
            and recovery.paused
            and not recovery.detached
            and (recovery.owned or recovery.pending is not None)
        ):
            raise HTTPException(409, "机械臂仍处于恢复占用中，请先停止拖动并结束恢复后再断开")
        try:
            st.session.stop()
        except TimeoutError as exc:
            raise HTTPException(504, str(exc)) from exc
        snap = st.session.snapshot()
        st.session = None
    return snap


@router.get("/status")
def session_status():
    st = get_state()
    return st.session.snapshot() if st.session is not None else {"state": "idle", "mock": st.mock}


@router.get("/policy/observation")
def policy_observation():
    session = get_state().session
    if session is None or not session.alive:
        raise HTTPException(409, "No active session")
    return session.policy_observation()


@router.post("/policy/action", status_code=202)
def policy_action(body: PolicyActionRequest):
    session = get_state().session
    if session is None:
        raise HTTPException(409, "No active session")
    try:
        session.submit_policy_action(**body.model_dump())
    except SessionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"accepted_sequence": body.sequence}


@router.post("/simulation/demo/{operation}")
def simulation_demo(operation: Literal["start", "stop"]):
    return _await_request(_require_session().request("simulation_demo", operation=operation))


@router.post("/initial-pose", status_code=202)
def initial_pose(body: InitialPoseRequest):
    session = _require_session()
    return _await_request(session.request("initial_pose", **body.model_dump()))


@router.post("/arm/recovery")
def arm_recovery(body: ArmRecoveryRequest):
    session = _require_session()
    _await_request(session.request("arm_recovery", **body.model_dump()))
    return session.snapshot()


@router.post("/control/release")
def release_control(body: ReleaseControlRequest):
    session = get_state().session
    if session is None:
        raise HTTPException(409, "No active session")
    _await_request(session.release_control(body.group))
    return session.snapshot()


SNAPSHOT_INTERVAL_S = 0.1
_snapshot_lock = asyncio.Lock()
_snapshot_cache: tuple[float, dict] | None = None


async def _session_snapshot(st) -> dict:
    """One snapshot per interval, shared by every open websocket.

    ``snapshot()`` walks camera, control-stream and recovery state.  Building it
    on the event loop per client per 100 ms is avoidable work, and anything that
    blocks inside would freeze the whole server, so it runs in a worker thread.
    """
    global _snapshot_cache
    cached = _snapshot_cache
    if cached is not None and time.monotonic() - cached[0] < SNAPSHOT_INTERVAL_S:
        return cached[1]
    async with _snapshot_lock:
        cached = _snapshot_cache
        if cached is not None and time.monotonic() - cached[0] < SNAPSHOT_INTERVAL_S:
            return cached[1]
        session = st.session
        snap = await asyncio.to_thread(session.snapshot) if session is not None else {"state": "idle"}
        _snapshot_cache = (time.monotonic(), snap)
        return snap


@router.websocket("/ws")
async def session_ws(ws: WebSocket):
    if not websocket_origin_allowed(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    st = get_state()
    try:
        while True:
            await ws.send_json(await _session_snapshot(st))
            await asyncio.sleep(SNAPSHOT_INTERVAL_S)
    except WebSocketDisconnect:
        return


def _require_session():
    st = get_state()
    if st.session is None or st.session.status.state not in ("teleop", "recording"):
        raise HTTPException(409, "no active session")
    return st.session


@router.post("/home")
def home():
    _await_request(_require_session().home())
    return {"ok": True}


@router.post("/primitive")
def primitive(body: PrimitiveRequest):
    _await_request(_require_session().select_primitive(body.side, body.name))
    return {"ok": True}


def _station_scene(session_id):
    session = _require_session()
    if session._session_id != session_id or not getattr(session.robot, "simulation", None):
        raise HTTPException(409, "当前仿真会话已变更")
    return session


@router.get("/simulation/{session_id}/camera/{camera}.jpg")
def station_simulation_frame(session_id: str, camera: str, size: str = "640x480"):
    session = _station_scene(session_id)
    view = session.robot.simulation.scene_view
    if view is None:
        raise HTTPException(409, "等待仿真相机就绪")
    try:
        image, token = view.frame(camera, size)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Frame-Id": token})


@router.post("/simulation/{session_id}/drag")
def station_simulation_drag(session_id: str, body: SimulationDragRequest):
    session = _station_scene(session_id)
    return _await_request(session.request("simulation_drag", **body.model_dump()))


@router.get("/camera/{key}.mjpeg")
def camera_mjpeg(key: str, fps: float = 12.0, quality: int = 70):
    s = _require_session()
    cam = s.robot.cameras.get(key) if s.robot else None
    if cam is None:
        raise HTTPException(404, f"camera {key!r} not in session")

    def gen():
        import cv2

        period = 1.0 / max(1.0, fps)
        while s.status.state not in ("idle", "error"):
            t0 = time.monotonic()
            try:
                img = cam.async_read(timeout_ms=500)
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
                continue
            ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(buf)).encode()
                    + b"\r\n\r\n"
                    + buf.tobytes()
                    + b"\r\n"
                )
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    return StreamingResponse(
        gen(), media_type="multipart/x-mixed-replace; boundary=frame", headers=dict(MEDIA_HEADERS)
    )


@router.get("/camera/{key}.jpg")
def camera_snapshot(key: str, quality: int = Query(default=70, ge=1, le=95)):
    """A finite preview response so many views do not monopolize HTTP/1 connections."""
    import cv2

    s = _require_session()
    cam = s.robot.cameras.get(key) if s.robot else None
    if cam is None:
        raise HTTPException(404, f"camera {key!r} not in session")
    try:
        img = cam.async_read(timeout_ms=500)
        ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(503, "camera frame unavailable") from exc
    if not ok:
        raise HTTPException(503, "camera frame encoding failed")
    return Response(
        buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store", **MEDIA_HEADERS}
    )


# ------------------------------------------------------------------ recording
@router.post("/record/start")
def record_start(body: RecordStartRequest):
    st = get_state()
    s = _require_session()
    if s.status.episode_id:
        raise HTTPException(409, "episode already recording")
    task = st.data.tasks.get(body.task_id) if body.task_id else None
    if body.task_id and task is None:
        raise HTTPException(404, "task not found")
    _await_request(s.start_episode(task))
    return s.snapshot()


@router.post("/record/stop")
def record_stop(body: RecordStopRequest):
    s = _require_session()
    if not s.status.episode_id:
        raise HTTPException(409, "no episode recording")
    eid = s.status.episode_id
    _await_request(s.stop_episode(**body.model_dump()), timeout=15)
    snap = s.snapshot()
    snap["stopped_episode_id"] = None if body.discard else eid
    return snap


@router.post("/record/next_subtask")
def record_next_subtask():
    _await_request(_require_session().next_subtask())
    return {"ok": True}


@router.post("/record/mark_invalid")
def record_mark_invalid(body: MarkInvalidRequest):
    _await_request(_require_session().mark_invalid(body.reason))
    return {"ok": True}


@router.post("/rollout")
def set_rollout(body: RolloutRequest):
    s = _require_session()
    if s.config.policy_id is None:
        raise HTTPException(409, "session has no policy configured")
    if s._policy_runtime is None:
        # External policy sessions submit actions over HTTP; the in-process rollout
        # gate does not apply, so a toggle here would only mislead the operator.
        raise HTTPException(409, "rollout gating is only available for in-process policy sessions")
    s.set_rollout(body.enabled)
    return {"ok": True, "rollout_enabled": s._rollout_enabled}


@router.get("/data_root")
def data_root():
    st = get_state()
    return {
        "data_root": str(st.data.root),
        "datasets_dir": str(st.data.datasets_dir),
        "episodes_dir": str(Path(st.data.episodes.root)),
    }


@router.websocket("/sim-keyboard/{session_id}")
async def simulation_keyboard(ws: WebSocket, session_id: str):
    from linker_lerobot.teleoperators.keyboard_arm_hand import LinkerKeyboardTeleop

    session = get_state().session
    origin = ws.headers.get("origin")
    if origin and origin != f"{'https' if ws.url.scheme == 'wss' else 'http'}://{ws.url.netloc}":
        await ws.close(code=1008)
        return
    if (
        not session
        or session._session_id != session_id
        or session.config.robot.simulation is None
        or session.config.observe_only
        or not session.alive
        or not isinstance(session.teleop, LinkerKeyboardTeleop)
        or not session.teleop.browser_input
    ):
        await ws.close(code=1008)
        return
    keyboard = session.teleop
    if keyboard.browser_claimed:
        await ws.close(code=1008)
        return
    keyboard.browser_claimed = True
    allowed = set("wsadfvikjluo123456789[]ghzxncrq") | {"space", "tab", "enter", "page_up", "page_down"}
    try:
        await ws.accept()
        while session.alive and session is get_state().session:
            keys = await asyncio.wait_for(ws.receive_json(), timeout=keyboard.browser_timeout)
            if (
                not isinstance(keys, list)
                or len(keys) > len(allowed)
                or not all(isinstance(k, str) and k in allowed for k in keys)
                or len(set(keys)) != len(keys)
            ):
                await ws.close(code=1008)
                return
            keyboard.browser_keys(keys)
    except WebSocketDisconnect:
        pass
    except (TimeoutError, ValueError):
        await ws.close(code=1008)
    finally:
        keyboard.release_browser()
        keyboard.browser_claimed = False
