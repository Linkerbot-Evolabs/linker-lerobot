"""Device discovery + presets: what the Setup wizard needs."""

from __future__ import annotations

import glob
import json
import subprocess
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from linker_lerobot.data import Preset
from linker_lerobot.data.preset_policy import FixedPresetConflictError, PresetPolicyError, load_policy
from linker_lerobot.robots.config import HAND_MODELS
from linker_lerobot.web.deps import get_state

router = APIRouter(prefix="/api/devices", tags=["devices"])


@router.get("/health")
def hardware_health(
    preset: str | None = None,
    sdk_workspace: str | None = Query(default=None, max_length=4096),
    robot_workspace: str | None = Query(default=None, max_length=4096),
):
    from linker_lerobot.web.hardware_health import build_report
    from linker_lerobot.web.routers.session import _decode_configs
    from linker_lerobot.web.schemas import SessionStartRequest

    st = get_state()
    session = st.session if not preset else None
    if preset:
        robot, _, _, _ = _decode_configs(SessionStartRequest(preset=preset))
        source = f"预设：{preset}"
    else:
        robot = session.config.robot if session else None
        source = "当前 / 最近会话" if session else "本机概览"
    try:
        return build_report(
            robot=robot,
            session=session,
            source=source,
            sdk_workspace=sdk_workspace,
            robot_workspace=robot_workspace,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, f"无法检查指定工作空间：{exc}") from exc


@router.get("/catalog")
def catalog():
    """Choice-registry names the UI can offer for arms / hands / teleops / cameras."""
    import linker_lerobot.teleoperators  # noqa: F401
    from lerobot.cameras.configs import CameraConfig
    from lerobot.teleoperators.config import TeleoperatorConfig
    from linker_lerobot.robots.config import ArmConfig, HandConfig

    def names(reg) -> list[str]:
        try:
            return sorted(reg.get_known_choices().keys())
        except Exception:  # noqa: BLE001
            return []

    return {
        "arms": names(ArmConfig),
        "hands": names(HandConfig),
        "hand_models": list(HAND_MODELS),
        "teleops": [
            n
            for n in names(TeleoperatorConfig)
            if n.startswith("linker_") or n in ("so101_leader", "so100_leader", "keyboard", "gamepad")
        ],
        "cameras": [n for n in names(CameraConfig) if n in ("opencv", "intelrealsense", "ros2_image")],
    }


@router.get("/hand-model/{model}")
def hand_model_capabilities(model: str, backend: str = "ros2_control_forward"):
    """Declared model/backend support only; live readiness comes from the Session."""
    from linker_lerobot.hands.capabilities import model_capabilities
    from linker_lerobot.robots.config import LinkerHandCbConfig, MockHandConfig, Ros2ControlForwardHandConfig

    classes = {
        "mock": MockHandConfig,
        "linkerhand_cb": LinkerHandCbConfig,
        "ros2_control_forward": Ros2ControlForwardHandConfig,
    }
    try:
        return model_capabilities(model, classes[backend](model=model))
    except ImportError as exc:
        raise HTTPException(503, f"手势依赖不可用：{exc}") from exc
    except (ValueError, KeyError, NotImplementedError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/primitives")
def primitives(model: str = "o6"):
    try:
        from linker_lerobot.hands.catalog import builtin_catalog

        return {"model": model, "primitives": builtin_catalog(model)}
    except ImportError as exc:
        raise HTTPException(503, f"hand_gesture_primitives not installed: {exc}") from exc
    except (ValueError, FileNotFoundError, KeyError) as exc:
        raise HTTPException(400, f"无效手型：{model}") from exc


@router.get("/serial")
def serial_ports():
    ports = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*") + glob.glob("/dev/serial/by-id/*"))
    return {"ports": ports}


@router.get("/can")
def can_interfaces():
    try:
        out = subprocess.run(
            ["ip", "-details", "-brief", "link"], capture_output=True, text=True, timeout=5
        ).stdout
    except Exception as exc:  # noqa: BLE001
        return {"interfaces": [], "error": str(exc)}
    ifaces = []
    for ln in out.splitlines():
        parts = ln.split()
        if parts and parts[0].startswith(("can", "vcan")):
            ifaces.append({"name": parts[0], "state": parts[1] if len(parts) > 1 else "?", "detail": ln})
    return {"interfaces": ifaces}


@router.get("/ros/topics")
def ros_topics():
    from linker_lerobot.ros2.context import Ros2Context, ros2_available

    if not ros2_available():
        return {"available": False, "topics": {}, "details": {}, "error": "ROS 2 Python 环境不可用"}
    ctx = Ros2Context.acquire()
    try:
        import time

        time.sleep(0.3)
        from rosidl_runtime_py.utilities import get_message

        topics = ctx.topics()
        details = {}
        for name, types in sorted(topics.items()):
            error = None
            try:
                if len(types) != 1:
                    raise ValueError("话题存在多个消息类型，需先消除类型冲突")
                get_message(types[0])
                if ctx.node.count_publishers(name) == 0:
                    raise ValueError("未发现发布者")
            except Exception as exc:
                error = str(exc)
            details[name] = {
                "publishers": ctx.node.count_publishers(name),
                "subscribers": ctx.node.count_subscribers(name),
                "recordable": error is None,
                "error": error,
            }
        return {
            "available": True,
            "topics": topics,
            "details": details,
            "domain_id": ctx.node.context.get_domain_id(),
            "queried_at_ns": time.time_ns(),
        }
    finally:
        ctx.release()


@router.get("/cameras")
def cameras(scan_opencv: bool = False):
    result: dict = {"ros2_image": [], "opencv": []}
    try:
        from linker_lerobot.cameras.ros2_image.camera_ros2_image import Ros2ImageCamera

        result["ros2_image"] = Ros2ImageCamera.find_cameras()
    except Exception as exc:  # noqa: BLE001
        result["ros2_error"] = str(exc)
    if scan_opencv:
        try:
            from lerobot.cameras.opencv.camera_opencv import OpenCVCamera

            result["opencv"] = OpenCVCamera.find_cameras()
        except Exception as exc:  # noqa: BLE001
            result["opencv_error"] = str(exc)
    return result


@router.get("/input")
def input_devices():
    """Read-only input preflight for keyboard/gamepad/Pico configuration."""
    import os
    from importlib.util import find_spec

    result = {"keyboard": False, "gamepads": [], "pico": {"available": False}}
    result["keyboard"] = bool(os.environ.get("DISPLAY") and find_spec("pynput"))
    # Do not initialize/quit pygame here: an active teleoperator owns its runtime.
    for device in sorted(Path("/dev/input").glob("js*")):
        name_file = Path("/sys/class/input") / device.name / "device/name"
        result["gamepads"].append(
            {
                "index": int(device.name[2:]),
                "name": name_file.read_text().strip() if name_file.is_file() else device.name,
            }
        )
    try:
        from linker_lerobot.web.routers.pico import status

        pico = status("/pico/state", "/pico/input_status", "both")
        result["pico"] = {**pico, "available": pico["fresh"], "topic": "/pico/state"}
    except Exception:
        pass
    try:
        from linker_lerobot.glove import sdk as glove_sdk
        from linker_lerobot.glove.paths import GloveUnavailable
        from linker_lerobot.glove.service import service

        glove = service().status()
        # ``connected`` is only set once the input channel has been opened. The
        # Setup page shows this badge *before* anyone opens it, so also scan the
        # serial ports (``discover`` caches its result, so repeated probes are cheap).
        try:
            present = glove_sdk.discover()
        except GloveUnavailable:
            present = {}
        sides = {
            side: bool(glove["sides"].get(side, {}).get("connected") or side in present)
            for side in ("left", "right")
        }
        result["glove"] = {
            # ``available`` is "a glove is actually plugged in", not "SDK installed".
            "available": any(sides.values()),
            "installed": glove["available"],
            "sides": sides,
        }
    except GloveUnavailable as exc:
        result["glove"] = {"available": False, "installed": False, "sides": {}, "reason": str(exc)}
    except Exception:
        result["glove"] = {"available": False, "installed": False, "sides": {}}
    return result


@router.get("/presets")
def list_presets():
    return [p.model_dump() for p in get_state().data.presets.list()]


@router.get("/preset-policy")
def preset_policy():
    try:
        return load_policy(get_state().data.root).public()
    except PresetPolicyError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/site-config")
def site_config_status():
    """Read-only Pico mapping/pose baseline status for the active station."""
    from linker_lerobot import site_config

    station = site_config.station_dir_from_env()
    if station is None:
        return {"available": False, "message": "当前进程没有站点目录；无法校验 Pico 映射基线"}
    try:
        preset = json.loads((station / "preset.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"available": False, "message": f"站点 preset.json 无法读取：{exc}"}
    teleop = site_config.decode_pico_teleop(preset.get("teleop"))
    if teleop is None:
        return {"available": False, "message": "当前站点不是 linker_pico 遥操作"}
    try:
        report = site_config.check_site_config(
            station,
            teleop,
            site_config.hand_models_from_robot(preset.get("robot") or {}),
            pose_dir=station / "poses",
        )
    except ValueError as exc:
        return {"available": False, "message": str(exc)}
    return {"available": True, "station": str(station), **site_config.public_report(report)}


@router.put("/presets/{name}")
def save_preset(name: str, body: Preset):
    body.name = name
    data = get_state().data
    store = data.presets
    # Serialize the baseline check with the same lock used by all preset writes.
    with store._tlock, store._lock:
        try:
            load_policy(data.root).require_save(body)
        except PresetPolicyError as exc:
            raise HTTPException(503, str(exc)) from exc
        except FixedPresetConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        store.upsert(body)
    return body.model_dump()


@router.delete("/presets/{name}", status_code=204)
def delete_preset(name: str):
    data = get_state().data
    store = data.presets
    with store._tlock, store._lock:
        try:
            load_policy(data.root).require_delete(name)
        except PresetPolicyError as exc:
            raise HTTPException(503, str(exc)) from exc
        except FixedPresetConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        if not store.delete(name):
            raise HTTPException(404, "preset not found")


@router.get("/presets/builtin")
def builtin_presets():
    """The two built-in presets: pure mock and final AR5_07/O6 hardware."""
    from linker_lerobot.web.presets import available_presets

    return [p.model_dump() for p in available_presets()]


@router.get("/urdf")
def urdf_files():
    roots = [
        Path.home() / "linker-lerobot" / "data" / "urdf",
        Path.cwd() / "urdf",
        Path.cwd() / "tests" / "linker" / "assets",
    ]
    files = []
    for r in roots:
        if r.exists():
            files += [str(p) for p in r.rglob("*.urdf")]
    return {"files": sorted(set(files))}


@router.get("/gamepad-mapping")
def gamepad_mapping(
    model: str = "o6", side: str = "right", backend: str | None = None, force: bool | None = None
):
    """Offline editor metadata; never initialize a joystick or command a robot."""
    from linker_lerobot.hands import poses
    from linker_lerobot.hands.catalog import builtin_catalog
    from linker_lerobot.teleoperators.gamepad_mapping import mapping_catalog

    if model == "none":
        return {**mapping_catalog(), "primitives": [], "library_errors": {}}
    try:
        poses.validate_bucket(model, side)
        library = poses.load_library(model, side)["public"]
        items = builtin_catalog(model)
        if backend is not None:
            from linker_lerobot.hands.capabilities import model_capabilities
            from linker_lerobot.robots.config import (
                LinkerHandCbConfig,
                MockHandConfig,
                Ros2ControlForwardHandConfig,
            )

            classes = {
                "mock": MockHandConfig,
                "linkerhand_cb": LinkerHandCbConfig,
                "ros2_control_forward": Ros2ControlForwardHandConfig,
            }
            cfg = classes[backend](model=model)
            if force is not None:
                if backend == "mock":
                    cfg.simulate_force = force
                elif backend == "linkerhand_cb":
                    cfg.force_feature = force
            items = model_capabilities(model, cfg)["primitives"]
        gestures = [
            p for p in items if p["supported"] and not p["template"] and p.get("backend_supported", True)
        ]
        gestures += [
            {
                "name": f"named_pose:{p['name']}",
                "label": p["name"],
                "group": "custom",
                "supports_hold": True,
                "hold_reason": "",
            }
            for p in library["poses"]
        ]
        return {**mapping_catalog(), "primitives": gestures, "library_errors": library["errors"]}
    except ImportError as exc:
        raise HTTPException(503, f"手势依赖不可用：{exc}") from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc
