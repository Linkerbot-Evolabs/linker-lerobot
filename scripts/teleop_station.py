#!/usr/bin/env python3
"""Check or launch one fixed teleoperation station; hardware starts are explicit.

Uses only the standard library. The supervisor never creates a robot Session,
reconfigures CAN, or stops a process that it did not launch.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shlex
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = (
    Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "linker-lerobot/teleop-modes.json"
)
MODES = ("gamepad-right", "gamepad-left", "pico-right", "pico-left", "pico-dual")
ALIASES = {"gamepad": "gamepad-right", "pico": "pico-right"}
PIN_FIELDS = ("robot", "teleop", "fps", "primitive_speed", "hand_mode", "recording", "include_images")
STOP_ORDER = ("web", "pico", "arm-health", "arm", "hand-right", "hand-left", "hand", "cameras")


class PreflightError(RuntimeError):
    pass


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise PreflightError(f"无法读取 {path}: {exc}") from exc


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def absolute_path(value, label):
    if not isinstance(value, str) or not value or not Path(value).expanduser().is_absolute():
        raise PreflightError(f"{label} 必须是绝对路径")
    return Path(value).expanduser()


def package_file(station, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise PreflightError(f"站点清单路径越界: {name}")
    path = station / relative
    if not path.resolve().is_relative_to(station.resolve()):
        raise PreflightError(f"站点清单路径越界: {name}")
    cursor = path
    while cursor != station:
        if cursor.is_symlink():
            raise PreflightError(f"站点资产不能是符号链接: {cursor}")
        cursor = cursor.parent
    return path


def verify_manifest(station):
    if station.is_symlink():
        raise PreflightError(f"站点不能是符号链接: {station}")
    manifest = read_json(station / "assets.sha256.json")
    if not isinstance(manifest, dict) or not manifest:
        raise PreflightError("站点资产清单为空或无效")

    def mutable(name):
        path = Path(name)
        return (
            name == "assets.sha256.json"
            or name in {"right_initial_pose.json", "left_initial_pose.json", "initial_pose.json"}
            or path.parts[:1] == ("poses",)
            or path.name.endswith(".lock")
        )

    for name in manifest:
        package_file(station, name)
    manifest = {name: digest for name, digest in manifest.items() if not mutable(name)}
    actual = set()
    for path in station.rglob("*"):
        if path.is_symlink():
            raise PreflightError(f"站点资产不能是符号链接: {path}")
        name = path.relative_to(station).as_posix()
        if path.is_file() and not mutable(name):
            actual.add(name)
    if actual != set(manifest):
        raise PreflightError(
            f"站点资产清单不完整: 未登记={sorted(actual - set(manifest))}; 缺失={sorted(set(manifest) - actual)}"
        )
    for name, expected in manifest.items():
        path = package_file(station, name)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise PreflightError(f"无效资产哈希: {name}")
        if not path.is_file() or sha256(path) != expected:
            raise PreflightError(f"站点资产已变更: {path}")


def expanded(value, station):
    return json.loads(
        json.dumps(value).replace("@PROJECT_ROOT@", str(ROOT)).replace("@STATION_ROOT@", str(station))
    )


def projection(preset):
    return {key: preset.get(key) for key in PIN_FIELDS}


@dataclass
class Plan:
    mode: str
    station: Path
    config: dict
    preset: dict
    components: tuple[str, ...]
    interfaces: tuple[str, ...]
    camera_count: int

    @property
    def data_root(self):
        return Path(self.config["data_root"])

    def command(self, component):
        args = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/deployment.py"),
            "start",
            component,
            "--station",
            str(self.station),
        ]
        if component in {"arm", "pico"}:
            args += ["--preset", self.preset["name"]]
        if component in {"arm", "hand", "hand-left", "hand-right"}:
            args.append("--allow-motion")
        return args


def load_plan(registry_path, mode, preset_name=None):
    mode = ALIASES.get(mode, mode)
    registry = read_json(registry_path)
    if registry.get("schema") != 1 or mode not in MODES:
        raise PreflightError("不支持的模式或 registry schema")
    entry = registry.get("modes", {}).get(mode)
    if not isinstance(entry, dict):
        raise PreflightError(f"registry 没有模式 {mode}")
    station = absolute_path(entry.get("station"), "station")
    verify_manifest(station)
    cfg = expanded(read_json(station / "station.json"), station)
    preset = expanded(read_json(station / "preset.json"), station)
    if (
        cfg.get("format") != 1
        or not isinstance(entry.get("preset"), str)
        or preset.get("name") != entry["preset"]
    ):
        raise PreflightError("站点格式或 preset 名称与 registry 不一致")
    data_root = absolute_path(cfg.get("data_root"), "data_root")
    policy = read_json(data_root / "preset-policy.json")
    if (
        policy.get("schema") != 1
        or policy.get("mode") != "mcap"
        or policy.get("default_preset") != entry["preset"]
    ):
        raise PreflightError("保护策略默认 preset / mode 与 registry 不一致")
    pin = policy.get("presets", {}).get(entry["preset"])
    saved = read_json(data_root / "presets.json")
    if not isinstance(pin, dict) or pin.get("name") != entry["preset"] or not isinstance(saved, list):
        raise PreflightError("保护策略或已保存预设无效")
    matching = [item for item in saved if item.get("name") == entry["preset"]]
    if (
        len(matching) != 1
        or projection(matching[0]) != projection(pin)
        or projection(preset) != projection(pin)
    ):
        raise PreflightError("站点、已保存 preset 与保护基线不一致；请恢复固定配置")
    if preset_name is not None and preset_name != preset["name"]:
        # This helper is stdlib-only; the launcher does not load ROS or a robot.
        sys.path.insert(0, str(ROOT / "src"))
        from linker_lerobot.pico.task_presets import select_fixed_task

        try:
            preset = select_fixed_task(preset, policy, saved, preset_name)
        except ValueError as exc:
            raise PreflightError(str(exc)) from exc
    robot, teleop = preset.get("robot", {}), preset.get("teleop", {})
    dual, pico = mode.endswith("-dual"), mode.startswith("pico-")
    sides = ["left", "right"] if dual else ["left" if mode.endswith("-left") else "right"]
    external = cfg.get("driver_kind") == "external"
    native = pico and teleop.get("arm_control_backend") == "pico_servo"
    if robot.get("side") != ("both" if dual else sides[0]) or sorted(teleop.get("sides", [])) != sides:
        raise PreflightError("模式侧别与固定 preset 不一致")
    if teleop.get("type") != ("linker_pico" if pico else "linker_gamepad"):
        raise PreflightError("模式遥操类型不一致")
    if native and (external or teleop.get("control_hz") != 100):
        raise PreflightError("Native Pico requires the dedicated Rokae 100Hz controller")
    if pico and not native and not external:
        raise PreflightError("Python IK Pico requires an explicitly configured external station")
    if not pico and (teleop.get("linear_speed_m_s") is None or teleop.get("angular_speed_rad_s") is None):
        raise PreflightError("手柄固定模式必须保留时间速度参数")
    if not (station / "poses").is_dir():
        raise PreflightError("站点必须包含独立 poses 目录")
    interfaces = []
    arm_driver = expanded(read_json(station / "arm.json"), station)
    if set(arm_driver.get("arms", {})) != set(sides):
        raise PreflightError("arm.json 侧别与模式不一致")
    for side in sides:
        arm = robot.get(f"{side}_arm") if dual else robot.get("arm")
        if not isinstance(arm, dict) or arm.get("type") != (
            "ros2_pico_servo" if native else "ros2_joint_trajectory"
        ):
            raise PreflightError(f"{side} 臂后端与模式不一致")
        if not external and not arm_driver["arms"][side].get("enforce_joint_safety"):
            raise PreflightError(f"{side} 臂必须保留驱动关节保护")
        if external:
            if arm_driver.get("driver_kind") != "external" or arm_driver["arms"][side] != arm:
                raise PreflightError("External arm manifest and preset must agree exactly")
            if arm.get("driver_kind", "external") != "external" or arm.get("recovery_enabled", False):
                raise PreflightError("External driver cannot use Rokae recovery")
            names = arm.get("joint_names", [])
            if len(names) not in (6, 7) or len(set(names)) != len(names):
                raise PreflightError("External arm requires six or seven ordered joints")
            for label in ("joint_limits", "joint_velocity_limits", "joint_acceleration_limits"):
                if set(arm.get(label) or {}) != set(names):
                    raise PreflightError(f"External arm requires explicit {label}")
        model = absolute_path(arm.get("urdf_path"), f"{side} urdf_path")
        if not model.is_file():
            raise PreflightError(f"缺少机械臂模型: {model}")
        if external:
            continue
        component = f"hand-{side}" if dual else "hand"
        hand = read_json(station / f"{component}.json")
        iface = hand.get("can_interface", "")
        if (
            hand.get("side") != side
            or not isinstance(iface, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,15}", iface)
        ):
            raise PreflightError(f"{component}.json 侧别或 CAN 接口无效")
        interfaces.append(iface)
    if len(set(interfaces)) != len(interfaces):
        raise PreflightError("左右手不能共用 CAN 接口")
    views = robot.get("cameras", {})
    if external or not views:
        profile = {"cameras": list(views.values())}
    else:
        sys.path.insert(0, str(ROOT / "src"))
        from linker_lerobot.decxin_profile import load_profile, select_views, station_profile_path

        try:
            profile = select_views(load_profile(station_profile_path(station, cfg)), views)
        except (OSError, ValueError) as exc:
            raise PreflightError(str(exc)) from exc
    camera_count = len(profile.get("cameras", []))
    if not camera_count and preset.get("include_images", True):
        raise PreflightError("固定站点缺少相机配置")
    for camera in profile["cameras"]:
        if camera.get("device") and not Path(camera["device"]).exists():
            raise PreflightError(f"相机设备路径不存在: {camera['device']}")
    base = absolute_path(cfg.get("conda_base"), "conda_base")
    workspace = absolute_path(cfg.get("workspace"), "workspace")
    env_name = cfg.get("environment", "")
    if not isinstance(env_name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", env_name):
        raise PreflightError("无效 Conda 环境名称")
    for path in [
        base / "etc/profile.d/conda.sh",
        base / "envs" / env_name / "bin/python",
        workspace / "install/local_setup.bash",
        Path("/opt/ros/jazzy/setup.bash"),
    ]:
        if not path.is_file():
            raise PreflightError(f"缺少运行环境文件: {path}")
    if type(cfg.get("ros_domain")) is not int or not 0 <= cfg["ros_domain"] <= 232:
        raise PreflightError("无效 ROS domain")
    if type(cfg.get("ui_port")) is not int or not 1 <= cfg["ui_port"] <= 65535:
        raise PreflightError("无效网页端口")
    components = ("cameras",) if not external and camera_count else ()
    if not external:
        components += ("hand-left", "hand-right") if dual else ("hand",)
    components += ("arm",) + (("pico",) if pico else ()) + ("web",)
    return Plan(mode, station, cfg, preset, components, tuple(interfaces), camera_count)


def proc_records():
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            args = [x.decode(errors="replace") for x in (entry / "cmdline").read_bytes().split(b"\0") if x]
            yield {
                "pid": int(entry.name),
                "state": fields[0],
                "group": int(fields[2]),
                "start": fields[19],
                "args": args,
            }
        except (OSError, IndexError, ValueError):
            continue


def foreign_services(records=None):
    found = []
    for record in proc_records() if records is None else records:
        args = record["args"]
        if not args or record["pid"] == os.getpid() or record["state"] == "Z":
            continue
        executable = Path(args[0]).name
        if executable in {"bash", "sh", "dash", "zsh", "fish", "tee"}:
            continue
        workers = {
            "linker-lerobot-ui",
            "linker-pico-bridge",
            "linker-lerobot-pico-bridge",
            "run_arm.py",
            "run_hand.py",
        }
        if (
            executable == "ros2_control_node"
            or any(Path(arg).name in workers for arg in args)
            or "linker_lerobot.scripts.run_hand" in args
            or "linker_lerobot.cameras.decxin" in args
            or executable == "component_container_mt"
            and any("clawbot_cam_" in arg for arg in args)
        ):
            found.append(record["pid"])
    return found


def lock_busy(path):
    """Probe an existing lock without creating/modifying metadata or directories."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        return False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PreflightError(f"资源锁不是普通文件: {path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


def port_free(port, *, udp=False):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM if udp else socket.SOCK_STREAM) as sock:
        if not udp:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def check_can(iface, *, run=subprocess.run):
    repair = shlex.join([str(ROOT / "scripts/can_up.sh"), iface, "1000000"])
    try:
        result = run(
            ["ip", "-details", "-json", "link", "show", "dev", iface],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        links = json.loads(result.stdout)
        link = links[0]
        info = link["linkinfo"]
        data = info["info_data"]
        mode = data.get("ctrlmode", [])
        if "ctrlmode" not in data and not isinstance(data.get("ctrlmode_supported"), list):
            raise ValueError("CAN control modes could not be verified")
        if not isinstance(mode, list):
            raise ValueError("CAN control mode is unavailable")
        invalid = {str(flag).upper().replace("_", "-") for flag in mode} & {"LOOPBACK", "LISTEN-ONLY", "FD"}
        if (
            info.get("info_kind") != "can"
            or link.get("mtu") != 16
            or "UP" not in link.get("flags", [])
            or data.get("bittiming", {}).get("bitrate") != 1000000
            or invalid
            or data.get("state") in {"BUS-OFF", "STOPPED", "SLEEPING"}
        ):
            raise ValueError("需要 UP、classic CAN 1Mbps、loopback/listen-only 关闭")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise PreflightError(
            f"{iface} 尚未就绪: {exc}\n现场检查后可执行: {repair}\n入口不会自动配置 CAN。"
        ) from exc


def check_runtime(plan):
    busy = foreign_services()
    if busy:
        raise PreflightError(f"仍有旧控制/网页/输入/相机服务，先在其原终端停止；PID={busy}")
    path = Path(f"/tmp/linker-runtime-{os.getuid()}/mode.lock")
    if lock_busy(path):
        raise PreflightError("全局控制或离线计算资源正被占用；请先结束已有任务")
    for port in {8899, plan.config["ui_port"]}:
        if not port_free(port):
            raise PreflightError(f"网页端口 {port} 已占用，入口不会复用或终止未知服务")
    if plan.mode != "gamepad-right":
        for port, udp in [(60061, False), (63901, False), (29888, True)]:
            if not port_free(port, udp=udp):
                raise PreflightError(f"Pico {'UDP' if udp else 'TCP'} 端口 {port} 已占用")
    for iface in plan.interfaces:
        if lock_busy(Path(f"/tmp/linker-hand-{iface}.lock")):
            raise PreflightError(f"{iface} 已被其他机械手驱动占用")
        check_can(iface)


@contextmanager
def launch_lock():
    path = Path(f"/tmp/linker-teleop-{os.getuid()}.lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        if os.fstat(fd).st_uid != os.getuid():
            raise PreflightError("启动器锁不属于当前用户")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PreflightError("已有统一遥操入口运行，请在其终端结束") from exc
        yield
    finally:
        os.close(fd)


def control_lease():
    # Import the stdlib-only lease module directly, without importing ROS/ML packages.
    path = ROOT / "src/linker_lerobot/runtime_resources.py"
    spec = importlib.util.spec_from_file_location("_teleop_runtime_resources", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RuntimeResources().acquire("control", "fixed teleop supervisor")


def ready_line(plan, component, line):
    if component == "arm" and getattr(plan, "config", {}).get("driver_kind") == "external":
        return "external arm interfaces ready:" in line
    if component == "cameras":
        return f"{plan.camera_count} cameras running;" in line
    if component == "pico":
        return "pico services started" in line
    if component == "web":
        return f"Uvicorn running on http://127.0.0.1:{plan.config['ui_port']}" in line
    if component == "arm":
        # Spawner output is historical; current hardware health decides readiness.
        return False
    if component in ("hand-left", "hand-right"):
        side = component.removeprefix("hand-")
    else:
        # A single-side station names the component just "hand"; take the side
        # from its fixed preset instead of assuming the right hand.
        side = (getattr(plan, "preset", None) or {}).get("robot", {}).get("side", "right")
        if side not in ("left", "right"):
            side = "right"
    return (
        "Configured and activated all the parsed controllers list" in line
        and f"{side}_hand_controller" in line
    )


@dataclass
class Child:
    component: str
    process: object
    ready: bool = False
    tail: deque = field(default_factory=lambda: deque(maxlen=30))
    fault: str = ""
    health_required: bool = False
    health_received: float | None = None
    healthy_samples: int = 0
    healthy_since: float | None = None
    health_detail: str = "waiting for arm health observer"


def observe_line(plan, child, line):
    """Latch real driver failures even when a later spawner prints success."""
    child.tail.append(line.rstrip())
    if "[impedance-diagnostic]" in line:
        # Historical controller text is evidence, not a lifecycle transition.
        return
    fatal_arm_markers = (
        "RCI/ServoJ 故障:",
        "Hardware error contained:",
        "Deactivating following hardware components as their write cycle resulted in an error",
        "Deactivating following controllers as their hardware components write cycle resulted in an error",
        "Error while attempting mode switch when deactivating controllers in write cycle",
    )
    if child.component == "arm" and any(marker in line for marker in fatal_arm_markers):
        child.fault = child.fault or line.rstrip()
        child.ready = False
    if not child.fault and ready_line(plan, child.component, line):
        child.ready = True


def observe_health(child, report, now):
    child.health_received = now
    child.health_detail = str(report.get("detail", "invalid health report"))
    if report.get("sdk_handover") and not report.get("fatal"):
        return  # SDK owns the arm; controllers come back when its goal restores them
    if report.get("fatal") or (child.ready and not report.get("ready")):
        child.fault = child.fault or child.health_detail
    if report.get("ready"):
        child.healthy_samples += 1
        if child.healthy_since is None:
            child.healthy_since = now
    else:
        child.healthy_samples = 0
        child.healthy_since = None
    # Require several independent snapshots over a real window, not log timing.
    child.ready = (
        child.healthy_samples >= 3
        and child.healthy_since is not None
        and now - child.healthy_since >= 1.0
        and not child.fault
    )


def arm_health_contract(plan):
    sys.path.insert(0, str(ROOT / "src"))
    from linker_lerobot.pico.servo_config import PICO_SERVO_PROTOCOL_VERSION, control_contract

    sides = ("left", "right") if plan.mode.endswith("-dual") else (plan.mode.rsplit("-", 1)[1],)
    expected = {}
    for side in sides:
        arm = plan.preset["robot"].get(f"{side}_arm") or plan.preset["robot"]["arm"]
        native = arm["type"] == "ros2_pico_servo"
        contract = {
            "hardware": f"{side.capitalize()}ArmSystem",
            "joint_names": list(arm.get("joint_names") or [f"{side[0]}_joint_{i}" for i in range(1, 8)]),
            "type": (
                "linker_pico_servo/PicoServoController"
                if native
                else "joint_trajectory_controller/JointTrajectoryController"
            ),
        }
        if native:
            mode, fingerprint = control_contract(arm)
            contract.update(
                control_mode=mode,
                control_profile_fingerprint=fingerprint,
                protocol_version=PICO_SERVO_PROTOCOL_VERSION,
            )
        expected[(arm.get("controller_name") or f"{side}_arm_controller").strip("/")] = contract
    return expected


def spawn_arm_health(plan, arm_child):
    if plan.config.get("driver_kind") == "external":
        return None
    # Reuse the exact environment isolation used by this station's own arm.
    spec = importlib.util.spec_from_file_location("_teleop_deployment", ROOT / "scripts/deployment.py")
    deployment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deployment)
    run = plan.data_root / "runs" / (dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-arm-health")
    run.mkdir(parents=True, exist_ok=False)
    report_path = run / "arm-health.jsonl"
    print(f"[arm-health] ROS observation log: {report_path}", flush=True)
    command = [
        "python",
        "-u",
        str(ROOT / "scripts/teleop_arm_health.py"),
        "--report-jsonl",
        str(report_path),
        "--expected",
        json.dumps(arm_health_contract(plan), separators=(",", ":")),
    ]
    lines = [
        "set -eo pipefail",
        "source " + shlex.quote(str(Path(plan.config["conda_base"]) / "etc/profile.d/conda.sh")),
        "source " + shlex.quote(str(ROOT / "scripts/activate_linker.sh")),
        "exec " + shlex.join(command),
    ]
    process = subprocess.Popen(
        ["bash", "-c", "\n".join(lines)],
        cwd=ROOT,
        env=deployment.environment(plan.config, plan.station),
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    observer = Child("arm-health", process, ready=True)
    arm_child.health_required = True

    def consume():
        for line in process.stdout:
            observer.tail.append(line.rstrip())
            if line.startswith("ARM_HEALTH "):
                try:
                    report = json.loads(line.removeprefix("ARM_HEALTH "))
                    if not isinstance(report, dict) or type(report.get("ready")) is not bool:
                        raise ValueError("invalid readiness report")
                    observe_health(arm_child, report, time.monotonic())
                except (ValueError, TypeError) as exc:
                    arm_child.fault = arm_child.fault or f"invalid arm health report: {exc}"
        process.stdout.close()

    threading.Thread(target=consume, daemon=True, name="teleop-arm-health-output").start()
    return observer


def spawn_component(plan, component):
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    process = subprocess.Popen(
        plan.command(component),
        cwd=ROOT,
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    child = Child(component, process)

    def consume():
        for line in process.stdout:
            observe_line(plan, child, line)
            if any(
                marker in line for marker in ("[deployment]", "[impedance-diagnostic]", "ERROR", "Traceback")
            ):
                print(f"[{component}] {line.rstrip()}", flush=True)
        process.stdout.close()

    threading.Thread(target=consume, daemon=True, name=f"teleop-{component}-output").start()
    return child


def group_alive(pid):
    return any(record["group"] == pid and record["state"] != "Z" for record in proc_records())


class Supervisor:
    def __init__(
        self,
        plan,
        *,
        spawn=spawn_component,
        health_spawn=spawn_arm_health,
        clock=time.monotonic,
        pause=time.sleep,
        group_signal=os.killpg,
        alive=group_alive,
        startup_timeout=90,
        shutdown_timeout=40,
    ):
        self.plan, self.spawn, self.clock, self.pause = plan, spawn, clock, pause
        self.health_spawn = health_spawn
        self.group_signal, self.alive = group_signal, alive
        self.startup_timeout, self.shutdown_timeout = startup_timeout, shutdown_timeout
        self.children = []
        self.stopping = False

    def request_stop(self, *_):
        self.stopping = True

    def check_children(self):
        for child in self.children:
            if child.fault:
                raise RuntimeError(f"{child.component} 故障: {child.fault}\n" + "\n".join(child.tail))
            if (
                child.health_required
                and child.health_received is not None
                and self.clock() - child.health_received > 3
            ):
                raise RuntimeError(f"{child.component} 健康监测超时: {child.health_detail}")
            code = child.process.poll()
            if code is not None:
                raise RuntimeError(f"{child.component} 意外退出({code})\n" + "\n".join(child.tail))

    def shutdown(self):
        failures = []
        by_name = {child.component: child for child in self.children}
        for name in STOP_ORDER:
            child = by_name.get(name)
            if child is None:
                continue
            pid = child.process.pid
            if self.alive(pid):
                print(f"正在停止本入口启动的 {name} (进程组 {pid})…", flush=True)
                with suppress(ProcessLookupError):
                    self.group_signal(pid, signal.SIGINT)
                deadline = self.clock() + self.shutdown_timeout
                while self.alive(pid) and self.clock() < deadline:
                    child.process.poll()  # reap the owned launcher while workers finish
                    self.pause(0.1)
                if self.alive(pid):
                    failures.append(f"{name} 进程组 {pid} 未确认退出；请在现场检查，未强制杀死")
            child.process.poll()
        if failures:
            raise RuntimeError("\n".join(failures))

    def run(self):
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        for sig in previous:
            signal.signal(sig, self.request_stop)
        try:
            for component in self.plan.components:
                if self.stopping:
                    return
                self.check_children()
                print(f"启动 {component}…", flush=True)
                child = self.spawn(self.plan, component)
                self.children.append(child)
                if component == "arm":
                    observer = self.health_spawn(self.plan, child)
                    if observer is not None:
                        self.children.append(observer)
                deadline = self.clock() + self.startup_timeout
                while not child.ready:
                    self.check_children()
                    if self.stopping:
                        return
                    if self.clock() >= deadline:
                        raise RuntimeError(
                            f"{component} 启动等待超时: {child.health_detail}\n" + "\n".join(child.tail)
                        )
                    self.pause(0.1)
                self.check_children()
                print(f"{component} 已就绪", flush=True)
            print(
                f"服务已就绪：http://127.0.0.1:{self.plan.config['ui_port']}；"
                f"固定预设 {self.plan.preset['name']}。网页连接 Session 后才开始遥操。Ctrl+C 按顺序停止这些服务。",
                flush=True,
            )
            while not self.stopping:
                self.check_children()
                self.pause(0.2)
        finally:
            try:
                self.shutdown()
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("mode", choices=(*MODES, *ALIASES))
    parser.add_argument("action", nargs="?", choices=("check", "commands", "start"), default="check")
    parser.add_argument("--allow-motion", action="store_true")
    parser.add_argument("--preset", help="Fixed task preset; defaults to the station baseline")
    args = parser.parse_args(argv)
    if args.action == "start" and not args.allow_motion:
        parser.error("start 会连接并初始化真实硬件；现场操作请显式传入 --allow-motion")
    try:
        plan = load_plan(args.registry.expanduser(), args.mode, args.preset)
        if args.action == "start":
            with launch_lock():
                check_runtime(plan)
                with control_lease():
                    Supervisor(plan).run()
        else:
            if lock_busy(Path(f"/tmp/linker-teleop-{os.getuid()}.lock")):
                raise PreflightError("已有统一遥操入口运行")
            check_runtime(plan)
            print(
                f"检查通过：{plan.mode}；station={plan.station}；data_root={plan.data_root}；"
                f"ROS domain={plan.config['ros_domain']}；preset={plan.preset['name']}"
            )
            if args.action == "commands":
                print("以下命令分别在独立终端运行；手和臂会连接、初始化硬件：")
                for component in plan.components:
                    print(shlex.join(plan.command(component)))
        return 0
    except (PreflightError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(f"遥操入口未完成: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
