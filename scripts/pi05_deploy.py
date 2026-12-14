#!/usr/bin/env python3
"""Shared implementation for seven independent hardware/model/client/pose entry points."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import deployment  # noqa: E402
import policy_environment  # noqa: E402

from lerobot.rtc_protocol_version import RTC_PROTOCOL_VERSION  # noqa: E402
from linker_lerobot.policy_cli import (  # noqa: E402
    add_session_arguments,
    apply_session_overrides,
    positive_float,
    positive_int,
    read_local_config,
)
from linker_lerobot.rtc_budget import check_startup_budget  # noqa: E402

HARDWARE = {"cameras", "hand", "arm", "pico"}


def build_parser(entry=None):
    descriptions = {
        "cameras": "只启动相机驱动，实时显示日志；Ctrl+C 只停止本入口启动的相机",
        "hand": "只启动右手驱动，实时显示日志；Ctrl+C 只停止本入口启动的手",
        "arm": "只启动右臂驱动，实时显示日志；Ctrl+C 只停止本入口启动的臂",
        "pico": "只启动 Pico 桥接，实时显示日志；连接头显客户端后保持本终端运行",
        "model": "只加载和预热模型，保持 ready；推理客户端退出后模型继续常驻",
        "inference": "只启动推理客户端，使用已 ready 的模型及臂手、相机驱动；无需 Pico",
        "pose": "通过已有臂手驱动恢复初始位姿；不启动其他组件",
    }
    parser = argparse.ArgumentParser(description=descriptions.get(entry, "七个独立入口的共享工具"))
    if entry is None:
        parser.add_argument(
            "command",
            choices=("cameras", "hand", "arm", "pico", "model", "run", "shadow", "sensors", "check", "pose"),
        )
    elif entry == "inference":
        parser.add_argument(
            "--mode", dest="command", choices=("run", "shadow", "sensors", "check"), default="run"
        )
    else:
        parser.set_defaults(command=entry)
    parser.add_argument("--profile", type=Path, default=ROOT / "configs/tasks/durian/deploy.json")
    parser.add_argument("--station", type=Path, help="覆盖当前站点")
    parser.add_argument("--dry-run", action="store_true", help="只显示配置，不启动子进程或连接设备")
    parser.add_argument("--startup-timeout", type=positive_float, default=180, help="启动/反馈检查超时，秒")
    if entry in (None, "arm", "hand", "inference", "pose"):
        parser.add_argument("--allow-motion", action="store_true", help="允许当前入口使能硬件或执行动作")
    else:
        parser.set_defaults(allow_motion=False)
    if entry in (None, "model"):
        parser.add_argument("--model-env", help="模型 Conda 环境")
        parser.add_argument("--denoise-steps", type=positive_int, help="模型去噪次数")
        parser.add_argument("--device", help="模型设备，如 cuda 或 cuda:0")
        parser.add_argument("--dtype", choices=("float32", "bfloat16"))
    if entry in (None, "model", "inference"):
        parser.add_argument("--port", type=int, help="本地模型 RPC 端口")
    if entry in (None, "inference"):
        add_session_arguments(parser)
        parser.add_argument(
            "--skip-check",
            action="store_true",
            help="跳过启动前的 check 客户端；run 自身仍会构建并校验契约，仅在配置未变时使用",
        )
        parser.add_argument(
            "--skip-sensors",
            action="store_true",
            help="跳过启动前的传感器预检；运行期仍逐帧校验观测时效和时间偏差，仅在驱动已验证时使用",
        )
    if entry in (None, "pose"):
        parser.add_argument("--pose-file", type=Path, help="初始位姿文件")
        parser.add_argument(
            "--velocity-scale", type=positive_float, default=0.05, help="回位臂速度比例，最大 0.2"
        )
        parser.add_argument("--hand-speed", type=positive_float, default=0.3, help="回位手速度 rad/s，最大 1")
        parser.add_argument(
            "--arm-speed",
            type=positive_float,
            default=0.05,
            help="通用 v2 位姿臂速度 rad/s，最大 0.2；SDK v1 使用 velocity-scale",
        )
    return parser


def read_plan(args):
    profile = read_local_config(args.profile, ("station", "policy_config", "service_config", "pose_file"))
    station = (args.station or Path(profile["station"])).expanduser().resolve()
    station, station_cfg = deployment.load_station(SimpleNamespace(station=station))
    plan = {
        "station": str(station),
        "station_config": station_cfg,
        "command": args.command,
        "allow_motion": args.allow_motion,
        "offline": True,
        "cleanup": "Only processes started by this entry; all other hardware and model services remain running.",
    }
    # Driver, Pico and pose entry points must also work when the model environment
    # or training assets are unavailable. They never load model/session templates.
    if args.command in HARDWARE:
        plan["components"] = [args.command]
        return plan
    if args.command == "pose":
        pose = (args.pose_file or Path(profile["pose_file"])).expanduser().resolve()
        if args.velocity_scale > 0.2 or args.hand_speed > 1:
            raise ValueError("回位速度要求 velocity-scale <= 0.2、hand-speed <= 1")
        if not pose.is_file():
            raise FileNotFoundError(pose)
        schema = json.loads(pose.read_text()).get("schema")
        if schema == "linker_initial_pose_v2":
            if args.arm_speed > 0.2 or args.velocity_scale != 0.05:
                raise ValueError("通用 v2 位姿使用 --arm-speed <= 0.2 rad/s；不要设置 --velocity-scale")
            plan["arm_speed"] = args.arm_speed
        elif args.arm_speed != 0.05:
            raise ValueError("SDK v1 位姿使用 --velocity-scale；--arm-speed 仅用于通用 v2 位姿")
        plan.update(pose_file=str(pose), velocity_scale=args.velocity_scale, hand_speed=args.hand_speed)
        return plan
    session = read_local_config(
        profile["policy_config"], ("capture_config", "capture_data_root", "output_dir")
    )
    source = Path(profile["policy_config"]).parent
    for key in ("checkpoint", "dataset_info", "tokenizer"):
        if session.get("policy", {}).get(key):
            session["policy"][key] = str((source / Path(session["policy"][key]).expanduser()).resolve())
    execution = session.get("policy", {}).get("execution", {})
    if execution.get("trajectory_validation_report"):
        execution["trajectory_validation_report"] = str(
            (source / Path(execution["trajectory_validation_report"]).expanduser()).resolve()
        )
    session = apply_session_overrides(session, args)
    session["capture_config"] = str(station / "preset.json")
    service = read_local_config(
        profile["service_config"],
        (
            "checkpoint_path",
            "observations_path",
            "tokenizer_path",
            "dataset_root",
            "session_config",
        ),
    )
    if args.port is not None:
        if not 1 <= args.port <= 65535:
            raise ValueError("--port 必须在 1～65535 之间")
        service["service_port"] = args.port
    session["policy"]["server_address"] = (
        f"{service.get('service_host', '127.0.0.1')}:{service.get('service_port', 8081)}"
    )
    if service.get("service_host", "127.0.0.1") not in {"127.0.0.1", "localhost"}:
        raise ValueError("部署入口仅支持本机 RPC")
    if args.command == "model":
        for flag in ("device", "dtype"):
            if getattr(args, flag) is not None:
                service[flag] = session["policy"][flag] = getattr(args, flag)
        if args.denoise_steps is not None:
            service["num_inference_steps"] = args.denoise_steps
        if not re.fullmatch(r"cuda(?::\d+)?", service["device"]):
            raise ValueError("--device 必须是 cuda 或 cuda:N")
        model_env = args.model_env or profile["model_env"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", model_env):
            raise ValueError("无效的模型环境名称")
        plan["model_env"] = model_env
    else:
        if any(
            getattr(args, key, None) is not None for key in ("model_env", "denoise_steps", "device", "dtype")
        ):
            raise ValueError("模型超参请在 start_policy_model.py 设置；客户端使用已经 ready 的模型")
        plan["model_settings"] = "Inherited from the ready service before connecting the client."
    plan.update(session=session, service=service)
    return plan


def process_stat(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return {"ppid": int(fields[1]), "group": int(fields[2]), "start": fields[19]}
    except (OSError, IndexError):
        return None


def group_members(group):
    return [
        int(p.name)
        for p in Path("/proc").iterdir()
        if p.name.isdigit() and (info := process_stat(int(p.name))) and info["group"] == group
    ]


def owned_by_station(pid, station, component):
    """Reuse only an existing deployment.py start with the exact station and component.

    Dual-hand stations start the two sides as ``hand-left``/``hand-right``, so a
    ``hand`` dependency accepts either side's starter.
    """
    names = {component, f"{component}-left", f"{component}-right"} if component == "hand" else {component}
    for _ in range(20):
        info = process_stat(pid)
        if not info:
            return False
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
            if any(Path(a).name == "deployment.py" for a in args) and "start" in args and "--station" in args:
                source = Path(args[args.index("--station") + 1]).expanduser()
                if not source.is_absolute():
                    source = Path(f"/proc/{pid}/cwd").resolve() / source
                return bool(names.intersection(args)) and source.resolve() == station
        except (OSError, ValueError, IndexError):
            return False
        pid = info["ppid"]
    return False


@contextmanager
def workstation_lock(domain, resource="control"):
    # Each component owns a separate lock; model ports are global on this host.
    # Inference and pose share the control lock to prevent overlapping motion.
    model_port = resource.removeprefix("model-") if resource.startswith("model-") else None
    if model_port is not None:
        if not model_port.isdigit() or not 1 <= int(model_port) <= 65535:
            raise ValueError(f"Unknown lock resource: {resource}")
        name = f"model-{int(model_port)}.lock"
    elif resource in {"control", "arm", "hand", "cameras", "pico", "check"}:
        name = f"domain-{domain}-{resource}.lock"
    else:
        raise ValueError(f"Unknown lock resource: {resource}")
    path = ROOT / ".cache/pi05/launcher" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"同一 ROS domain 的 {resource} 已有部署入口在运行；先结束该命令") from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class Launcher:
    def __init__(self, args, plan):
        self.args, self.plan = args, plan
        self.station = Path(plan["station"])
        self.station_cfg = plan["station_config"]
        self.owned = []
        self.drains = []
        self.dependencies = {}
        self.out = ROOT / "outputs/pi05-launch" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.out.mkdir(parents=True)
        self.write("effective.json", plan)
        self.resolved = None

    def write(self, name, value):
        (self.out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def capture_command(self, arguments):
        env = deployment.environment(self.station_cfg, self.station)
        env.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUNBUFFERED="1"
        )
        script = "\n".join(
            [
                "set -eo pipefail",
                "source " + shlex.quote(str(Path(self.station_cfg["conda_base"]) / "etc/profile.d/conda.sh")),
                "source " + shlex.quote(str(ROOT / "scripts/activate_linker.sh")),
                "exec " + shlex.join(["python", *map(str, arguments)]),
            ]
        )
        return ["bash", "-c", script], env

    def model_command(self, arguments):
        # Validate the installed environment with the same marker as run_pi05.py.
        env = policy_environment.clean_environment()
        conda = str(Path(self.station_cfg["conda_base"]) / "bin/conda")
        prefix = policy_environment.environment_prefix(conda, self.plan["model_env"], env)
        if prefix is None or not (prefix / policy_environment.MARKER).is_file():
            raise RuntimeError(f"模型环境不存在：{self.plan['model_env']}；请先安装模型环境")
        marker = json.loads((prefix / policy_environment.MARKER).read_text())
        if (
            not marker.get("complete")
            or marker.get("repo") != str(ROOT)
            or marker.get("fingerprint") != policy_environment.model_fingerprint()
        ):
            raise RuntimeError("模型环境校验失败，请先运行 setup_pi05_conda.sh 更新指定环境")
        env.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            PYTHONUNBUFFERED="1",
            HF_HUB_CACHE=str(ROOT / ".cache/pi05/huggingface"),
        )
        # exec after activation keeps the model worker as the tracked process-group leader.
        script = "\n".join(
            [
                "set -eo pipefail",
                "source " + shlex.quote(str(Path(self.station_cfg["conda_base"]) / "etc/profile.d/conda.sh")),
                "conda activate " + shlex.quote(self.plan["model_env"]),
                "exec "
                + shlex.join(["python", "-m", "linker_lerobot.scripts.pi05_inference", *map(str, arguments)]),
            ]
        )
        return ["bash", "-c", script], env

    def spawn(self, name, command, env, *, foreground=False):
        log = self.out / f"{name}.log"
        with log.open("a") as stream:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE if foreground else stream,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        if foreground:

            def tee():
                with log.open("a") as target:
                    for line in proc.stdout:
                        target.write(line)
                        target.flush()
                        print(line, end="", flush=True)
                proc.stdout.close()

            drain = threading.Thread(target=tee, name="pi05-console", daemon=True)
            drain.start()
            self.drains.append(drain)
        info = process_stat(proc.pid)
        item = {
            "name": name,
            "process": proc,
            "start": info["start"] if info else None,
            "log": str(log),
            "group": proc.pid,
        }
        self.owned.append(item)
        self.write(
            "processes.json",
            [{k: (v.pid if k == "process" else v) for k, v in p.items()} for p in self.owned],
        )
        print(f"[pi05] {name}: pid={proc.pid}" + ("" if foreground else f"，日志 {log}"), flush=True)
        return proc

    def wait(self, proc, *, timeout=None):
        deadline = time.monotonic() + timeout if timeout else float("inf")
        while proc.poll() is None:
            self.check_services(exclude=proc)
            if time.monotonic() >= deadline:
                raise TimeoutError("子进程启动/检查超时，详见本次日志目录")
            time.sleep(0.1)
        return proc.returncode

    def check_services(self, exclude=None):
        for pid, dependency in self.dependencies.items():
            info = process_stat(pid)
            if info is None or info["start"] != dependency["start"]:
                raise RuntimeError(f"依赖的 {dependency['name']} 进程已退出或改变（pid={pid}）；停止当前操作")
        for item in self.owned:
            proc = item["process"]
            if (
                proc is not exclude
                and item["name"] in {"model", "arm", "hand", "pico", "cameras"}
                and proc.poll() is not None
            ):
                raise RuntimeError(f"{item['name']} 提前退出，查看 {item['log']}")

    def capture(self, command, *, duration=None, foreground=True, timeout=None):
        args = ["scripts/run_policy.py", command, "--config", self.resolved["session_config"]]
        if duration is not None:
            args += ["--duration", str(duration)]
        proc = self.spawn("client-" + command, *self.capture_command(args), foreground=foreground)
        code = self.wait(proc, timeout=timeout)
        if code:
            raise RuntimeError(
                f"{command} 失败（exit={code}），查看 {self.out / ('client-' + command + '.log')}"
            )

    def prepare(self):
        if self.args.command != "model":
            raise RuntimeError("只有模型脚本可以准备和加载模型；客户端必须使用 ready 的服务")
        # This key routes generated files; it is not an integrity check. Every start
        # still validates original assets and the exported checkpoint in the model environment.
        self.resolved = None
        inputs = [
            ROOT / "scripts/pi05_deploy.py",
            ROOT / "src/linker_lerobot/scripts/pi05_service.py",
            ROOT / "src/linker_lerobot/policy_checkpoint.py",
            ROOT / "src/linker_lerobot/rpc_checkpoint.py",
            ROOT / "src/linker_lerobot/hardware_contract.py",
            self.station / "preset.json",
        ]
        for folder in (
            self.plan["service"].get("checkpoint_path"),
            self.plan["service"].get("tokenizer_path"),
        ):
            if folder and Path(folder).is_dir():
                inputs.extend(p for p in Path(folder).iterdir() if p.is_file())
        if self.plan["session"]["policy"].get("dataset_info"):
            dataset_info = Path(self.plan["session"]["policy"]["dataset_info"])
            inputs.append(dataset_info)
            inputs.extend(
                path
                for path in (
                    dataset_info.parent / "stats.json",
                    dataset_info.parent / "linker/hardware_contract.json",
                )
                if path.is_file()
            )
        identity = [
            self.plan["session"],
            self.plan["service"],
            [
                (str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns)
                if p.is_file()
                else (str(p.resolve()), None, None)
                for p in sorted(inputs)
            ],
        ]
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        directory = ROOT / ".cache/pi05/launcher" / key
        directory.mkdir(parents=True, exist_ok=True)
        manifest = directory / "resolved.json"
        # A previous manifest only locates outputs. It cannot certify source contracts,
        # processors or cached weight links, so never bypass prepare on its existence.
        # Remove stale resolution before spawning: success must produce a fresh manifest.
        manifest.unlink(missing_ok=True)
        session, service = directory / "session.template.json", directory / "service.template.json"
        session.write_text(json.dumps(self.plan["session"], indent=2) + "\n")
        service.write_text(json.dumps(self.plan["service"], indent=2) + "\n")
        proc = self.spawn(
            "prepare",
            *self.model_command(
                [
                    "prepare",
                    "--config",
                    service,
                    "--session-config",
                    session,
                    "--manifest",
                    manifest,
                    "--offline",
                ]
            ),
        )
        if self.wait(proc, timeout=self.args.startup_timeout):
            raise RuntimeError(f"配置准备失败，查看 {self.out / 'prepare.log'}")
        self.resolved = json.loads(manifest.read_text())
        self.write("resolved.json", self.resolved)

    def check_other_writer(self):
        if self.args.command not in {"run", "pose"}:
            return
        for pid, argv in deployment.processes():
            if Path(argv[0]).name in deployment.SHELLS:
                continue
            if "run" in argv and any(
                a == "linker_lerobot.scripts.policy_session" or Path(a).name == "run_policy.py" for a in argv
            ):
                raise RuntimeError(f"已有策略客户端 pid={pid}；先结束旧 run，避免同时控制")
        if deployment.component_processes("web", self.station_cfg):
            try:
                with urlopen(
                    f"http://127.0.0.1:{self.station_cfg['ui_port']}/api/session/status", timeout=2
                ) as response:
                    state = json.load(response).get("state")
            except (OSError, URLError, ValueError) as exc:
                raise RuntimeError("无法确认采集网页 Session 状态，请先断开/退出网页 Session") from exc
            if state not in {"idle", "disconnected"}:
                raise RuntimeError(f"采集网页 Session 状态为 {state}；请先断开该 Session")

    def driver_plan(self, names, *, require_running=False):
        missing = []
        for name in names:
            if name in self.station_cfg.get("external_components", []):
                print(
                    f"[pi05] {name} uses operator-owned external drivers; sensor checks verify readiness",
                    flush=True,
                )
                continue
            running = deployment.component_processes(name, self.station_cfg)
            if running:
                if not all(owned_by_station(pid, self.station, name) for pid, _ in running):
                    raise RuntimeError(
                        f"已有 {name} 驱动属于其他站点或来源未知；请先在其原终端停止，不会自动切换控制器"
                    )
                for pid, _ in running:
                    info = process_stat(pid)
                    if info is None:
                        raise RuntimeError(f"{name} 进程已退出，请检查其终端")
                    self.dependencies[pid] = {"name": name, "start": info["start"]}
                print(f"[pi05] 使用已运行的 {name}，本入口退出时保留", flush=True)
            else:
                missing.append(name)
        if missing and require_running:
            commands = [
                f"python3 scripts/start_policy_{name}.py"
                + (" --allow-motion" if name in {"arm", "hand"} else "")
                for name in missing
            ]
            raise RuntimeError(
                f"缺少已运行的组件：{', '.join(missing)}。请先在独立终端执行：" + "；".join(commands)
            )
        return missing

    def start_drivers(self, missing):
        allowed = {self.args.command} if self.args.command in HARDWARE else set()
        if set(missing) - allowed:
            raise RuntimeError("此入口不能启动这些组件；驱动和 Pico 必须由各自脚本启动")
        if set(missing) & {"arm", "hand"} and not self.args.allow_motion:
            raise ValueError("启动臂手驱动需要 --allow-motion")
        for name in missing:
            args = [
                sys.executable,
                str(ROOT / "scripts/deployment.py"),
                "start",
                name,
                "--station",
                str(self.station),
            ]
            if name in {"arm", "hand"}:
                args.append("--allow-motion")
            env = deployment.environment(self.station_cfg, self.station)
            env.update(PYTHONUNBUFFERED="1", RCUTILS_LOGGING_BUFFERED_STREAM="0")
            self.spawn(name, args, env, foreground=True)

    def supervise_components(self):
        label = self.args.command
        print(
            f"[pi05] {label} 持续运行，输出同时显示在本终端并保存到 {self.out}；Ctrl+C 只停止本入口启动的进程。",
            flush=True,
        )
        if label == "pico":
            print("[pi05] 请在 Pico 客户端连接本机。", flush=True)
        while True:
            self.check_services()
            time.sleep(0.5)

    def ready_report(self):
        # Read local readiness metadata only. Do not send Ready/Setup RPCs here:
        # those reset server state and must belong exclusively to the real client.
        wanted = self.plan["session"]["policy"]
        checkpoint = None
        if self.args.command == "model" and self.resolved:
            checkpoint = json.loads(Path(self.resolved["session_config"]).read_text())["policy"]["checkpoint"]
        server_hash = deployment.sha(ROOT / "src/lerobot/async_inference/policy_server.py")
        model_hash = deployment.sha(ROOT / "src/lerobot/policies/pi05/modeling_pi05.py")
        for path in sorted((ROOT / "outputs/pi05-service").glob("*/server.json"), reverse=True):
            try:
                report = json.loads(path.read_text())
                info = process_stat(report.get("pid", -1))
                settings = report.get("settings", {})
                if (
                    report.get("state") == "ready"
                    and info
                    and info["start"] == report.get("process_start_ticks")
                    and report.get("address") == wanted["server_address"]
                    and report.get("server_source_sha256") == server_hash
                    and report.get("model_source_sha256") == model_hash
                    and report.get("fixed_policy_setup") is True
                    and settings.get("checkpoint_path") == self.plan["service"].get("checkpoint_path")
                    and (checkpoint is None or report.get("checkpoint_path") == checkpoint)
                ):
                    return {**report, "report_path": str(path)}
            except (OSError, ValueError):
                continue
        return None

    def write_client_config(self):
        path = self.out / "policy_session.resolved.json"
        path.write_text(json.dumps(self.plan["session"], indent=2) + "\n")
        self.resolved = {"session_config": str(path)}
        self.write("resolved.json", self.resolved)
        self.write("effective.json", self.plan)

    def connect_model(self):
        report = self.ready_report()
        if report is None:
            raise RuntimeError(
                "没有匹配且 ready 的模型服务；请先运行 python3 scripts/start_policy_model.py 并等待 ready"
            )
        rtc = self.plan["session"]["policy"].get("rtc", False)
        capability = report.get("rtc", {})
        if rtc:
            reported_version = capability.get("protocol_version")
            if type(reported_version) is not int or reported_version != RTC_PROTOCOL_VERSION:
                raise ValueError(
                    f"RTC 协议版本不兼容：模型服务={reported_version!r}，"
                    f"当前客户端要求 v{RTC_PROTOCOL_VERSION}；请更新并重启匹配的模型服务"
                )
            mode = self.plan["session"]["policy"].get("rtc_mode", "guided")
            mode_capability = capability.get("modes", {}).get(mode)
            if mode_capability is None:
                if mode != "guided":
                    raise ValueError("模型服务未提供 trained RTC 能力；请更新并重启模型服务")
                mode_capability = capability
            if mode_capability.get("ready") is not True:
                raise ValueError(
                    f"模型尚未通过 RTC 预热：{mode_capability.get('error') or '请检查模型服务的 RTC 预热报告'}"
                )
            budget = check_startup_budget(
                self.plan["session"]["policy"],
                report["settings"]["service_fps"],
                mode_capability.get("p95_ms", float("nan")),
                training_max_delay=mode_capability.get("training_max_delay"),
            )
            self.plan["rtc_startup_budget"] = budget
            print(f"[pi05] RTC budget: {json.dumps(budget, ensure_ascii=False)}", flush=True)
        source_name = report.get("settings", {}).get("session_config")
        if not isinstance(source_name, str) or not source_name:
            raise ValueError("ready 服务缺少部署配置；请使用 start_policy_model.py 启动模型")
        source = Path(source_name)
        trained = json.loads(source.read_text())["policy"]
        policy = self.plan["session"]["policy"]
        if Path(trained["dataset_info"]).resolve() != Path(policy["dataset_info"]).resolve():
            raise ValueError("模型服务的训练数据 schema 与当前站点配置不一致")
        if trained["checkpoint"] != report["checkpoint_path"]:
            raise ValueError("模型 ready 报告与导出的 checkpoint 配置不一致")
        # Model device/precision/sampling belong to the persistent model process;
        # session duration, task, deadlines and action scheduling remain client settings.
        policy.update({key: trained[key] for key in ("checkpoint", "tokenizer", "device", "dtype")})
        policy.update(backend="rpc", server_address=report["address"])
        self.dependencies[report["pid"]] = {"name": "model", "start": report["process_start_ticks"]}
        self.plan["model_settings"] = report["settings"]
        self.plan["rtc_capability"] = capability
        self.plan["model_report"] = report["report_path"]
        self.write_client_config()
        print(
            f"[pi05] 使用已 ready 的模型 pid={report['pid']}；RTC={'on' if rtc else 'off'}；退出客户端后模型保持运行",
            flush=True,
        )

    def start_model(self):
        if self.args.command != "model":
            raise RuntimeError("模型只能由 start_policy_model.py 启动")
        service = self.plan["service"]
        if not deployment.port_is_free(
            service.get("service_host", "127.0.0.1"), service.get("service_port", 8081)
        ):
            if not self.ready_report():
                raise RuntimeError(
                    "模型端口已占用，但无法确认是当前配置/代码的服务；请先停止旧服务，或用 --port 选择空闲端口"
                )
            print("[pi05] 复用已就绪的模型服务，退出时保留", flush=True)
            return
        self.spawn(
            "model",
            *self.model_command(["serve", "--config", self.resolved["service_config"], "--offline"]),
            foreground=True,
        )

    def wait_model(self):
        deadline = time.monotonic() + self.args.startup_timeout
        while (report := self.ready_report()) is None:
            self.check_services()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"模型服务未就绪，查看 {self.out / 'model.log'}")
            time.sleep(0.5)
        self.dependencies[report["pid"]] = {"name": "model", "start": report["process_start_ticks"]}
        print("[pi05] 模型 ready，保持本终端运行；推理客户端退出后模型继续常驻", flush=True)

    def wait_sensors(self):
        deadline = time.monotonic() + self.args.startup_timeout
        while True:
            try:
                self.capture(
                    "sensors", duration=2, foreground=False, timeout=max(1, deadline - time.monotonic())
                )
                print("[pi05] 传感器和控制器检查通过", flush=True)
                return
            except RuntimeError:
                self.check_services()
                if time.monotonic() >= deadline:
                    raise
                print("[pi05] 等待驱动/相机就绪，详见 client-sensors.log", flush=True)
                time.sleep(1)

    def restore(self, *, dry_run=False):
        args = [
            "scripts/right_initial_pose.py",
            "restore",
            "--station",
            self.station,
            "--file",
            self.plan["pose_file"],
            "--velocity-scale",
            self.args.velocity_scale,
            "--hand-speed",
            self.args.hand_speed,
        ]
        if json.loads(Path(self.plan["pose_file"]).read_text()).get("schema") == "linker_initial_pose_v2":
            args = [
                "scripts/initial_pose.py",
                "restore",
                "--config",
                self.station / "preset.json",
                "--file",
                self.plan["pose_file"],
                "--arm-speed",
                self.args.arm_speed,
                "--hand-speed",
                self.args.hand_speed,
            ]
            if not dry_run:
                args.append("--allow-motion")
        if dry_run:
            args.append("--dry-run")
        proc = self.spawn(
            "pose-check" if dry_run else "pose", *self.capture_command(args), foreground=not dry_run
        )
        if self.wait(proc):
            raise RuntimeError("初始位姿回放/反馈检查失败，请检查复位日志")

    def execute(self):
        command = self.args.command
        if command in {"arm", "hand", "run", "pose"} and not self.args.allow_motion:
            raise ValueError("启动臂手驱动或执行真机动作需要明确加 --allow-motion")
        if command in HARDWARE:
            self.start_drivers(self.driver_plan(self.plan["components"]))
            self.supervise_components()
            return
        if command == "model":
            self.prepare()
            self.start_model()
            self.wait_model()
            self.supervise_components()
            return
        self.check_other_writer()
        if command == "pose":
            self.driver_plan(("arm", "hand"), require_running=True)
            deadline = time.monotonic() + self.args.startup_timeout
            while True:
                try:
                    self.restore(dry_run=True)
                    break
                except RuntimeError:
                    self.check_services()
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(1)
            self.restore()
            return
        if command != "check":
            self.driver_plan(("arm", "hand", "cameras"), require_running=True)
        if command in {"run", "shadow"}:
            self.connect_model()
        else:
            self.write_client_config()
        if command == "run":
            print("[pi05] 独立策略推理：无需 Pico，不响应遥操输入；Ctrl+C 停止本次推理", flush=True)
        if command == "check":
            self.capture("check", timeout=self.args.startup_timeout)
            return
        if getattr(self.args, "skip_check", False):
            print(
                "[pi05] 已跳过启动前 check 客户端；run 自身仍会构建并校验契约",
                flush=True,
            )
        else:
            self.capture("check", timeout=self.args.startup_timeout)
        if getattr(self.args, "skip_sensors", False):
            print(
                "[pi05] 已跳过启动前传感器预检；运行期间仍会校验观测时效和时间偏差",
                flush=True,
            )
        else:
            self.wait_sensors()
        self.capture(command)

    def cleanup(self):
        # Cancel the command writer/pose first, then power/driver owners, then the model.
        order = {"pose": 1, "arm": 2, "hand": 3, "pico": 4, "cameras": 5, "model": 6}
        errors = []
        for item in sorted(self.owned, key=lambda p: order.get(p["name"], 0)):
            proc, group = item["process"], item["group"]
            info = process_stat(proc.pid)
            if info and info["start"] != item["start"]:
                errors.append(f"{item['name']} PID 已复用，不发送信号")
                continue
            if not group_members(group):
                proc.poll()
                continue
            print(f"[pi05] 停止本次启动的 {item['name']}", flush=True)
            try:
                os.killpg(group, signal.SIGINT)
            except ProcessLookupError:
                continue
            deadline = time.monotonic() + max(
                30, self.plan.get("session", {}).get("policy", {}).get("request_timeout_s", 10) + 20
            )
            while group_members(group) and time.monotonic() < deadline:
                proc.poll()
                time.sleep(0.1)
            if group_members(group):
                # Do not force-kill a driver while its hardware stop is uncertain.
                errors.append(f"{item['name']} 停止未确认，pid/group={group}；请查看日志和现场状态")
        for drain in self.drains:
            drain.join(timeout=2)
        if errors:
            raise RuntimeError("; ".join(errors))


def main(argv=None, *, entry=None):
    args = build_parser(entry).parse_args(argv)
    plan = read_plan(args)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    resource = args.command if args.command in HARDWARE | {"check"} else "control"
    if args.command == "model":
        resource = f"model-{plan['service'].get('service_port', 8081)}"
    with workstation_lock(plan["station_config"]["ros_domain"], resource):
        launcher = Launcher(args, plan)
        print(f"[pi05] 本次记录：{launcher.out}", flush=True)
        outcome = {"success": False}
        try:
            launcher.execute()
            outcome["success"] = True
        except BaseException as exc:
            outcome["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                previous = signal.signal(
                    signal.SIGINT, lambda *_: print("[pi05] 正在等待停止确认…", flush=True)
                )
                try:
                    launcher.cleanup()
                finally:
                    signal.signal(signal.SIGINT, previous)
            except BaseException as exc:
                outcome.update(success=False, cleanup_error=str(exc))
                raise
            finally:
                launcher.write("result.json", outcome)
    return 0


def cli(entry=None):
    try:
        return main(entry=entry)
    except KeyboardInterrupt:
        print("[pi05] 已中断；只清理本入口启动的进程", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"[pi05] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(cli())
