#!/usr/bin/env python3
"""Passively record ROS arm diagnostics in Framework or a standalone ROS environment."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def snapshot_command(directory, name, command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        text = result.stdout + result.stderr
        if result.returncode:
            text += f"\n[exit code: {result.returncode}]\n"
    except (OSError, subprocess.TimeoutExpired) as exc:
        text = f"[snapshot failed: {exc}]\n"
    (directory / name).write_text(text)


def get_json(url):
    with urllib.request.urlopen(url, timeout=2) as response:
        return json.load(response)


def capture_sidecars(directory, options, stop):
    """Linux joystick events are supplemental input observations, not control-loop samples."""
    joystick = None
    try:
        joystick = os.open(options["joystick"], os.O_RDONLY | os.O_NONBLOCK)
    except OSError as exc:
        (directory / "gamepad_unavailable.txt").write_text(str(exc) + "\n")
    next_status = 0.0
    try:
        with (
            (directory / "gamepad_events.jsonl").open("w") as events,
            (directory / "session_status.jsonl").open("w") as statuses,
        ):
            while not stop.is_set():
                if joystick is not None:
                    try:
                        while True:
                            data = os.read(joystick, 8)
                            if len(data) != 8:
                                raise OSError("Joystick disconnected or incomplete event")
                            device_ms, value, kind, number = struct.unpack("<IhBB", data)
                            record = {
                                "receive_time_ns": time.time_ns(),
                                "device_time_ms": device_ms,
                                "value": value,
                                "event_type": kind & 0x7F,
                                "number": number,
                                "initial": bool(kind & 0x80),
                            }
                            events.write(json.dumps(record) + "\n")
                    except BlockingIOError:
                        pass
                    except OSError as exc:
                        events.write(
                            json.dumps({"receive_time_ns": time.time_ns(), "error": str(exc)}) + "\n"
                        )
                        os.close(joystick)
                        joystick = None
                if time.monotonic() >= next_status:
                    record = {"receive_time_ns": time.time_ns()}
                    try:
                        record["status"] = get_json(options["web_url"].rstrip("/") + "/api/session/status")
                    except Exception as exc:
                        record["error"] = str(exc)
                    statuses.write(json.dumps(record, ensure_ascii=False) + "\n")
                    statuses.flush()
                    events.flush()
                    next_status = time.monotonic() + 1.0
                stop.wait(0.02)
    finally:
        if joystick is not None:
            os.close(joystick)


def archive_sdk_definition(directory, topic):
    """Archive the discovered wire type, even when old/new drivers use different packages."""
    snapshot_command(
        directory, "sdk_topics.txt", ["ros2", "topic", "list", "--no-daemon", "--spin-time", "2", "-t"]
    )
    match = re.search(
        r"^" + re.escape(topic) + r"\s+\[([^]]+)\]$", (directory / "sdk_topics.txt").read_text(), re.M
    )
    types = [part.strip() for part in match.group(1).split(",")] if match else []
    metadata = {"topic": topic, "types": types, "status": "unavailable"}
    if len(types) > 1:
        metadata["status"] = "ambiguous"
        write_json(directory / "sdk_observation_schema.json", metadata)
        raise RuntimeError(f"SDK 话题存在多个消息类型，请分开录制：{types}")
    if types:
        wire_type = types[0]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*/msg/[A-Za-z][A-Za-z0-9_]*", wire_type):
            raise RuntimeError(f"无效 SDK 消息类型：{wire_type}")
        snapshot_command(
            directory, "sdk_observation_definition.txt", ["ros2", "interface", "show", wire_type]
        )
        package_name = wire_type.split("/", 1)[0]
        if package_name != "rokae_control_msgs":
            raise RuntimeError(f"SDK 消息类型 {wire_type} 不受支持，请使用 rokae_control_msgs 驱动")
        package = subprocess.run(
            ["ros2", "pkg", "prefix", package_name], capture_output=True, text=True, timeout=15
        )
        if package.returncode == 0:
            source = Path(package.stdout.strip()) / "share" / package_name / "msg"
            if source.is_dir():
                shutil.copytree(source, directory / package_name / "msg", dirs_exist_ok=True)
                metadata["status"] = "archived"
    write_json(directory / "sdk_observation_schema.json", metadata)


def worker_command(stage, options):
    """Run the recorder in the current Conda + ROS environment."""
    environment = os.environ.copy()
    transport = {
        "ROS_DOMAIN_ID": options["ros_domain_id"],
        "ROS_LOG_DIR": str(stage / "ros_logs"),
        "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
        "ROS_AUTOMATIC_DISCOVERY_RANGE": os.environ.get("ROS_AUTOMATIC_DISCOVERY_RANGE", "SUBNET"),
        "FASTRTPS_DEFAULT_PROFILES_FILE": str(stage / "capture/dds_profile.xml"),
        "FASTDDS_DEFAULT_PROFILES_FILE": str(stage / "capture/dds_profile.xml"),
    }
    environment.update(transport)
    environment.pop("ROS_LOCALHOST_ONLY", None)
    return [sys.executable, str(stage / "worker.py"), "--worker", str(stage)], environment


def worker(stage):
    import yaml  # Provided by the sourced ROS environment.

    options = json.loads((stage / "options.json").read_text())
    directory = stage / "capture"
    directory.mkdir(exist_ok=True)
    side = options["side"]
    controller = f"/{side}_arm_controller"
    topics = [
        "/joint_states",
        "/dynamic_joint_states",
        controller + "/joint_trajectory",
        controller + "/controller_state",
        controller + "/speed_scaling_input",
        f"/{side}_arm/sdk/observations",
        "/tf",
        "/tf_static",
        "/robot_description",
        "/robot_io_descriptor",
        "/diagnostics",
        "/diagnostics_agg",
        "/rosout",
        "/parameter_events",
        "/controller_manager/activity",
        "/controller_manager/statistics/full",
        "/controller_manager/introspection_data/full",
        "/linker/joint_states",
        "/linker/joint_commands",
        f"/linker/{side}_ee_pose",
        f"/{side}_hand/gesture_cmd",
        f"/{side}_hand/gesture_status",
        f"/{side}_hand_controller/commands",
        "/joy",
    ]
    # Let rosbag2 adapt dynamic-topic QoS to publishers. Preserve latched model/TF.
    qos = {
        name: {
            "history": "keep_last",
            "depth": 100,
            "reliability": "reliable",
            "durability": "transient_local",
        }
        for name in ["/tf_static", "/robot_description", "/robot_io_descriptor"]
    }
    (directory / "qos.yaml").write_text(yaml.safe_dump(qos))
    write_json(directory / "requested_topics.json", topics)
    write_json(directory / "options.json", options)
    print("正在保存话题、控制器参数和消息定义……", flush=True)
    jobs = [
        ("topics_before.txt", ["ros2", "topic", "list", "--no-daemon", "--spin-time", "2", "-t"]),
        ("controllers.txt", ["ros2", "control", "list_controllers"]),
        ("nodes.txt", ["ros2", "node", "list", "--no-daemon", "--spin-time", "2"]),
        ("controller_parameters.yaml", ["ros2", "param", "dump", controller]),
        ("controller_manager_parameters.yaml", ["ros2", "param", "dump", "/controller_manager"]),
        (
            "controller_state_definition.txt",
            ["ros2", "interface", "show", "control_msgs/msg/JointTrajectoryControllerState"],
        ),
        ("joint_state_publishers.txt", ["ros2", "topic", "info", "/joint_states", "--verbose"]),
        (
            "trajectory_publishers_before.txt",
            ["ros2", "topic", "info", controller + "/joint_trajectory", "--verbose"],
        ),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(snapshot_command, directory, name, command) for name, command in jobs]
        for future in futures:
            future.result()
    try:
        write_json(
            directory / "saved_presets.json",
            get_json(options["web_url"].rstrip("/") + "/api/devices/presets"),
        )
    except Exception as exc:
        (directory / "presets_unavailable.txt").write_text(str(exc) + "\n")
    archive_sdk_definition(directory, f"/{side}_arm/sdk/observations")
    command = [
        "ros2",
        "bag",
        "record",
        "-s",
        "mcap",
        "-o",
        str(directory / "bag"),
        "--disable-keyboard-controls",
        "--node-name",
        "arm_vibration_recorder",
        "--qos-profile-overrides-path",
        str(directory / "qos.yaml"),
        "--topics",
        *topics,
    ]
    write_json(directory / "record_command.json", command)
    stop = threading.Event()
    sidecars = threading.Thread(target=capture_sidecars, args=(directory, options, stop), daemon=True)
    sidecars.start()
    forced = False
    recorder = None
    started = time.monotonic()
    try:
        with (directory / "recorder.log").open("w") as log:
            recorder = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            # Give DDS discovery time; a running process alone does not prove data delivery.
            while (
                time.monotonic() - started < 3 and recorder.poll() is None and not (stage / "STOP").exists()
            ):
                time.sleep(0.1)
            if recorder.poll() is not None:
                raise RuntimeError("rosbag2 启动失败，请查看 recorder.log")
            print("录制进程已启动。可在网页连接手柄并操作；结束后在本终端按 Ctrl+C。", flush=True)
            print("建议保留静止、单轴运动、回中/松开 RB 三段，并记录振动出现的时间。", flush=True)
            while recorder.poll() is None and not (stage / "STOP").exists():
                if options["duration"] and time.monotonic() - started >= options["duration"]:
                    break
                time.sleep(0.1)
    finally:
        if recorder is not None and recorder.poll() is None:
            os.killpg(recorder.pid, signal.SIGINT)
            try:
                recorder.wait(timeout=30)
            except subprocess.TimeoutExpired:
                forced = True
                os.killpg(recorder.pid, signal.SIGKILL)
                recorder.wait()
        stop.set()
        sidecars.join(timeout=5)
    archive_sdk_definition(directory, f"/{side}_arm/sdk/observations")
    snapshot_command(directory, "bag_info.txt", ["ros2", "bag", "info", str(directory / "bag")])
    snapshot_command(
        directory,
        "trajectory_publishers_after.txt",
        ["ros2", "topic", "info", controller + "/joint_trajectory", "--verbose"],
    )
    metadata = directory / "bag/metadata.yaml"
    if not metadata.exists():
        raise RuntimeError("缺少 bag/metadata.yaml，录制未正常结束；保留原始文件供排查")
    info = yaml.safe_load(metadata.read_text())["rosbag2_bagfile_information"]
    counts = {
        row["topic_metadata"]["name"]: row["message_count"] for row in info["topics_with_message_count"]
    }
    duration = info["duration"]["nanoseconds"] / 1e9
    feedback_ok = all(
        counts.get(topic, 0) > 0 for topic in ["/joint_states", controller + "/controller_state"]
    )
    commands_ok = counts.get(controller + "/joint_trajectory", 0) > 0
    valid_bag = not forced and recorder.returncode == 0 and feedback_ok
    lost_reports = [
        int(value)
        for value in re.findall(
            r"Number of messages lost on the transport layer: (\d+)",
            (directory / "recorder.log").read_text(),
        )
    ]
    summary = {
        "duration_s": duration,
        "message_counts": counts,
        "recorder_exit_code": recorder.returncode,
        "forced_stop": forced,
        "feedback_received": feedback_ok,
        "trajectory_received": commands_ok,
        "transport_loss_reports": lost_reports,
        "status": "commands_and_feedback"
        if valid_bag and commands_ok
        else "feedback_only"
        if valid_bag
        else "incomplete",
        "vibration_reproduced": "unknown; fill in NOTES.md",
        "missing_or_empty_topics": [topic for topic in topics if not counts.get(topic)],
    }
    write_json(directory / "capture_summary.json", summary)
    print(
        f"录制结束：{duration:.1f} 秒，{sum(counts.values())} 条消息；状态：{summary['status']}", flush=True
    )
    for topic in [
        "/joint_states",
        controller + "/joint_trajectory",
        controller + "/controller_state",
        f"/{side}_arm/sdk/observations",
    ]:
        print(f"  {topic}: {counts.get(topic, 0)}", flush=True)
    if lost_reports:
        print(
            f"注意：录制器报告传输丢消息 {lost_reports}，分析时请检查时间间隔；详见 recorder.log。",
            flush=True,
        )
    if not commands_ok:
        print("注意：没有收到轨迹指令；本包不能代表手柄运动时的振动复现。", flush=True)
    return 0 if valid_bag else 1


def main():
    parser = argparse.ArgumentParser(
        description="机械臂振动诊断：被动录制 ROS 2 MCAP，保存手柄事件/配置并打包。"
    )
    parser.add_argument("--duration", type=float, default=0, help="录制秒数；默认 0 表示直到 Ctrl+C")
    parser.add_argument("--side", choices=["right", "left"], default="right")
    parser.add_argument(
        "--runtime",
        choices=["standalone"],
        default="standalone",
        help="使用当前已加载的 Conda + ROS 环境（唯一受支持模式）",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/arm-vibration")
    parser.add_argument("--web-url", default="http://127.0.0.1:8910")
    parser.add_argument("--joystick", default="/dev/input/js0")
    parser.add_argument("--note", default="", help="本次操作/现象说明")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if not 0 <= args.duration < float("inf"):
        parser.error("--duration 必须是有限的非负秒数")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    output = args.output_root.expanduser().resolve() / f"{stamp}-{args.side}"
    if output.exists() or output.with_suffix(".tar.gz").exists():
        parser.error(f"输出已存在：{output}")
    stage = Path(tempfile.mkdtemp(prefix="linker-arm-vibration-", dir="/tmp"))
    shutil.copy2(__file__, stage / "worker.py")
    options = {key: value for key, value in vars(args).items() if key not in {"worker", "output_root"}}
    options.update(
        ros_transport="udp",
        ros_domain_id=os.environ.get("ROS_DOMAIN_ID", "0"),
        started_local=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    write_json(stage / "options.json", options)
    if not shutil.which("ros2"):
        shutil.rmtree(stage)
        parser.error("standalone 模式需要先加载 ROS Jazzy 和本项目 ros2_ws/install/local_setup.bash")
    directory = stage / "capture"
    directory.mkdir()
    # Match the workbench transport: root Framework publishers and a user-owned
    # recorder cannot reliably exchange Fast DDS shared-memory data on this host.
    shutil.copy2(ROOT / "src/linker_lerobot/ros2/udp_images.xml", directory / "dds_profile.xml")
    source_files = [
        "src/linker_lerobot/teleoperators/gamepad_arm_hand.py",
        "src/linker_lerobot/teleoperators/gamepad_motion.py",
        "src/linker_lerobot/teleoperators/gamepad_mapping.py",
        "src/linker_lerobot/robots/arm/ros2_joint_trajectory.py",
        "src/linker_lerobot/robots/config.py",
        "src/linker_lerobot/processor/ee_to_joint_step.py",
        "src/linker_lerobot/processor/factory.py",
        "src/linker_lerobot/kinematics/filters.py",
        "src/linker_lerobot/web/presets.py",
        "src/linker_lerobot/assets/ar507_right_tcp.urdf",
    ]
    for name in source_files:
        source = ROOT / name
        if source.is_file():
            target = directory / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    snapshot_command(
        directory,
        "git_revision.txt",
        [
            "env",
            "GIT_CONFIG_GLOBAL=/dev/null",
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            str(ROOT),
            "rev-parse",
            "HEAD",
        ],
    )
    (directory / "NOTES.md").write_text(
        "# 机械臂振动复现说明\n\n"
        f"录制开始准备时间：{options['started_local']}\n侧别：{args.side}\n\n"
        f"操作者备注：{args.note or '待补充'}\n\n"
        "请填写：是否复现振动、出现时间/录制后第几秒、运动轴与方向、速度档位、"
        "按住/松开 RB、是否空载、是否同时操作手指。\n\n"
        "bag/ 是 ROS 2 MCAP；bag_info.txt 和 capture_summary.json 列出实际消息数。\n"
        "gamepad_events.jsonl 是 Linux joystick 原始事件：event_type 1=按钮、2=轴；"
        "initial=true 是打开设备时的初始状态；轴序号不是网页映射。"
        "receive_time_ns 是读取事件时的宿主系统时间，device_time_ms 是设备事件毫秒时钟，"
        "不能当作控制循环采样时刻。\n"
        "session_status.jsonl 约每秒读取一次网页状态，不能代替高频轨迹数据。"
        "saved_presets.json 是已保存预设，不保证等于当前连接配置；请另附网页实际使用的高级 JSON。\n"
        "SDK header 是主机获取完成时间，须结合 active/valid/age_sec/sequence 判断有效性；"
        "缺失或无效的力矩/力数据不能解释为零。\n"
        "source/ 是录制准备时本地控制相关文件快照；不是全部依赖或完整运行环境。\n"
        "若同时使用网页录制，请附相应 episode 的 control.mcap 与配置，补充逐控制步输入/IK 记录。\n"
        "不要在连接真机的 ROS domain 直接回放此包：包内包含真实控制指令。\n"
    )
    command, environment = worker_command(stage, options)
    print(f"输出目录：{output}\n仅订阅诊断数据；按 Ctrl+C 停止并打包。", flush=True)

    def request_stop(signum, frame):
        (stage / "STOP").touch()
        print("正在停止录制并写入索引，请稍候……", flush=True)

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, request_stop)
    process = subprocess.Popen(command, env=environment, start_new_session=True)
    try:
        while True:
            try:
                code = process.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if process.poll() is None:
            (stage / "STOP").touch()
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, signal.default_int_handler if signum == signal.SIGINT else signal.SIG_DFL)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(directory, output)
    archive = output.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output, arcname=output.name)
    shutil.rmtree(stage)
    print(f"\n数据目录：{output}\n可发送压缩包：{archive}", flush=True)
    if code:
        print(
            "录制或校验失败，包内文件仅供排查，请查看 recorder.log 和 capture_summary.json。", file=sys.stderr
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
