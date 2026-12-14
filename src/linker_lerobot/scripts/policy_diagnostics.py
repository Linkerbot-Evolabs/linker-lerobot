"""Independent, read-only recorder for policy jitter and timing investigation."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import platform
import queue
import shutil
import socket
import statistics
import subprocess
import threading
import time
from collections import Counter, OrderedDict, defaultdict, deque
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

from linker_lerobot.continuity import JointContinuity
from linker_lerobot.diagnostics import MAX_PACKET, ROOT, endpoint, sanitize


def write_json(path, data):
    path.write_text(json.dumps(sanitize(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def positive(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("必须是有限正数")
    return value


def parser():
    result = argparse.ArgumentParser(
        description="只读记录推理、关节轨迹和系统资源；不启动或控制任何硬件/模型"
    )
    result.add_argument("--profile", type=Path, default=ROOT / "configs/tasks/durian/deploy.json")
    result.add_argument("--station", type=Path)
    result.add_argument("--output-dir", type=Path, default=ROOT / "outputs/policy-diagnostics")
    result.add_argument("--duration", type=positive, help="记录秒数；省略则持续到 Ctrl+C")
    result.add_argument("--resource-period", type=positive, default=1.0, help="CPU/GPU 采样间隔秒数")
    result.add_argument("--max-size-mib", type=positive, default=2048, help="数据上限，达到后仅停止记录器")
    result.add_argument("--min-free-mib", type=positive, default=512)
    result.add_argument("--topic", action="append", default=[], help="追加只读 ROS 话题，可重复")
    result.add_argument("--no-ros", action="store_true", help="仅采集进程遥测和资源；不会记录控制器原始反馈")
    result.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return result


def read_profile(path, station=None):
    path = path.expanduser().resolve()
    profile = json.loads(path.read_text())
    for key in ("station", "policy_config", "service_config", "pose_file"):
        if profile.get(key):
            profile[key] = str((path.parent / Path(profile[key]).expanduser()).resolve())
    station = (station or Path(profile["station"])).expanduser().resolve()
    station_cfg = json.loads((station / "station.json").read_text())
    preset = json.loads((station / "preset.json").read_text())
    return profile, station, station_cfg, preset


def requested_topics(preset, extra=()):
    robot = preset.get("robot", {})
    sides = ("left", "right") if robot.get("side", "right") == "both" else (robot.get("side", "right"),)
    topics = {
        "/joint_states",
        "/dynamic_joint_states",
        "/diagnostics",
        "/diagnostics_agg",
        "/rosout",
        "/linker/joint_commands",
        "/linker/joint_states",
        "/parameter_events",
        "/controller_manager/activity",
        "/controller_manager/statistics/full",
    }
    for side in sides:
        for kind in ("arm", "hand"):
            cfg = robot.get(f"{side}_{kind}") or robot.get(kind) or {}
            topics.add(cfg.get("state_topic", "/joint_states"))
            topics.add(
                cfg.get("command_topic")
                or cfg.get("cmd_topic")
                or f"/{side}_{kind}_controller/" + ("joint_trajectory" if kind == "arm" else "commands")
            )
            topics.add(f"/{side}_{kind}_controller/controller_state")
        topics.update(
            {
                f"/{side}_arm/sdk/observations",
                f"/{side}_arm/sdk/diagnostics",
                f"/{side}_arm/sdk/validation_diagnostics",
                f"/linker/{side}_ee_pose",
            }
        )
    teleop = preset.get("teleop") or {}
    topics.update(
        {teleop.get("state_topic", "/pico/state"), teleop.get("diagnostics_topic", "/pico/input_status")}
    )
    topics.update(extra)
    return sorted(topic for topic in topics if topic)


class SocketReceiver:
    """One recorder per repository/user; never unlink another recorder's endpoint."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else endpoint()
        self.lock = None
        self.sock = None
        self.inode = None

    def __enter__(self):
        self.lock = self.path.with_suffix(".lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError("此仓库已有诊断记录器运行") from None
        try:
            if self.path.exists():
                import stat

                info = self.path.lstat()
                if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                    raise RuntimeError("诊断端点不是当前用户拥有的 socket")
                self.path.unlink()  # own stale endpoint under exclusive advisory lock
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
            self.sock.bind(str(self.path))
            self.path.chmod(0o600)
            self.inode = self.path.stat().st_ino
            self.sock.setblocking(False)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def drain(self, limit=2000):
        for _ in range(limit):
            try:
                packet = self.sock.recv(MAX_PACKET + 1)
            except BlockingIOError:
                break
            try:
                event = json.loads(packet)
                if (
                    not isinstance(event, dict)
                    or event.get("schema") != 1
                    or not isinstance(event.get("kind"), str)
                ):
                    raise ValueError("invalid telemetry envelope")
                yield event
            except (ValueError, UnicodeError):
                yield {"kind": "recorder_decode_error", "mono_ns": time.monotonic_ns(), "bytes": len(packet)}

    def __exit__(self, *args):
        if self.sock:
            self.sock.close()
        try:
            if self.inode is not None and self.path.lstat().st_ino == self.inode:
                self.path.unlink()
        except FileNotFoundError:
            pass
        if self.lock and not self.lock.closed:
            self.lock.close()


class RosObserver:
    """Only subscriptions; no robot classes, publishers or controller/service calls."""

    def __init__(self, topics):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rosidl_runtime_py.convert import message_to_ordereddict

        self.rclpy = rclpy
        self.convert = message_to_ordereddict
        self.context = Context()
        rclpy.init(args=[], context=self.context)
        self.node = rclpy.create_node(
            f"policy_diagnostics_{os.getpid()}",
            context=self.context,
            enable_rosout=False,
            start_parameter_services=False,
        )
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.wanted = set(topics)
        self.subscriptions = {}
        self.messages = queue.Queue(maxsize=10000)
        self.counts = Counter()
        self.dropped = 0
        self.errors = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._spin, name="diagnostics-ros", daemon=True)
        self.thread.start()

    def _spin(self):
        while not self.stop.is_set():
            try:
                self.executor.spin_once(timeout_sec=0.05)
            except Exception as exc:
                self.errors["executor"] = str(exc)
                self.stop.set()

    def discover(self):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rosidl_runtime_py.utilities import get_message

        graph = dict(self.node.get_topic_names_and_types())
        for topic in sorted(self.wanted):
            if topic in self.subscriptions or topic not in graph:
                continue
            types = graph[topic]
            if len(types) != 1:
                self.errors[topic] = f"ambiguous types: {types}"
                continue
            if types[0] in {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}:
                self.errors[topic] = (
                    "Image payloads omitted; camera timing comes from sensor_receive telemetry"
                )
                continue
            try:
                cls = get_message(types[0])
                qos = QoSProfile(
                    depth=200, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE
                )
                self.subscriptions[topic] = self.node.create_subscription(
                    cls, topic, self.callback(topic, types[0]), qos
                )
            except Exception as exc:
                self.errors[topic] = f"{type(exc).__name__}: {exc}"
        return graph

    def callback(self, topic, wire_type):
        def receive(message):
            record = {
                "kind": "ros_message",
                "topic": topic,
                "wire_type": wire_type,
                "mono_ns": time.monotonic_ns(),
                "wall_ns": time.time_ns(),
            }
            try:
                record["message"] = self.convert(message)
                self.messages.put_nowait(record)
                self.counts[topic] += 1
            except queue.Full:
                self.dropped += 1
            except Exception as exc:
                self.errors[topic] = str(exc)

        return receive

    def drain(self):
        for _ in range(2000):
            try:
                yield self.messages.get_nowait()
            except queue.Empty:
                break

    def close(self):
        self.stop.set()
        self.executor.wake()
        self.thread.join(timeout=2)
        self.executor.shutdown(timeout_sec=2)
        self.executor.remove_node(self.node)
        self.node.destroy_node()
        if self.context.ok():
            self.rclpy.shutdown(context=self.context)


def command_output(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=2)
        return {
            "returncode": result.returncode,
            "stdout": sanitize(result.stdout),
            "stderr": sanitize(result.stderr),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def discover_processes():
    result = set()
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != os.getuid():
                continue
            args = (path / "cmdline").read_bytes().decode(errors="replace").replace("\0", " ")
            if str(ROOT) in args or any(
                name in args
                for name in (
                    "ros2_control_node",
                    "rokae_hardware",
                    "linker_hand_driver",
                    "linker_decxin_camera",
                    "linker_native_camera",
                )
            ):
                result.add(int(path.name))
        except OSError:
            continue
    return result


def cpu_percent(sample, previous):
    if previous is None:
        return
    elapsed = (sample["mono_ns"] - previous["mono_ns"]) / 1e9
    if elapsed <= 0:
        return
    ticks = os.sysconf("SC_CLK_TCK")
    for pid, info in sample["processes"].items():
        old = previous["processes"].get(pid)
        if old and old["start_ticks"] == info["start_ticks"]:
            info["cpu_percent_one_core"] = 100 * (info["cpu_ticks"] - old["cpu_ticks"]) / ticks / elapsed
    try:
        current = list(map(int, sample["stat"].splitlines()[0].split()[1:9]))
        old = list(map(int, previous["stat"].splitlines()[0].split()[1:9]))
        total = sum(current) - sum(old)
        sample["cpu_percent_total"] = (
            100 * (1 - ((current[3] + current[4]) - (old[3] + old[4])) / total) if total else None
        )
    except (KeyError, IndexError, ValueError):
        pass


def system_sample(pids):
    sample = {
        "kind": "resources",
        "mono_ns": time.monotonic_ns(),
        "wall_ns": time.time_ns(),
        "loadavg": os.getloadavg(),
        "processes": {},
    }
    for filename in ("stat", "meminfo", "pressure/cpu", "pressure/memory", "pressure/io"):
        with suppress(OSError):
            sample[filename] = Path("/proc", filename).read_text()
    for pid in pids | {os.getpid()}:
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text()
            fields = stat_text.rsplit(")", 1)[1].split()
            sample["processes"][str(pid)] = {
                "stat": stat_text,
                "cpu_ticks": int(fields[11]) + int(fields[12]),
                "start_ticks": fields[19],
                "status": Path(f"/proc/{pid}/status").read_text(),
                "io": Path(f"/proc/{pid}/io").read_text(),
            }
        except (OSError, ValueError, IndexError):
            continue
    sample["nvidia_smi"] = command_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks.mem",
            "--format=csv,noheader,nounits",
        ]
    )
    sample["gpu_processes"] = command_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]
    )
    return sample


class Archives:
    def __init__(self, out, profile_path, profile, station, start_wall_ns):
        self.out = out / "configurations"
        self.out.mkdir()
        self.index = {}
        self.errors = {}
        self.start_ns = start_wall_ns
        self.base = [profile_path, station / "station.json", station / "preset.json"]
        self.base += [
            Path(profile[k]) for k in ("policy_config", "service_config", "pose_file") if profile.get(k)
        ]

    def copy(self, path):
        path = Path(path).expanduser().resolve()
        try:
            if not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
                return
            value = json.loads(path.read_text())
            self.errors.pop(str(path), None)
            encoded = json.dumps(sanitize(value), sort_keys=True, indent=2).encode()
            digest = hashlib.sha256(encoded).hexdigest()
            key = f"{path}:{digest}"
            if key not in self.index:
                name = f"{digest[:16]}-{path.name}"
                (self.out / name).write_bytes(encoded + b"\n")
                self.index[key] = {
                    "source": str(path),
                    "saved": name,
                    "redacted_sha256": digest,
                    "mtime_ns": path.stat().st_mtime_ns,
                    "size": path.stat().st_size,
                }
            if isinstance(value, dict):
                for container in (value, value.get("settings", {}), value.get("session", {})):
                    if not isinstance(container, dict):
                        continue
                    for k in ("session_config", "service_config", "capture_config", "dataset_info"):
                        if isinstance(container.get(k), str):
                            self.base.append((path.parent / Path(container[k]).expanduser()).resolve())
                checkpoint = value.get("checkpoint_path") or (value.get("policy") or {}).get("checkpoint")
                if checkpoint:
                    folder = (path.parent / Path(checkpoint).expanduser()).resolve()
                    self.base += [
                        folder / name
                        for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json")
                    ]
                policy = value.get("policy", {})
                if isinstance(policy, dict) and isinstance(policy.get("dataset_info"), str):
                    self.base.append((path.parent / Path(policy["dataset_info"]).expanduser()).resolve())
        except (OSError, ValueError, TypeError) as exc:
            self.errors[str(path)] = str(exc)

    def refresh(self):
        candidates = list(self.base)
        for pattern in (
            "outputs/pi05-service/*/server.json",
            "outputs/pi05-launch/*/effective.json",
            "outputs/pi05-launch/*/*.resolved.json",
            "outputs/policy-durian/*/report.json",
        ):
            paths = sorted(ROOT.glob(pattern), reverse=True)
            candidates.extend(paths[:4])
            candidates.extend(p for p in paths[4:] if p.stat().st_mtime_ns >= self.start_ns)
        for path in dict.fromkeys(candidates):
            self.copy(path)
        self.base = list(dict.fromkeys(self.base))[:200]
        write_json(self.out / "index.json", {"files": list(self.index.values()), "errors": self.errors})


class Analysis:
    """Streaming CSV exports. All latency differences use local monotonic time."""

    def __init__(self, out):
        self.counts = Counter()
        self.producers = {}
        self.last_seq = {}
        self.gaps = Counter()
        self.latencies = defaultdict(lambda: deque(maxlen=10000))
        self.requests = OrderedDict()
        self.evicted_requests = 0
        self.joint_previous = {}
        self.joint_continuity = defaultdict(JointContinuity)
        self.continuity_metrics = defaultdict(lambda: defaultdict(lambda: deque(maxlen=10000)))
        self.jump_max = {}
        self.last_block = {}
        self.switches = 0
        self.clamps = Counter()
        self.fallbacks = Counter()
        self.session_counts = defaultdict(Counter)
        self.session_periods = {}
        self.session_fallbacks = defaultdict(Counter)
        self.validation_reasons = defaultdict(Counter)
        self.validation_timeouts = defaultdict(Counter)
        self.rtc_status = {}
        self.rtc_budgets = {}
        self.model_deviations = defaultdict(lambda: defaultdict(lambda: deque(maxlen=10000)))
        self.raw = (out / "events.jsonl").open("w", buffering=1024 * 1024)
        self.joint_file = (out / "joint_trajectories.csv").open("w", newline="")
        columns = [
            "mono_ns",
            "session_id",
            "observation_id",
            "joint",
            "measured",
            "requested",
            "sent",
            "source",
            "block_id",
            "block_index",
            "clamped",
            "command_delta",
            "command_velocity_estimate",
            "measured_delta",
            "tracking_error_same_tick",
            "model_target",
            "model_to_sent_delta",
            "execution_representation",
            "sent_reference_ns",
            "trajectory_id",
            "sampled_model_target",
            "model_sample_ns",
            "chunk_switch",
            "switch_window",
            "continuity_reset",
            *[
                f"{layer}_{order}"
                for layer in ("model", "command", "feedback")
                for order in ("velocity", "acceleration", "jerk")
            ],
        ]
        self.joints = csv.DictWriter(self.joint_file, fieldnames=columns)
        self.joints.writeheader()
        self.switch_file = (out / "chunk_switches.jsonl").open("w")
        self.trajectory_file = (out / "trajectory_plans.jsonl").open("w")
        self.ros_joint_file = (out / "ros_joint_feedback.csv").open("w", newline="")
        self.ros_joints = csv.DictWriter(
            self.ros_joint_file,
            fieldnames=[
                "receive_mono_ns",
                "receive_wall_ns",
                "source_stamp_ns",
                "topic",
                "joint",
                "position",
                "velocity",
                "effort",
                "reference",
                "reference_velocity",
                "reference_acceleration",
                "output",
                "tracking_error",
                "clock_domain",
            ],
        )
        self.ros_joints.writeheader()
        self.bytes_written = 0

    def consume(self, event):
        event = sanitize(event)
        event["recorder_receive_ns"] = time.monotonic_ns()
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        self.raw.write(line)
        self.bytes_written += len(line.encode())
        kind = event.get("kind", "unknown")
        if kind in {"trajectory_published", "trajectory_handover_confirmed"}:
            self.trajectory_file.write(line)
        self.counts[kind] += 1
        producer = event.get("producer")
        if producer:
            seq = event.get("sequence", 0)
            before = self.last_seq.get(producer)
            if before is not None and seq > before + 1:
                self.gaps[producer] += seq - before - 1
            self.last_seq[producer] = seq
            self.producers[producer] = {
                "pid": event.get("pid"),
                "last_mono_ns": event.get("mono_ns"),
                "reported_drops": event.get("dropped_before", 0),
            }
        trace = event.get("trace") or {}
        session = event.get("session_id") or trace.get("session_id")
        if session is not None:
            self.session_counts[session][kind] += 1
            if kind == "session_config" and event.get("config", {}).get("fps", 0) > 0:
                self.session_periods[session] = int(1e9 / event["config"]["fps"])
            if kind == "target_validation":
                self.validation_reasons[session][event.get("reason", "unknown")] += 1
                if event.get("reason") == "timeout":
                    self.validation_timeouts[session][event.get("scope", "unspecified")] += 1
            if kind == "prediction":
                rtc = event.get("rtc") or {}
                self.session_fallbacks[session][rtc.get("reason", "rtc_off")] += 1
            if kind == "rtc_feedback":
                if event.get("rtc_status") is not None:
                    self.rtc_status[session] = event["rtc_status"]
                if event.get("rtc_budget") is not None:
                    self.rtc_budgets[session] = event["rtc_budget"]
        if trace.get("session_id") is not None:
            key = (trace["session_id"], trace.get("generation"), trace.get("observation_id"))
            row = self.requests.setdefault(key, dict(trace))
            row.update({k: v for k, v in trace.items() if v is not None})
            # Keep timings/identity only; complete chunks remain in events.jsonl.
            row[kind] = {
                k: v
                for k, v in event.items()
                if k
                in {
                    "mono_ns",
                    "timing_ms",
                    "finished_ns",
                    "index",
                    "age_ms",
                    "serialize_end_ns",
                    "get_end_ns",
                    "rtc_status",
                    "rtc_budget",
                }
            }
            if kind == "inference_start":
                row["sensors"] = event.get("samples", {})
                stamps = [sample.get("receive_monotonic_ns") for sample in row["sensors"].values()]
                stamps = [stamp for stamp in stamps if isinstance(stamp, int)]
                if stamps:
                    row["oldest_sensor_receive_ns"] = min(stamps)
            while len(self.requests) > 10000:
                self.requests.popitem(last=False)
                self.evicted_requests += 1
        metric_prefix = kind
        if kind == "control_tick":
            metric_prefix += "." + event.get("phase", "unknown")
        elif kind == "sensor_receive":
            metric_prefix += "." + event.get("topic", "unknown")
        for name, value in event.get("timing_ms", {}).items():
            if name.endswith("_ms") and isinstance(value, (int, float)) and math.isfinite(value):
                self.latencies[f"{metric_prefix}.{name}"].append(value)
        if kind == "prediction":
            rtc = event.get("rtc") or {}
            if not rtc.get("applied", False):
                self.fallbacks[rtc.get("reason", "rtc_off")] += 1
        if kind == "control_tick" and event.get("phase") == "dispatch":
            self.control(event)
        elif kind == "ros_message":
            self.ros_feedback(event)

    def ros_feedback(self, event):
        message = event.get("message", {})
        wire = event.get("wire_type")
        if wire == "sensor_msgs/msg/JointState":
            names = message.get("name", [])
            values = {
                "position": message.get("position", []),
                "velocity": message.get("velocity", []),
                "effort": message.get("effort", []),
            }
        elif wire == "control_msgs/msg/JointTrajectoryControllerState":
            names = message.get("joint_names", [])
            actual = message.get("feedback", message.get("actual", {}))
            reference = message.get("reference", message.get("desired", {}))
            values = {
                "position": actual.get("positions", []),
                "velocity": actual.get("velocities", []),
                "effort": actual.get("effort", []),
                "reference": reference.get("positions", []),
                "reference_velocity": reference.get("velocities", []),
                "reference_acceleration": reference.get("accelerations", []),
                "output": message.get("output", {}).get("positions", []),
                "tracking_error": message.get("error", {}).get("positions", []),
            }
        else:
            return
        stamp = message.get("header", {}).get("stamp", {})
        stamp_ns = stamp.get("sec", 0) * 1_000_000_000 + stamp.get("nanosec", 0)
        for i, name in enumerate(names):
            self.ros_joints.writerow(
                {
                    "receive_mono_ns": event["mono_ns"],
                    "receive_wall_ns": event.get("wall_ns"),
                    "source_stamp_ns": stamp_ns or None,
                    "topic": event["topic"],
                    "joint": name,
                    "clock_domain": "ros_header_unverified",
                    **{k: value[i] if i < len(value) else None for k, value in values.items()},
                }
            )

    def control(self, event):
        session = event["session_id"]
        proposal = event.get("policy") or {}
        observed = event.get("observation", {})
        now = event["mono_ns"]
        for joint, sent in event.get("sent", {}).items():
            group = joint.split(".")[0]
            dispatch = event.get("dispatch", {}).get(group, {})
            trace = dispatch.get("policy_trace") or {}
            # Pending SDK validation may send an older proposal: prefer its trace.
            obs_id = trace.get("observation_id")
            if obs_id is None and trace.get("block_id"):
                with suppress(ValueError):
                    obs_id = int(trace["block_id"].rsplit(":", 1)[1])
            if obs_id is None and not trace:
                obs_id = proposal.get("observation_id")
            block = trace.get("block_id") or (
                f"{session}:{event.get('generation')}:{obs_id}" if obs_id is not None else None
            )
            key = (session, joint)
            now = dispatch.get(
                "send_completed_monotonic_ns", dispatch.get("send_monotonic_ns", event["mono_ns"])
            )
            previous = self.joint_previous.get(key)
            measured = observed.get(joint)
            delta = sent - previous[1] if previous else None
            dt = (now - previous[0]) / 1e9 if previous else 0
            measured_delta = (
                measured - previous[2]
                if previous and measured is not None and previous[2] is not None
                else None
            )
            clamped = joint in dispatch.get("clamped", [])
            self.clamps[joint] += int(clamped)
            if delta is not None and abs(delta) > self.jump_max.get(joint, {}).get("abs_delta", -1):
                self.jump_max[joint] = {
                    "abs_delta": abs(delta),
                    "mono_ns": now,
                    "block_id": block,
                    "observation_id": obs_id,
                    "joint": joint,
                }
            source = event.get("groups", {}).get(group, {}).get("action_source")
            trajectory = dispatch.get("trajectory")
            model_target = trace.get("action", {}).get(joint)
            model_delta = sent - model_target if model_target is not None else None
            if source == "policy" and model_delta is not None and dispatch.get("dispatched"):
                self.model_deviations[session][joint].append(abs(model_delta))
            continuity = self.joint_continuity[key].update(
                now,
                block=block,
                generation=trace.get("generation", event.get("generation")),
                source=source if dispatch.get("dispatched") else None,
                period_ns=trace.get("period_ns", self.session_periods.get(session, int(1e9 / 30))),
                values={"model": model_target, "command": None if trajectory else sent, "feedback": measured},
                gap_reset=dispatch.get("smoothing", {}).get("gap_reset", False),
            )
            for metric, value in continuity.items():
                if type(value) in (int, float):
                    self.continuity_metrics[session][f"{joint}.{metric}"].append(abs(value))
                    if continuity["switch_window"]:
                        self.continuity_metrics[session][f"{joint}.switch_window.{metric}"].append(abs(value))
            self.joints.writerow(
                {
                    "mono_ns": now,
                    "session_id": session,
                    "observation_id": obs_id,
                    "joint": joint,
                    "measured": measured,
                    "requested": event.get("requested", {}).get(joint),
                    "sent": sent,
                    "source": source,
                    "block_id": block,
                    "block_index": trace.get("index"),
                    "clamped": clamped,
                    "command_delta": delta,
                    "command_velocity_estimate": delta / dt if dt > 0 and not trajectory else None,
                    "measured_delta": measured_delta,
                    "tracking_error_same_tick": sent - measured
                    if measured is not None and not trajectory
                    else None,
                    "model_target": model_target,
                    "model_to_sent_delta": model_delta,
                    "execution_representation": "trajectory_main_goal" if trajectory else "point",
                    "sent_reference_ns": dispatch.get("sent_reference_ns"),
                    "trajectory_id": trajectory.get("plan_id") if trajectory else None,
                    "sampled_model_target": trace.get("time_sample", {}).get("action", {}).get(joint),
                    "model_sample_ns": trace.get("time_sample", {}).get("sample_ns"),
                    **continuity,
                }
            )
            self.joint_previous[key] = (now, sent, measured)
            if source == "policy" and block:
                group_key = (session, group)
                if self.last_block.get(group_key) != block:
                    self.switches += 1
                    self.switch_file.write(
                        json.dumps(
                            {
                                "mono_ns": now,
                                "group": group,
                                "from": self.last_block.get(group_key),
                                "to": block,
                                "trace": trace,
                                "dispatch": dispatch,
                            }
                        )
                        + "\n"
                    )
                    self.last_block[group_key] = block
                generation = trace.get("generation", event.get("generation"))
                row = self.requests.setdefault(
                    (session, generation, obs_id),
                    {
                        "session_id": session,
                        "generation": generation,
                        "observation_id": obs_id,
                        "observed_ns": trace.get("observed_ns", proposal.get("observation_monotonic_ns")),
                    },
                )
                if row is not None:
                    send_ns = dispatch.get(
                        "send_completed_monotonic_ns", dispatch.get("send_monotonic_ns", now)
                    )
                    row["first_dispatch_ns"] = min(row.get("first_dispatch_ns", send_ns), send_ns)
                    if row.get("observed_ns") is not None:
                        row["observation_to_first_dispatch_ms"] = (
                            row["first_dispatch_ns"] - row["observed_ns"]
                        ) / 1e6
        while len(self.requests) > 10000:
            self.requests.popitem(last=False)
            self.evicted_requests += 1
        for group, item in event.get("dispatch", {}).items():
            for name in ("validation_wait_ms", "publish_write_ms"):
                if isinstance(item.get(name), (int, float)):
                    self.latencies[f"sdk.{group}.{name}"].append(item[name])

    def flush(self):
        self.raw.flush()
        self.joint_file.flush()
        self.switch_file.flush()
        self.ros_joint_file.flush()

    def summary(self):
        def stats(values):
            values = sorted(values)
            return {
                "count": len(values),
                "p50": statistics.median(values),
                "p95": values[min(len(values) - 1, math.ceil(0.95 * len(values)) - 1)],
                "max": values[-1],
            }

        return {
            "events": dict(self.counts),
            "producers": self.producers,
            "sequence_gaps": dict(self.gaps),
            "latency_ms": {name: stats(values) for name, values in self.latencies.items() if values},
            "window_per_metric": 10000,
            "first_dispatch_latency_ms": {
                metric: stats(values)
                for metric in ("observation_to_first_dispatch_ms", "sensor_to_first_dispatch_ms")
                if (
                    values := [
                        self.request_metrics(row).get(metric)
                        for row in self.requests.values()
                        if self.request_metrics(row).get(metric) is not None
                    ]
                )
            },
            "chunk_switches_by_group": self.switches,
            "largest_sent_step_by_joint": self.jump_max,
            "clamp_counts": dict(self.clamps),
            "rtc_fallback_reasons": dict(self.fallbacks),
            "sessions": {
                s: {
                    "events": dict(c),
                    "rtc_reasons": dict(self.session_fallbacks[s]),
                    "validation_reasons": dict(self.validation_reasons[s]),
                    "validation_timeout_scopes": dict(self.validation_timeouts[s]),
                    "rtc_status": self.rtc_status.get(s),
                    "continuity_abs": {
                        name: stats(values) for name, values in self.continuity_metrics[s].items() if values
                    },
                    "rtc_budget": self.rtc_budgets.get(s),
                    "model_to_sent_abs_delta_rad": {
                        joint: stats(values) for joint, values in self.model_deviations[s].items() if values
                    },
                }
                for s, c in self.session_counts.items()
            },
            "evicted_request_joins": self.evicted_requests,
            "coverage": {
                "control": bool(self.counts["control_tick"]),
                "model": bool(self.counts["server_inference"]),
                "rpc": bool(self.counts["rpc_client"]),
                "sensors": bool(self.counts["sensor_receive"]),
            },
            "limitations": [
                "Telemetry and ROS subscriptions can drop samples; counters and sequence gaps are retained.",
                "ROS header clocks are unverified; do not subtract them from monotonic_ns.",
                "CUDA event time overlaps CPU model-call/postprocess time; do not sum these measures.",
                "Dispatch means publish/write returned, not physical target completion. No unique device command ACK is available.",
                "Tracking error compares feedback before dispatch with the target of this tick, not a causally matched actuator response.",
                "Continuity derivatives use successful publication times, reset across holds/gaps, and are not actuator derivative measurements. Switch windows cover three published samples.",
                "Images are not saved. Source frame IDs/stamps, decode and read timing are retained.",
            ],
        }

    @staticmethod
    def request_metrics(row):
        result = {}
        dispatched = row.get("first_dispatch_ns")
        for field, name in (
            ("observed_ns", "observation_to_first_dispatch_ms"),
            ("oldest_sensor_receive_ns", "sensor_to_first_dispatch_ms"),
        ):
            if dispatched is not None and row.get(field) is not None:
                result[name] = (dispatched - row[field]) / 1e6
        client = row.get("rpc_client", {})
        receive = row.get("server_receive", {})
        response = row.get("server_response", {})
        if client.get("serialize_end_ns") is not None and receive.get("mono_ns") is not None:
            result["request_send_to_server_deserialized_ms"] = (
                receive["mono_ns"] - client["serialize_end_ns"]
            ) / 1e6
        if client.get("get_end_ns") is not None and response.get("mono_ns") is not None:
            result["server_response_to_client_return_ms"] = (client["get_end_ns"] - response["mono_ns"]) / 1e6
        return result

    def close(self, out):
        self.flush()
        with (out / "request_timing.jsonl").open("w") as stream:
            for key, row in self.requests.items():
                stream.write(json.dumps({"key": key, **row, **self.request_metrics(row)}) + "\n")
        flat_rows = []
        for row in self.requests.values():
            flat = {key: value for key, value in row.items() if not isinstance(value, dict)}
            flat.update(self.request_metrics(row))
            for stage, value in row.items():
                if isinstance(value, dict):
                    flat.update({f"{stage}.{k}": v for k, v in value.get("timing_ms", {}).items()})
            flat_rows.append(flat)
        columns = sorted({key for row in flat_rows for key in row})
        with (out / "request_timing.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(flat_rows)
        for stream in (
            self.raw,
            self.joint_file,
            self.switch_file,
            self.ros_joint_file,
            self.trajectory_file,
        ):
            stream.close()


def run(args):
    profile, station, station_cfg, preset = read_profile(args.profile, args.station)
    out = args.output_dir.expanduser().resolve() / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    start_wall = time.time_ns()
    topics = requested_topics(preset, args.topic)
    manifest = {
        "schema": 1,
        "state": "starting",
        "start_wall_ns": start_wall,
        "start_monotonic_ns": time.monotonic_ns(),
        "station": str(station),
        "station_config": station_cfg,
        "profile": profile,
        "preset": preset,
        "requested_topics": topics,
        "python": os.sys.executable,
        "platform": platform.platform(),
        "clock": {
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "monotonic": time.get_clock_info("monotonic").implementation,
        },
        "options": vars(args),
        "git": command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "-C", str(ROOT), "status", "--short"]),
        "scope": "Read-only subscriptions and local diagnostics; does not start/reset/stop policy or hardware",
    }
    source_paths = [
        ROOT / "src/linker_lerobot/diagnostics.py",
        ROOT / "src/linker_lerobot/continuity.py",
        ROOT / "src/linker_lerobot/trajectory.py",
        ROOT / "src/linker_lerobot/trajectory_validation_report.py",
        ROOT / "src/linker_lerobot/ros2/latest_transform.py",
        ROOT / "src/linker_lerobot/robots/arm/trajectory_transport.py",
        ROOT / "src/linker_lerobot/recording/execution.py",
        ROOT / "src/linker_lerobot/recording/jerk.py",
        ROOT / "src/linker_lerobot/robots/policy_targets.py",
        Path(__file__),
        ROOT / "src/linker_lerobot/recording/policy.py",
        ROOT / "src/linker_lerobot/recording/session.py",
        ROOT / "src/linker_lerobot/recording/rtc.py",
        ROOT / "src/lerobot/policies/rtc/modeling_rtc.py",
        ROOT / "src/lerobot/async_inference/policy_server.py",
        ROOT / "src/linker_lerobot/ros2/context.py",
    ]
    manifest["source_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths
    }
    manifest["actual_ros_domain"] = os.environ.get("ROS_DOMAIN_ID", "0")
    write_json(out / "manifest.json", manifest)
    analysis = Analysis(out)
    archives = Archives(out, args.profile, profile, station, start_wall)
    ros = None
    resources = queue.Queue(maxsize=16)
    resource_stop = threading.Event()

    def sample_resources():
        previous = None
        while not resource_stop.is_set():
            try:
                sample = system_sample(discover_processes())
                cpu_percent(sample, previous)
                previous = sample
                resources.put_nowait(sample)
            except queue.Full:
                pass
            except Exception as exc:
                with suppress(queue.Full):
                    resources.put_nowait({"kind": "resource_error", "error": str(exc)})
            resource_stop.wait(args.resource_period)

    resource_thread = threading.Thread(target=sample_resources, name="diagnostics-resources", daemon=True)
    reason = "operator_stop"
    try:
        with SocketReceiver() as receiver:
            # Network graph is observed only after the recorder is explicitly started.
            if not args.no_ros:
                ros = RosObserver(topics)
            resource_thread.start()
            archives.refresh()
            manifest["state"] = "recording"
            write_json(out / "manifest.json", manifest)
            print(f"只读诊断已就绪：{out}\n现在可在另一个终端手动启动推理；Ctrl+C 只停止记录。", flush=True)
            next_health = 0.0
            while True:
                for event in receiver.drain():
                    analysis.consume(event)
                if ros:
                    for event in ros.drain():
                        analysis.consume(event)
                while not resources.empty():
                    analysis.consume(resources.get_nowait())
                now = time.monotonic()
                if args.duration and now - started >= args.duration:
                    reason = "duration"
                    break
                if now >= next_health:
                    analysis.flush()
                    free = shutil.disk_usage(out).free
                    total_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
                    if free < args.min_free_mib * 1024**2 or total_bytes > args.max_size_mib * 1024**2:
                        reason = "storage_limit"
                        break
                    if ros:
                        manifest["ros_graph"] = ros.discover()
                    archives.refresh()
                    summary = analysis.summary()
                    if ros:
                        summary["ros"] = {
                            "counts": dict(ros.counts),
                            "dropped": ros.dropped,
                            "errors": dict(ros.errors),
                        }
                    print(
                        f"记录 {now - started:.0f}s | ticks={analysis.counts['control_tick']} "
                        f"predictions={analysis.counts['prediction']} | 链路覆盖={summary['coverage']}",
                        flush=True,
                    )
                    write_json(out / "summary.json", summary)
                    write_json(out / "manifest.json", manifest)
                    next_health = now + 5
                time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    except BaseException as exc:
        reason = "error"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        resource_stop.set()
        if resource_thread.is_alive():
            resource_thread.join(timeout=5)
        if ros:
            ros.close()
            for event in ros.drain():
                analysis.consume(event)
            manifest["ros"] = {
                "counts": dict(ros.counts),
                "dropped": ros.dropped,
                "errors": ros.errors,
                "missing_topics": sorted(set(topics) - set(ros.counts)),
            }
        while not resources.empty():
            analysis.consume(resources.get_nowait())
        analysis.close(out)
        archives.refresh()
        manifest.update(
            state="stopped",
            stop_reason=reason,
            end_wall_ns=time.time_ns(),
            duration_s=time.monotonic() - started,
        )
        write_json(out / "summary.json", analysis.summary())
        write_json(out / "manifest.json", manifest)
        print(f"记录已结束：{out}；推理和硬件进程保持原状态。", flush=True)
    return out


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
