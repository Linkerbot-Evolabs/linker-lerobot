#!/usr/bin/env python3
"""mcap_recorder.py — 自实现 ROS2 MCAP 录制节点 (in-process, 参考 rosbag2 Recorder 机制)

用法:
  python3 mcap_recorder.py                              # 录全部, 立即开写 (一个 clip)
  python3 mcap_recorder.py --auto-start false           # 空格/start_write 开始每个 clip
  python3 mcap_recorder.py --name test --split 30
  python3 mcap_recorder.py --duration 60
  python3 mcap_recorder.py --dry-run

sub task (参考 LeRobot 逐帧 task_index/sub_task_index 习惯, 只能顺序前进, 不支持回退):
  python3 mcap_recorder.py --sub-tasks subtasks.json            # 列表模式, 键盘 n 前进
  python3 mcap_recorder.py                                      # 不给 --sub-tasks: 自由文本模式, 键盘 t 输入
  python3 mcap_recorder.py --sub-tasks subtasks.json --task-loop  # 按任务循环录制 (见下)

  --sub-tasks JSON 格式: {"subtasks": [{"description": "移动到水瓶上方"}, {"description": "抓取水瓶"}]}
  当前 sub task 以 --sub-task-topic (默认 /data/sub_task) 按 --sub-task-rate (默认 30Hz) 持续发布,
  payload 为 JSON 字符串 {"sub_task_index": int, "sub_task": str, "stamp_ns": int}; discovery 会像
    其它 topic 一样自动把它录进 mcap。"next" 信号 (键盘 n / 外部 ~/sub_task_cmd "next" / Pico 左手柄
    摇杆按下上升沿 / 右踏板按下, 见下) 驱动列表模式前进一步; 自由文本模式下键盘 t 或 ~/sub_task_cmd
  任意文本直接设为新 sub task。切换时用 tools/local_tts 语音播报当前 sub task (--tts-url 默认
  http://127.0.0.1:8090, --no-voice 关闭)。

  三键踏板右踏板按下驱动 next: 订阅独立节点 pedal_hardware (pedal_driver_node) 发布的 pedal/state
  (sensor_msgs/msg/Joy, --pedal-topic 默认 pedal/state), 取 buttons[2] (右踏板) 上升沿触发一次 next,
  与 Pico 走的是同一条 "订阅其它节点发布的状态话题" 路径, 不再直接抓取 evdev 设备; 左/中两个按键
  (buttons[0]/[1]) 随消息一起被录进 mcap, 暂不接管任何动作 (--no-pedal 关闭)。

  --task-loop (需配合 --sub-tasks): 按任务循环录制, 忽略 --auto-start (启动时不开始录制)。
  "next" 信号语义变为 episode 状态机: 未录制时开始一个新 clip 并把 sub task 归零; 录制中且未到
  最后一个 sub task 时前进一步; 录制中且已在最后一个 sub task 时结束并落盘当前 clip (一个 episode
    完成); 如此循环, 每个 episode 对应一个 .mcap 文件。Pico 左手柄摇杆按下（axis_click）是这一
    信号的默认接入方 (--pico-topic 默认 pico/state, roboteleop_msgs/msg/PicoState, 上升沿触发一次
    next; --no-pico 关闭, 仅保留键盘/topic 驱动)。

  每个 clip 落盘 (stop_write / --task-loop 结束一个 episode) 时, 除了 mcap 本身录进的
  /data/sub_task 帧数据, 还会在 mcap/ 目录下写一份同名 <stem>.json sidecar, 内容是这个 clip
  覆盖到的 sub task 定义 (列表模式为完整预定义列表, 自由文本模式为该 clip 实际出现过的 sub task
  及其下标), 方便离线只看这一个文件就知道 clip 包含哪些任务, 不必解析 mcap。
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

import rclpy
import yaml
from mcap.writer import CompressionType
from mcap_ros2.writer import Writer as McapRos2Writer
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import serialize_message
from rosidl_adapter.parser import parse_message_string
from rosidl_runtime_py import get_interface_path
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import String
from std_srvs.srv import Trigger

try:
    from . import tts_client
    from .recording_output import generate_output_dir
    from .subtask_state import write_state as write_subtask_state
except ImportError:  # Direct script execution adds this directory to sys.path.
    import tts_client
    from recording_output import generate_output_dir
    from subtask_state import write_state as write_subtask_state

# ── 默认配置 (与旧 mcap_recorder.sh 一致) ────────────────────────────────────
# linker_lerobot port: the recorder ships its own default rosbag2/MCAP storage config.
TOP_DIR = Path(os.environ.get("LINKER_REPO_ROOT", Path.cwd()))
DEFAULT_CONFIG_FILE = Path(__file__).resolve().with_name("record_config.yaml")
DEFAULT_EXCLUDE_REGEX = r".*/(image_raw|image_unaligned|image_rect_raw|compressed|streaming|rgbd|rosout|parameter_events|write_split)$"
DEFAULT_SPLIT_SEC = 0
DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024  # 4MiB
# linker_lerobot port: the robot-id side recorder is optional; point LINKER_UNIQUE_ID_SCRIPT at it to enable.
UNIQUE_ID_SCRIPT = Path(os.environ.get("LINKER_UNIQUE_ID_SCRIPT", "/nonexistent/robot_id_generation.py"))

# 订阅 QoS: permissive, 兼容所有 publisher (BEST_EFFORT 订阅者与 RELIABLE/BEST_EFFORT
# publisher 都兼容; RELIABLE 订阅者 + BEST_EFFORT publisher 不兼容会收不到传感器 topic)。
# 已知 tradeoff: TRANSIENT_LOCAL latched topic (如 /robot_description) 初始值可能丢。
SUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
    history=HistoryPolicy.KEEP_LAST,
    depth=100,
)

_COMPRESSION_MAP = {
    "zstd": CompressionType.ZSTD,
    "lz4": CompressionType.LZ4,
    "none": CompressionType.NONE,
}


def parse_mcap_config(config_path):
    """解析 rosbag2 record_config.yaml → (chunk_size, compression, enable_crcs)。失败用默认。"""
    chunk_size = DEFAULT_CHUNK_SIZE
    compression = CompressionType.ZSTD
    enable_crcs = True
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
        if isinstance(cfg.get("chunkSize"), (int, float)) and cfg["chunkSize"] > 0:
            chunk_size = int(cfg["chunkSize"])
        comp = str(cfg.get("compression", "")).lower()
        if comp in _COMPRESSION_MAP:
            compression = _COMPRESSION_MAP[comp]
        if "noChunkCRC" in cfg:
            enable_crcs = not bool(cfg["noChunkCRC"])
    except Exception:
        pass
    return chunk_size, compression, enable_crcs


def get_ros2_msgdef(type_str):
    """返回 (datatype, msgdef_text): 含嵌套类型的完整 ROS2 .msg 定义 (rosbag2 MSG: 格式)。

    datatype = type_str (如 'sensor_msgs/msg/JointState', 带 /msg/)。
    msgdef_text: 主类型在前 (无 MSG: 头), 嵌套类型用 '===...\\nMSG: <pkg>/<Type>'
    (MSG 头用字段引用形式, 不带 /msg/, 与 .msg 引用一致, Foxglove 按此匹配)。
    """
    visited = set()
    sections = []  # [(field_ref_or_None, content)]; 第一项是主类型 (None, 无 MSG 头)

    def _split_field_type(field_type_str):
        t = field_type_str
        i = t.find("[")
        if i >= 0:
            t = t[:i]
        if "/" not in t:
            return None, None
        return t.replace("/", "/msg/", 1), t  # (interface path, field ref)

    def recurse(interface, field_ref):
        if interface in visited:
            return
        visited.add(interface)
        try:
            path = get_interface_path(interface)
        except Exception:
            return
        with open(path) as f:
            content = f.read()
        sections.append((field_ref, content))
        parts = interface.split("/")
        pkg, msg = parts[0], parts[-1]
        try:
            spec = parse_message_string(pkg_name=pkg, msg_name=msg, message_string=content)
        except Exception:
            return
        for field in spec.fields:
            ni, nf = _split_field_type(str(field.type))
            if ni:
                recurse(ni, nf)

    recurse(type_str, None)
    if not sections:
        raise RuntimeError(f"cannot get msgdef for {type_str}")
    out = [sections[0][1].rstrip()]
    for field_ref, c in sections[1:]:
        out.append("=" * 80)
        out.append(f"MSG: {field_ref}")
        out.append(c.rstrip())
    return type_str, "\n".join(out)


def start_unique_id_recorder(output_dir):
    if not UNIQUE_ID_SCRIPT.exists():
        return None
    config_path = Path(output_dir) / "device_id_config.txt"
    try:
        return subprocess.Popen(
            [sys.executable, str(UNIQUE_ID_SCRIPT), "--config", str(config_path), "--wait"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
    except Exception as e:
        print(f"[warn] Failed to start unique ID recorder: {e}")
        return None


def wait_for_keypress():
    print("Press any key to start recording...")
    try:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except (ImportError, AttributeError, ValueError):
        input("Press Enter to start recording...")
    print("Starting recording...")


def load_sub_tasks(path):
    """读取 --sub-tasks JSON, 返回 description 字符串列表 (列表模式)。"""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    return [str(item["description"]) for item in cfg["subtasks"]]


# ── 录制节点 ──────────────────────────────────────────────────────────────────
class McapRecorderNode(Node):
    def __init__(self, args):
        super().__init__("mcap_recorder")
        self.args = args

        # 输出路径
        if args.output:
            self.root_dir = Path(args.output)
            if args.name:
                self.get_logger().warning("--name ignored because --output is set")
        else:
            self.root_dir = Path(generate_output_dir(name_suffix=args.name or None))
        self.mcap_dir = self.root_dir / "mcap"
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.mcap_dir.mkdir(parents=True, exist_ok=True)
        self.get_logger().info(f"Recording root: {self.root_dir}")

        # topic 过滤
        self.explicit_topics = list(args.topics) if args.topics else None
        self.exclude_re = re.compile(args.exclude) if args.exclude else None
        # service: 记录 service 名字, 主动尝试订阅其 _service_event topic
        self.record_services = list(args.services) if args.services else None
        self.record_all_services = bool(args.all_services)

        # writer 状态 (pause/resume: writing 标志; discovery 与 writing 独立)
        self.writer = None  # mcap_ros2.writer.Writer or None
        self.write_failure = None
        self.writing = False
        self._current_stem = None  # 当前 clip 的文件名 stem, 供落盘 sub task sidecar 复用
        self.topic_schemas = {}  # topic_name -> Schema (已注册进当前 writer)
        self._channel_ids = {}  # topic_name -> channel_id (底层 mcap writer)
        self.subscribers = {}  # topic_name -> Subscription
        self.topic_types = {}  # topic_name -> type_str
        self.msg_class_cache = {}  # type_str -> msg class
        self.msgdef_cache = {}  # type_str -> (datatype, msgdef_text) or None
        self._no_msgdef_warned = set()
        self.split_sec = int(args.split) if args.split and args.split > 0 else 0
        self._used_stems = {}  # "YYYYMMDD_HHMMSS" -> 已用次数 (同秒 clip 冲突)
        self._lock = threading.RLock()
        self._split_timer = None
        self._duration_timer = None
        self._chunk_size, self._compression, self._enable_crcs = parse_mcap_config(args.config)

        # 服务: ~/start_write, ~/stop_write → /mcap_recorder/*
        self.create_service(Trigger, "~/start_write", self._on_start_write)
        self.create_service(Trigger, "~/stop_write", self._on_stop_write)

        # sub task: 列表模式 (--sub-tasks) 或自由文本模式, 按固定频率发布, 供 discovery 自动录入 mcap
        self._sub_task_lock = threading.Lock()
        self._sub_task_list = load_sub_tasks(args.sub_tasks) if args.sub_tasks else None
        self._sub_task_index = 0
        self._sub_task_text = self._sub_task_list[0] if self._sub_task_list else ""
        self._sub_task_free_index = {}  # 自由文本模式: text -> 分配的下标 (同 mcap_to_lerobot task_index 习惯)
        if self._sub_task_text:
            self._sub_task_free_index[self._sub_task_text] = 0
        self._voice_enabled = not args.no_voice
        self._tts_url = args.tts_url
        self._task_loop = bool(args.task_loop)
        self._sub_task_pub = self.create_publisher(String, args.sub_task_topic, 10)
        self._sub_task_state_path = args.sub_task_state
        self._write_live_sub_task_state()
        self.create_subscription(String, "~/sub_task_cmd", self._on_sub_task_cmd, 10)
        self.create_timer(1.0 / args.sub_task_rate, self._publish_sub_task)
        if self._sub_task_text and not self._task_loop:
            self._announce_sub_task(self._sub_task_text)

        # Pico 左手柄摇杆按下驱动 sub task 前进（需列表模式；消息包不可用时降级）
        self._pico_axis_click_active = False
        if self._sub_task_list is not None and not args.no_pico:
            self._setup_pico_subscription(args.pico_topic)

        # 右踏板按下驱动 sub task 前进（需列表模式；订阅 pedal_hardware 节点发布的 pedal/state）
        self._pedal_right_active = False
        if self._sub_task_list is not None and not args.no_pedal:
            self._setup_pedal_subscription(args.pedal_topic)

        # discovery 定时器: 周期订阅新 topic (无论是否在写, discovery 持续)
        self._discovery_timer = self.create_timer(1.0, self._discover_topics)
        # service 发现定时器: 周期尝试订阅 _service_event topic
        self._svc_timer = self.create_timer(2.0, self._discover_services)

        self._id_proc = start_unique_id_recorder(str(self.root_dir))

        # 立即 discovery 一轮
        self._discover_topics()
        self._discover_services()

        self.get_logger().info(
            "Recorder node ready (discovery running). "
            "Call /mcap_recorder/start_write (or space) to begin a clip."
        )

    # ── topic discovery + 订阅 ─────────────────────────────────────────────────
    def _get_msg_class(self, type_str):
        if type_str not in self.msg_class_cache:
            self.msg_class_cache[type_str] = get_message(type_str)
        return self.msg_class_cache[type_str]

    def _get_msgdef(self, type_str):
        if type_str not in self.msgdef_cache:
            try:
                self.msgdef_cache[type_str] = get_ros2_msgdef(type_str)
            except Exception:
                self.msgdef_cache[type_str] = None
        return self.msgdef_cache[type_str]

    def _should_record_topic(self, name, types):
        """Allow embedding applications to narrow automatic topic discovery."""
        if self.explicit_topics is not None and name not in self.explicit_topics:
            return False
        if self.exclude_re and self.exclude_re.match(name):
            return False
        return bool(types)

    def _subscription_qos(self, name, type_str):
        """Allow embedding applications to match image publishers' reliability."""
        return SUB_QOS

    def _discover_topics(self):
        """周期发现 topic 并订阅; writer 已开时同步注册 schema。"""
        try:
            discovered = self.get_topic_names_and_types()
        except Exception as e:
            self.get_logger().warning(f"get_topic_names_and_types failed: {e}")
            return
        for name, types in discovered:
            if name in self.subscribers:
                continue
            if not self._should_record_topic(name, types):
                continue
            type_str = types[0]
            try:
                msg_cls = self._get_msg_class(type_str)
            except Exception as e:
                self.get_logger().warning(f"Cannot import {type_str} for {name}: {e}; skipping")
                continue

            def _cb(msg, _name=name):
                self._msg_cb(_name, msg)

            try:
                sub = self.create_subscription(msg_cls, name, _cb, self._subscription_qos(name, type_str))
            except Exception as e:
                self.get_logger().warning(f"subscribe {name} failed: {e}")
                continue
            self.subscribers[name] = sub
            self.topic_types[name] = type_str
            self.get_logger().info(f"Subscribed: {name} [{type_str}]")
            # writer 已开: 同步注册 schema 进当前 writer
            with self._lock:
                if self.writer is not None and name not in self.topic_schemas:
                    self._register_schema(self.writer, name, type_str)

    def _discover_services(self):
        """周期发现 service, 主动订阅其 /<svc>/_service_event topic (若 introspection 已开)。"""
        if not (self.record_all_services or self.record_services):
            return
        try:
            services = self.get_service_names_and_types()
        except Exception:
            return
        for svc_name, _types in services:
            if self.record_services is not None and svc_name not in self.record_services:
                continue
            ev_topic = f"{svc_name}/_service_event"
            if ev_topic in self.subscribers:
                continue
            # _service_event topic 只在服务端开了 introspection 时才存在;
            # 这里尝试订阅 (若不存在, create_subscription 仍会建订阅但收不到消息, 无害)
            ev_types = []
            try:
                ev_types = [t for t in self.get_topic_names_and_types() if t[0] == ev_topic]
            except Exception:
                pass
            if not ev_types:
                continue  # introspection 没开, 没有 event topic
            type_str = ev_types[0][1][0]
            try:
                msg_cls = self._get_msg_class(type_str)
            except Exception as e:
                self.get_logger().warning(f"cannot import {type_str} for {ev_topic}: {e}")
                continue

            def _cb(msg, _name=ev_topic):
                self._msg_cb(_name, msg)

            try:
                sub = self.create_subscription(msg_cls, ev_topic, _cb, SUB_QOS)
            except Exception as e:
                self.get_logger().warning(f"subscribe {ev_topic} failed: {e}")
                continue
            self.subscribers[ev_topic] = sub
            self.topic_types[ev_topic] = type_str
            self.get_logger().info(f"Subscribed service event: {ev_topic} [{type_str}]")
            with self._lock:
                if self.writer is not None and ev_topic not in self.topic_schemas:
                    self._register_schema(self.writer, ev_topic, type_str)

    def _register_schema(self, writer, name, type_str):
        """在指定 writer 里注册 topic 的 ROS2 msg schema (已持锁或单线程调用)。"""
        msgdef = self._get_msgdef(type_str)
        if msgdef is None:
            if name not in self._no_msgdef_warned:
                self._no_msgdef_warned.add(name)
                self.get_logger().warning(f"no msgdef for {type_str} ({name}); skipping in bag")
            return
        datatype, msgdef_text = msgdef
        try:
            self.topic_schemas[name] = writer.register_msgdef(datatype, msgdef_text)
        except Exception as e:
            self.get_logger().warning(f"register_msgdef {name} [{type_str}] failed: {e}")

    # ── 消息回调 (pause/resume: writing 标志) ───────────────────────────────────
    def _ensure_channel(self, topic_name, schema):
        """确保 topic 在底层 mcap writer 中已注册 channel, 返回 channel_id。"""
        if topic_name in self._channel_ids:
            return self._channel_ids[topic_name]
        channel_id = self.writer._writer.register_channel(
            topic=topic_name,
            message_encoding="cdr",
            schema_id=schema.id,
        )
        self._channel_ids[topic_name] = channel_id
        return channel_id

    def _msg_cb(self, topic_name, msg, times=None):
        with self._lock:
            if not self.writing or self.writer is None:
                return  # paused (discovery 仍在跑, 但不写)
            schema = self.topic_schemas.get(topic_name)
            if schema is None:
                return
            log_time, publish_time = times if times is not None else self._msg_times(msg)
            try:
                # 绕过 mcap_ros2 动态序列化器 (不支持 numpy.ndarray / 二进制 string),
                # 直接用 rclpy 原生 CDR 序列化
                data = serialize_message(msg)
                channel_id = self._ensure_channel(topic_name, schema)
                self.writer._writer.add_message(
                    channel_id=channel_id,
                    log_time=log_time,
                    publish_time=publish_time,
                    sequence=0,
                    data=data,
                )
            except Exception as e:
                self.write_failure = e
                self.get_logger().error(f"write {topic_name} failed: {e}")

    def _msg_times(self, msg):
        log_time = self.get_clock().now().nanoseconds
        try:
            stamp = msg.header.stamp
            if stamp.sec != 0 or stamp.nanosec != 0:
                return log_time, int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        except AttributeError:
            pass
        return log_time, log_time

    def is_writing(self):
        """当前是否在录 (用于键盘提示)。"""
        with self._lock:
            return bool(self.writing and self.writer is not None)

    # ── writer 生命周期 (clip: 每次 start_write 一个新 writer/文件) ──────────────
    def _gen_stem(self):
        base = datetime.now().strftime("%Y%m%d_%H%M%S")
        n = self._used_stems.get(base, 0)
        self._used_stems[base] = n + 1
        return f"{base}{'' if n == 0 else f'_{n}'}"

    def _open_writer(self):
        """开一个新 mcap_ros2.writer, 直接写扁平 mcap/<stem>.mcap。调用方持锁。"""
        stem = self._gen_stem()
        file_path = self.mcap_dir / f"{stem}.mcap"
        writer = McapRos2Writer(
            output=str(file_path),
            chunk_size=self._chunk_size,
            compression=self._compression,
            enable_crcs=self._enable_crcs,
        )
        # 注册所有已订阅 topic 的 schema
        self.topic_schemas = {}
        self._channel_ids = {}
        for tname, ttype in self.topic_types.items():
            self._register_schema(writer, tname, ttype)
        self.writer = writer
        self.writing = True
        self._current_stem = stem
        self.get_logger().info(f"Writer opened (clip): {file_path}")
        if self.split_sec > 0 and self._split_timer is None:
            self._split_timer = self.create_timer(float(self.split_sec), self._split_tick)

    def _close_writer(self):
        """finish 当前 writer (finalize 文件)。调用方持锁。"""
        if self._split_timer is not None:
            self._split_timer.cancel()
            self._split_timer = None
        writer = self.writer
        stem = self._current_stem
        self.writer = None
        self.writing = False
        self._current_stem = None
        self.topic_schemas = {}
        self._channel_ids = {}
        if writer is not None:
            try:
                writer.finish()
                self.get_logger().info("Writer closed (clip finalized)")
            except Exception as e:
                self.write_failure = e
                self.get_logger().error(f"writer finish error: {e}")
            if stem is not None:
                self._write_sub_task_sidecar(stem)

    def _split_tick(self):
        with self._lock:
            if not self.writing:
                return
            self.get_logger().info("Split timer fired; rotating file")
            self._close_writer()
            try:
                self._open_writer()
            except Exception as e:
                self.get_logger().error(f"open new writer after split failed: {e}")
                self.writing = False

    # ── 写入控制 (服务回调和键盘共用) ─────────────────────────────────────────
    def start_writing(self):
        """开始一个新 clip: 开新 writer (新文件)。"""
        with self._lock:
            if self.writing and self.writer is not None:
                return True, "already writing"
            try:
                self._open_writer()
                return True, f"started clip {self.mcap_dir}"
            except Exception as e:
                return False, str(e)

    def stop_writing(self):
        """停止当前 clip: finish writer (finalize 文件)。"""
        with self._lock:
            if not self.writing or self.writer is None:
                return True, "not writing"
            try:
                self._close_writer()
                return True, "stopped clip (finalized)"
            except Exception as e:
                return False, str(e)

    def toggle_writing(self):
        """空格键: 正在录→停 (finalize), 没录→开始新 clip。"""
        if self.is_writing():
            self.stop_writing()
        else:
            self.start_writing()

    # ── sub task (列表模式仅支持顺序前进 n/next/Pico 摇杆按下，自由文本模式 t，均可经 ~/sub_task_cmd 外部驱动) ─
    def _announce_sub_task(self, text):
        if self._voice_enabled and text:
            tts_client.announce_async(text, self._tts_url, on_error=self.get_logger().warning)

    def _write_live_sub_task_state(self):
        if not self._sub_task_state_path or not self._sub_task_text:
            return
        try:
            write_subtask_state(
                self._sub_task_state_path,
                self._sub_task_index,
                self._sub_task_text,
                self.get_clock().now().nanoseconds,
            )
        except OSError as exc:
            self.get_logger().warning(f"failed to write live sub task state: {exc}")

    def _write_sub_task_sidecar(self, stem):
        """clip 落盘后, 把该 clip 覆盖到的 sub task 定义写成同名 <stem>.json, 与 mcap 文件同目录。

        列表模式: 写完整预定义列表 (与 --sub-tasks 输入 schema 一致); 自由文本模式: 写这次 clip 期间
        实际出现过的 sub task 及其下标 (只有落盘时才能确定, 无法提前预知)。均为空则不写。
        """
        if self._sub_task_list is not None:
            subtasks = [{"description": t} for t in self._sub_task_list]
        else:
            with self._sub_task_lock:
                ordered = sorted(self._sub_task_free_index.items(), key=lambda kv: kv[1])
            subtasks = [{"description": text} for text, _ in ordered]
        if not subtasks:
            return
        sidecar_path = self.mcap_dir / f"{stem}.json"
        try:
            sidecar_path.write_text(
                json.dumps({"subtasks": subtasks}, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.get_logger().info(f"sub task sidecar written: {sidecar_path}")
        except OSError as e:
            self.get_logger().warning(f"failed to write sub task sidecar {sidecar_path}: {e}")

    def _setup_pico_subscription(self, topic):
        """订阅 WBC Pico 左手柄状态，摇杆按下上升沿触发一次 trigger_next()。"""
        try:
            from roboteleop_msgs.msg import PicoState
        except ImportError as e:
            self.get_logger().warning(f"pico axis click disabled, cannot import PicoState: {e}")
            return

        def _on_pico_state(msg):
            self._on_pico_axis_click(msg.left_controller.axis_click)

        self.create_subscription(PicoState, topic, _on_pico_state, SUB_QOS)
        self.get_logger().info(f"pico left axis click -> sub task next enabled on {topic}")

    def _on_pico_axis_click(self, axis_click):
        pressed = bool(axis_click)
        with self._sub_task_lock:
            was_active = self._pico_axis_click_active
            self._pico_axis_click_active = pressed
        if pressed and not was_active:
            self.trigger_next()

    def _setup_pedal_subscription(self, topic):
        """订阅 pedal_hardware 节点发布的三键脚踏板状态，右踏板按下上升沿触发一次 trigger_next()。

        左/中两个按键 (buttons[0]/[1]) 随消息一起被录进 mcap，本方法不接管任何动作。
        """
        try:
            from sensor_msgs.msg import Joy
        except ImportError as e:
            self.get_logger().warning(f"pedal right key disabled, cannot import Joy: {e}")
            return

        def _on_pedal_state(msg):
            self._on_pedal_right(msg.buttons[2] if len(msg.buttons) > 2 else 0)

        self.create_subscription(Joy, topic, _on_pedal_state, SUB_QOS)
        self.get_logger().info(f"pedal right key -> sub task next enabled on {topic}")

    def _on_pedal_right(self, button_value):
        pressed = bool(button_value)
        with self._sub_task_lock:
            was_active = self._pedal_right_active
            self._pedal_right_active = pressed
        if pressed and not was_active:
            self.trigger_next()

    def trigger_next(self):
        """统一的 "下一步" 信号入口（键盘 n / 外部 ~/sub_task_cmd "next" / Pico 摇杆按下上升沿 /
        右踏板按下）。

        自由文本模式无操作 (用 set_sub_task_text/键盘 t 代替)。列表模式下, 非 --task-loop 时单纯前进
        一步 (已在最后一个则不动); --task-loop 时走 episode 状态机, 见 _task_loop_next()。
        """
        if self._sub_task_list is None:
            return
        if self._task_loop:
            self._task_loop_next()
        else:
            self.advance_sub_task()

    def _task_loop_next(self):
        """--task-loop 状态机: 未录制→开始新 episode (clip + sub task 归零); 录制中未到最后一个→前进
        一步; 录制中已在最后一个→结束并落盘当前 clip (一个 episode 完成)。"""
        if not self.is_writing():
            self.start_writing()
            with self._sub_task_lock:
                self._sub_task_index = 0
                self._sub_task_text = self._sub_task_list[0]
                text = self._sub_task_text
            self.get_logger().info(f"episode started, sub task -> [0] {text}")
            self._write_live_sub_task_state()
            self._announce_sub_task(text)
            return
        with self._sub_task_lock:
            is_last = self._sub_task_index >= len(self._sub_task_list) - 1
        if is_last:
            self.get_logger().info("last sub task done, finalizing episode clip")
            self.stop_writing()
        else:
            self.advance_sub_task()

    def advance_sub_task(self):
        """列表模式: 前进一步 (已在最后一个则提示需要停止/退出, 不支持回退)。自由文本模式下无操作。"""
        with self._sub_task_lock:
            if not self._sub_task_list:
                return
            is_last = self._sub_task_index >= len(self._sub_task_list) - 1
            if not is_last:
                self._sub_task_index += 1
                self._sub_task_text = self._sub_task_list[self._sub_task_index]
            index, text = self._sub_task_index, self._sub_task_text
        if is_last:
            self.get_logger().info(
                f"already at last sub task [{index}] {text}; stop recording (SPACE) or quit (q)"
            )
            return
        self.get_logger().info(f"sub task -> [{index}] {text}")
        self._write_live_sub_task_state()
        self._announce_sub_task(text)

    def set_sub_task_text(self, text):
        """自由文本模式: 设置新的 sub task 文本 (同文本复用已分配下标)。"""
        text = text.strip()
        if not text:
            return
        with self._sub_task_lock:
            if text not in self._sub_task_free_index:
                self._sub_task_free_index[text] = len(self._sub_task_free_index)
            self._sub_task_index = self._sub_task_free_index[text]
            self._sub_task_text = text
        self.get_logger().info(f"sub task -> [{self._sub_task_index}] {text}")
        self._write_live_sub_task_state()
        self._announce_sub_task(text)

    def sub_task_prompt(self):
        with self._sub_task_lock:
            base = f"[{self._sub_task_index}] {self._sub_task_text}"
        return f"{base} (task-loop)" if self._task_loop else base

    def has_sub_task_list(self):
        return self._sub_task_list is not None

    def _on_sub_task_cmd(self, msg):
        cmd = msg.data.strip()
        if not cmd:
            return
        if self._sub_task_list is not None:
            if cmd == "next":
                self.trigger_next()
            else:
                self.get_logger().warning(f"unknown sub_task_cmd in list mode: {cmd}")
        else:
            self.set_sub_task_text(cmd)

    def _publish_sub_task(self):
        with self._sub_task_lock:
            index = self._sub_task_index
            text = self._sub_task_text
        payload = {
            "sub_task_index": index,
            "sub_task": text,
            "stamp_ns": self.get_clock().now().nanoseconds,
        }
        self._sub_task_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    # ── 服务回调 ───────────────────────────────────────────────────────────────
    def _on_start_write(self, request, response):
        ok, msg = self.start_writing()
        response.success = ok
        response.message = msg
        return response

    def _on_stop_write(self, request, response):
        ok, msg = self.stop_writing()
        response.success = ok
        response.message = msg
        return response

    # ── duration ────────────────────────────────────────────────────────────────
    def on_duration_elapsed(self):
        self.get_logger().info(f"Duration reached ({self.args.duration}s), stopping...")
        self.stop_writing()
        rclpy.shutdown()

    # ── 关闭 ───────────────────────────────────────────────────────────────────
    def shutdown(self):
        with self._lock:
            self._close_writer()
        if self._id_proc is not None and self._id_proc.poll() is None:
            try:
                self._id_proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="ROS2 MCAP 录制 (自实现 in-process, 扁平 .mcap, clip 模式, discovery 前置)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("-p", "--press", action="store_true", help="按键后再开始录制")
    parser.add_argument("--name", default="", help="在自动目录名后追加语义标签")
    parser.add_argument("-o", "--output", default=None, help="完整覆盖输出目录 (设置后 --name 被忽略)")
    parser.add_argument(
        "-t", "--topics", nargs="+", default=None, help="指定 topic 列表 (省略则录全部并排除图像)"
    )
    parser.add_argument(
        "--services",
        nargs="+",
        default=None,
        help="指定 service, 订阅其 _service_event topic (需服务端开 introspection)",
    )
    parser.add_argument(
        "--all-services",
        action="store_true",
        help="对所有发现的 service 订阅其 _service_event topic",
    )
    parser.add_argument(
        "--split",
        type=int,
        default=DEFAULT_SPLIT_SEC,
        help=f"分片时长秒 (默认 {DEFAULT_SPLIT_SEC}, 0=不分片)",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=0,
        help="总录制时长秒, 到时自动停止 (默认 无限, 仅 auto-start 时生效)",
    )
    parser.add_argument(
        "--exclude",
        default=DEFAULT_EXCLUDE_REGEX,
        help="排除 topic 正则 (默认排除 image_raw/rosout 等)",
    )
    parser.add_argument("--include-images", action="store_true", help="不排除图像 (等价于 --exclude '')")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_FILE),
        help=f"MCAP 存储配置文件 (默认 {DEFAULT_CONFIG_FILE})",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印配置, 不录制")
    parser.add_argument(
        "--auto-start",
        default="true",
        choices=["true", "false"],
        help="启动即开一个 clip (true, 默认) 或等 start_write/空格 (false)",
    )
    parser.add_argument(
        "--sub-tasks", default=None, help="sub task 列表 JSON (省略则自由文本模式, 键盘 t 输入)"
    )
    parser.add_argument(
        "--sub-task-topic",
        default="/data/sub_task",
        help="sub task 发布 topic (默认 /data/sub_task)",
    )
    parser.add_argument(
        "--sub-task-rate",
        type=float,
        default=30.0,
        help="sub task 发布频率 Hz (默认 30, 对齐 LeRobot fps)",
    )
    parser.add_argument(
        "--sub-task-state",
        default=None,
        help="当前 sub task 状态 JSON 输出路径（供 Collection 页面同步）",
    )
    parser.add_argument(
        "--task-loop",
        action="store_true",
        help="按任务循环录制 (需配合 --sub-tasks, 忽略 --auto-start): next 信号在未录制时开始新 episode, 到最后一个 sub task 时结束并落盘当前 clip",
    )
    parser.add_argument(
        "--pico-topic",
        default="pico/state",
        help="WBC pico 左手柄状态 topic (roboteleop_msgs/msg/PicoState, 默认 pico/state)",
    )
    parser.add_argument(
        "--no-pico",
        action="store_true",
        help="关闭 Pico 左手柄摇杆按下驱动 sub task (仅保留键盘/topic 驱动)",
    )
    parser.add_argument(
        "--pedal-topic",
        default="pedal/state",
        help="三键脚踏板状态 topic (pedal_hardware 发布, sensor_msgs/msg/Joy, 默认 pedal/state)",
    )
    parser.add_argument(
        "--no-pedal",
        action="store_true",
        help="关闭右踏板 (pedal_hardware, pedal/state) 驱动 sub task next",
    )
    parser.add_argument(
        "--tts-url",
        default="http://127.0.0.1:8090",
        help="tools/local_tts 服务地址 (默认 http://127.0.0.1:8090)",
    )
    parser.add_argument("--no-voice", action="store_true", help="关闭 sub task 切换语音播报")
    parser.add_argument("--ros-args", nargs=argparse.REMAINDER, default=[], help="[已废弃] 参数被忽略")
    return parser.parse_args()


def print_dry_run(args):
    root_dir = args.output or generate_output_dir(name_suffix=args.name or None)
    chunk_size, compression, enable_crcs = parse_mcap_config(args.config)
    print("=== mcap_recorder dry-run (no recording) ===")
    print(f"root_dir: {root_dir}")
    print(f"mcap_dir: {root_dir}/mcap")
    print(f"device_id_config: {root_dir}/device_id_config.txt")
    print(f"topics: {args.topics if args.topics else '(all, with exclude)'}")
    print(f"services: {args.services if args.services else ('all' if args.all_services else '(none)')}")
    print(f"exclude_regex: {args.exclude if args.exclude else '(none)'}")
    print(f"split_sec: {args.split}")
    print(f"chunk_size: {chunk_size}, compression: {compression.name}, enable_crcs: {enable_crcs}")
    print(f"config: {args.config} (exists={os.path.isfile(args.config) if args.config else False})")
    print(f"auto_start: {args.auto_start}")
    print(f"duration: {args.duration}")
    if args.sub_tasks:
        print(f"sub_tasks: {args.sub_tasks} (list mode)")
    else:
        print("sub_tasks: (none, free-text mode)")
    print(f"sub_task_topic: {args.sub_task_topic} @ {args.sub_task_rate}Hz")
    print(f"sub_task_state: {args.sub_task_state or '(off)'}")
    print(f"task_loop: {args.task_loop}")
    print(f"pico: {'off' if args.no_pico else f'{args.pico_topic} (left axis click)'}")
    print(f"pedal: {'off' if args.no_pedal else f'{args.pedal_topic} (right key)'}")
    print(f"voice: {'off' if args.no_voice else args.tts_url}")
    print("=== dry-run done ===")


def _prompt(node):
    """打印当前状态 + 空格将执行的动作。"""
    if node.is_writing():
        print(
            f"[录制中...] sub task {node.sub_task_prompt()} | SPACE 停止 | n 前进 | q 退出",
            flush=True,
        )
    else:
        print(
            f"[未录制!!!] sub task {node.sub_task_prompt()} | SPACE 开始 | n 前进 | q 退出",
            flush=True,
        )


def _spin_with_keyboard(node):
    """主循环: 处理 ROS2 回调 + 读键盘。

    空格=开始/停止 clip; n=sub task 前进一步 (列表模式, 与外部 topic "next"/Pico 左手柄摇杆按下上升沿/
    右踏板按下共用同一入口 trigger_next(), --task-loop 时按 episode 状态机); t=输入 sub task 文本
    (自由文本模式); q=退出。每次状态变化后 (及启动时) 打印提示, 说明当前是否在录、空格将开始还是停止。
    """
    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    _prompt(node)
    try:
        tty.setcbreak(fd)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            r, _, _ = select.select([sys.stdin], [], [], 0)
            if not r:
                continue
            ch = sys.stdin.read(1)
            if ch == " ":
                node.toggle_writing()
                _prompt(node)
            elif ch == "n" and node.has_sub_task_list():
                node.trigger_next()
                _prompt(node)
            elif ch == "t" and not node.has_sub_task_list():
                termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
                text = input("\nsub task text: ")
                tty.setcbreak(fd)
                node.set_sub_task_text(text)
                _prompt(node)
            elif ch == "q":
                node.get_logger().info("Quit requested (q)")
                rclpy.shutdown()
                break
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def main() -> int:
    args = parse_args()
    if args.include_images:
        args.exclude = ""
    args.auto_start = args.auto_start == "true"

    if args.task_loop and not args.sub_tasks:
        print("[error] --task-loop requires --sub-tasks")
        return 1
    if args.task_loop and args.auto_start:
        print("[warn] --task-loop ignores --auto-start; recording starts on first next signal instead")
        args.auto_start = False

    if args.config and not os.path.isfile(args.config):
        print(f"[error] config not found: {args.config}")
        return 1

    if args.dry_run:
        print_dry_run(args)
        return 0

    if args.ros_args:
        print("[warn] --ros-args is deprecated; args ignored")

    def _on_sigterm(*a):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)

    rclpy.init()
    node = McapRecorderNode(args)
    try:
        if args.press:
            wait_for_keypress()
        if args.auto_start:
            node.start_writing()
            if args.duration > 0:
                node.create_timer(float(args.duration), node.on_duration_elapsed)
        try:
            if sys.stdin.isatty():
                _spin_with_keyboard(node)
            else:
                rclpy.spin(node)
        except KeyboardInterrupt:
            print("[info] Interrupted")
        except Exception:
            if rclpy.ok():
                raise
            print("[info] Interrupted")
    finally:
        try:
            node.shutdown()
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
