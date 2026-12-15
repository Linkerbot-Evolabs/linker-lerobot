"""In-process MCAP recorder backed by the project recording implementation.

The recorder discovers topics on the graph, keeps subscriptions alive between clips and writes
one flat ``.mcap`` per clip (``start_clip``/``stop_clip``). It publishes the current subtask on
``/data/sub_task`` (30 Hz JSON) so per-frame subtask labels end up in the bag, and writes a
``<stem>.json`` sidecar with the subtask list next to each clip.

We build its ``argparse`` namespace programmatically and narrow image discovery to the
session's configured streams, then spin it on the shared :class:`Ros2Context` executor.
"""

from __future__ import annotations

import contextlib
import json
import logging
import queue
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

from linker_lerobot.ros2.context import Ros2Context

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDE = r".*/(image_raw|image_unaligned|image_rect_raw|compressed|streaming|rgbd|rosout|parameter_events|write_split|_service_event)$"
IMAGE_TYPES = frozenset(
    {
        "sensor_msgs/msg/Image",
        "sensor_msgs/msg/CompressedImage",
        "theora_image_transport/msg/Packet",
        "ffmpeg_image_transport_msgs/msg/FFMPEGPacket",
        "linkerbot_video_transport_msgs/msg/FFMPEGPacket",
    }
)


class McapRecorder:
    def __init__(
        self,
        output_dir: Path | str,
        *,
        include_images: bool = True,
        image_topics: list[str] | None = None,
        image_reliability: dict[str, str] | None = None,
        topics: list[str] | None = None,
        selected_topics: list[str] | None = None,
        required_topics: list[str] | None = None,
        explicit_defaults: bool = False,
        exclude_regex: str | None = None,
        subtasks: list[str] | None = None,
        subtask_topic: str = "/data/sub_task",
        pico_next: bool = False,
        pedal_next: bool = False,
        voice: bool = False,
        split_sec: int = 0,
        config_path: str | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._subtasks_path: Path | None = None
        if subtasks:
            self._subtasks_path = self.output_dir / "subtasks.json"
            self._subtasks_path.write_text(
                json.dumps({"subtasks": [{"description": s} for s in subtasks]}, ensure_ascii=False, indent=2)
            )
        argv = ["mcap_recorder", "--output", str(self.output_dir), "--auto-start", "false"]
        if topics:
            argv += ["--topics", *topics]
        if include_images:
            argv += ["--include-images"]
        elif exclude_regex is not None:
            argv += ["--exclude", exclude_regex]
        if exclude_regex is not None and include_images:
            argv += ["--exclude", exclude_regex]
        if self._subtasks_path is not None:
            argv += ["--sub-tasks", str(self._subtasks_path), "--sub-task-topic", subtask_topic]
        if not pico_next:
            argv += ["--no-pico"]
        if not pedal_next:
            argv += ["--no-pedal"]
        if not voice:
            argv += ["--no-voice"]
        if split_sec:
            argv += ["--split", str(split_sec)]
        if config_path:
            argv += ["--config", config_path]
        self._argv = argv
        self._include_images = include_images
        self._image_topics = set(image_topics) if image_topics is not None else None
        self._image_reliability = dict(image_reliability or {})
        self._required_topics = set(required_topics or [])
        self._explicit_defaults = explicit_defaults
        self._legacy_topics = set(topics) if topics is not None else None
        self._selected_topics = set(selected_topics) if selected_topics is not None else None
        self._discovery_lock = threading.RLock()
        self._message_counts: dict[str, int] = {}
        self._last_message_ns: dict[str, int] = {}
        self._retained_topics: set[str] = set()
        self._retained_messages: dict[str, tuple] = {}
        self._ctx: Ros2Context | None = None
        self._node = None
        # Raw topic data (chiefly high-resolution JPEG messages) can stall on
        # disk writeback.  The control stream is the training source, so a full
        # raw queue degrades the raw archive instead of failing the session.
        self._write_queue = queue.Queue(maxsize=256)
        self._queue_lock = threading.Lock()
        self._accepting = False
        self._writer_thread = None
        self._queue_overflowed = False
        self._dropped_messages = 0
        self._overflow_notice = ""

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        try:
            from linker_lerobot.recording import _mcap_backend as lm
        except ModuleNotFoundError as exc:
            if exc.name != "rclpy":
                raise
            raise RuntimeError(
                "MCAP 录制需要 ROS 2 Jazzy 的 rclpy。请在启动工作台的终端执行 "
                "source /opt/ros/jazzy/setup.bash 后重新启动服务。"
            ) from exc

        with patch.object(sys, "argv", self._argv):
            args = lm.parse_args()
        if args.include_images:
            args.exclude = "" if not any(a == "--exclude" for a in self._argv) else args.exclude
        args.auto_start = False
        self._ctx = Ros2Context.acquire()
        if self._image_topics is not None:
            self._image_topics = {self._ctx.node.resolve_topic_name(t) for t in self._image_topics}
        self._image_reliability = {
            self._ctx.node.resolve_topic_name(t): reliability
            for t, reliability in self._image_reliability.items()
        }
        owner = self

        class ConfiguredRecorderNode(lm.McapRecorderNode):
            def _should_record_topic(self, name, types):
                if owner._selected_topics is not None or owner._explicit_defaults:
                    return name in owner.effective_topics() and len(types) == 1
                if not super()._should_record_topic(name, types):
                    return False
                if IMAGE_TYPES.intersection(types):
                    return owner._include_images and (
                        owner._image_topics is None or name in owner._image_topics
                    )
                return True

            def _discover_topics(self):
                with owner._discovery_lock:
                    super()._discover_topics()

            def _subscription_qos(self, name, type_str):
                if (
                    type_str in IMAGE_TYPES
                    or owner._selected_topics is not None
                    or name in owner._required_topics
                ):
                    from rclpy.qos import QoSDurabilityPolicy

                    qos = owner._ctx.image_qos(name, owner._image_reliability.get(name, "auto"), depth=10)
                    publishers = owner._ctx.node.get_publishers_info_by_topic(name)
                    retained = publishers and all(
                        p.qos_profile.durability == QoSDurabilityPolicy.TRANSIENT_LOCAL for p in publishers
                    )
                    if retained:
                        qos.durability = QoSDurabilityPolicy.TRANSIENT_LOCAL
                    if retained or type_str == "sensor_msgs/msg/CameraInfo":
                        owner._retained_topics.add(name)
                    return qos
                return super()._subscription_qos(name, type_str)

        self._node = ConfiguredRecorderNode(args)
        original_callback = self._node._msg_cb

        def enqueue(topic, msg):
            with self._queue_lock:
                _, source_time = self._node._msg_times(msg)
                times = (time.time_ns(), source_time)
                if topic in self._retained_topics:
                    self._retained_messages[topic] = (msg, times)
                if not self._accepting or (
                    (self._selected_topics is not None or self._explicit_defaults)
                    and topic not in self.effective_topics()
                ):
                    return
                try:
                    self._write_queue.put_nowait((topic, msg, times))
                except queue.Full:
                    self._drop_raw_on_overflow()

        def write():
            while True:
                item = self._write_queue.get()
                try:
                    if item is None:
                        return
                    with self._node._lock:
                        if not self._node.writing or item[0] not in self._node.topic_schemas:
                            continue
                        original_callback(*item)
                        self.check()
                    with self._queue_lock:
                        topic = item[0]
                        self._message_counts[topic] = self._message_counts.get(topic, 0) + 1
                        self._last_message_ns[topic] = time.time_ns()
                except Exception as exc:
                    self._node.write_failure = exc
                finally:
                    self._write_queue.task_done()

        self._node._msg_cb = enqueue
        self._writer_thread = threading.Thread(target=write, name="linker-raw-mcap", daemon=True)
        self._writer_thread.start()
        # Its own executor: raw fan-out on the shared pool starved policy sensor
        # callbacks past the 100 ms skew bound while recording.
        self._ctx.add_node(self._node, isolated=True)
        logger.info("McapRecorder ready in %s (argv=%s)", self.output_dir, " ".join(self._argv[1:]))

    def _drop_raw_on_overflow(self) -> None:
        """Degrade the raw archive when the writer cannot keep up.

        The synchronized control stream (control.mcap) remains the canonical
        training source.  Dropping further raw messages keeps the robot session
        and the episode usable instead of aborting a long demonstration.
        """
        self._dropped_messages += 1
        if not self._queue_overflowed:
            self._queue_overflowed = True
            self._overflow_notice = (
                "原始 ROS MCAP 写入队列溢出，已停止原始话题录制；control.mcap 和训练数据继续保存。"
            )
            logger.warning("%s", self._overflow_notice)
        self._accepting = False

    @property
    def overflow_notice(self) -> str:
        return self._overflow_notice

    def close(self) -> None:
        if self._node is None:
            return
        try:
            if self._node.is_writing():
                self.stop_clip()
            self._node.shutdown()
        finally:
            with self._queue_lock:
                self._accepting = False
            self._write_queue.put(None)
            self._writer_thread.join()
            self._ctx.remove_node(self._node)
            with contextlib.suppress(Exception):  # pragma: no cover
                self._node.destroy_node()
            self._node = None
            self._ctx.release()
            self._ctx = None

    # ------------------------------------------------------------------ clips
    @property
    def is_writing(self) -> bool:
        return bool(self._node is not None and self._node.is_writing())

    def start_clip(self) -> None:
        if self._node is None:
            raise RuntimeError("recorder not started")
        if not self._node.is_writing():
            with self._queue_lock:
                self._message_counts = {}
                self._last_message_ns = {}
                self._queue_overflowed = False
                self._dropped_messages = 0
                self._overflow_notice = ""
            ok, reason = self._node.start_writing()
            if not ok:
                raise OSError(reason)
            self.check()
            with self._queue_lock:
                self._accepting = True
                for topic, (msg, times) in self._retained_messages.items():
                    # Snapshot static calibration into every clip, preserving the original
                    # source timestamp while logging its inclusion at the clip boundary.
                    try:
                        self._write_queue.put_nowait((topic, msg, (time.time_ns(), times[1])))
                    except queue.Full:
                        self._drop_raw_on_overflow()
                        break

    def check(self) -> None:
        failure = getattr(self._node, "write_failure", None)
        if failure:
            raise OSError(f"MCAP write failed: {failure}")

    def stop_clip(self) -> Path | None:
        if self._node is None or not self._node.is_writing():
            return None
        stem = self._node._current_stem
        with self._queue_lock:
            self._accepting = False
        self._write_queue.join()
        self._node.stop_writing()
        self.check()
        return (self.output_dir / "mcap" / f"{stem}.mcap") if stem else None

    def next_subtask(self) -> None:
        if self._node is not None and self._node.has_sub_task_list():
            self._node.advance_sub_task()

    def set_subtask_text(self, text: str) -> None:
        if self._node is not None and not self._node.has_sub_task_list():
            self._node.set_sub_task_text(text)

    @property
    def subtask_prompt(self) -> str:
        return self._node.sub_task_prompt() if self._node is not None else ""

    @property
    def subtask_index(self) -> int | None:
        idx = getattr(self._node, "_sub_task_index", None) if self._node is not None else None
        return int(idx) if isinstance(idx, int) else None

    # ------------------------------------------------------------------ per-episode reuse
    def set_output_dir(self, out: Path | str) -> None:
        """Redirect the *next* clips to ``out/mcap`` (the node stays alive, subscriptions stay warm)."""
        if self.is_writing:
            raise RuntimeError("cannot change output dir while a clip is being written")
        out = Path(out)
        (out / "mcap").mkdir(parents=True, exist_ok=True)
        self.output_dir = out
        if self._node is not None:
            self._node.root_dir = out
            self._node.mcap_dir = out / "mcap"

    def set_subtasks(self, subtasks: list[str] | None) -> None:
        """Replace the ordered subtask list (index resets to 0). ``None`` -> free-text mode."""
        if self._node is None:
            return
        with self._node._sub_task_lock:
            self._node._sub_task_list = list(subtasks) if subtasks else None
            self._node._sub_task_index = 0
            self._node._sub_task_text = subtasks[0] if subtasks else ""
        if subtasks:
            self._subtasks_path = self.output_dir / "subtasks.json"
            self._subtasks_path.write_text(
                json.dumps({"subtasks": [{"description": t} for t in subtasks]}, ensure_ascii=False, indent=2)
            )

    def effective_topics(self) -> set[str]:
        selected = self._selected_topics
        if selected is None:
            selected = (
                self._legacy_topics
                if self._legacy_topics is not None
                else ((self._image_topics or set()) if self._include_images else set())
            )
        return set(selected) | self._required_topics

    def subscribed_topics(self) -> dict[str, str]:
        with self._discovery_lock:
            return dict(self._node.topic_types) if self._node is not None else {}

    def configure_selection(self, topics: list[str] | None) -> None:
        """Change subscriptions only between clips; never alter an open MCAP schema."""
        if self.is_writing:
            raise ValueError("Cannot change ROS topics while recording")
        with self._discovery_lock:
            self._selected_topics = set(topics) if topics is not None else None
            for name, kind in list(self._node.topic_types.items()):
                if not self._node._should_record_topic(name, [kind]):
                    self._node.destroy_subscription(self._node.subscribers.pop(name))
                    self._node.topic_types.pop(name, None)
            self._node._discover_topics()
        with self._queue_lock:
            self._message_counts = {}
            self._last_message_ns = {}
            for topic in set(self._retained_messages) - set(self._node.topic_types):
                self._retained_messages.pop(topic, None)
                self._retained_topics.discard(topic)

    def validate_selection(self, topics: list[str] | None, *, depth_topics=()) -> None:
        """Validate an explicit selection against the current ROS graph.

        The old recorder silently ignored missing or multi-typed topics. That is
        dangerous for optional sensors because the operator sees a checked box but
        receives no data. Validation is intentionally read-only and happens before
        subscriptions are changed.
        """
        if topics is None:
            topics = (
                list(
                    self._legacy_topics
                    if self._legacy_topics is not None
                    else ((self._image_topics or set()) if self._include_images else set())
                )
                if self._explicit_defaults
                else []
            )
        if self._ctx is None:
            raise RuntimeError("recorder is not started")
        from rosidl_runtime_py.utilities import get_message

        graph = self._ctx.topics()
        errors: list[str] = []
        for topic in topics:
            resolved = self._ctx.node.resolve_topic_name(topic)
            types = graph.get(resolved, [])
            publishers = self._ctx.node.get_publishers_info_by_topic(resolved)
            if not types or not publishers:
                errors.append(f"{topic}: no publisher discovered")
            elif len(types) != 1:
                errors.append(f"{topic}: multiple message types {types}")
            else:
                try:
                    get_message(types[0])
                    if self._node._get_msgdef(types[0]) is None:
                        raise ValueError("ROS message schema cannot be resolved for MCAP")
                except Exception as exc:
                    errors.append(f"{topic}: message type unavailable: {exc}")
        for topic in depth_topics:
            resolved = self._ctx.node.resolve_topic_name(topic)
            types = graph.get(resolved, [])
            if types != ["sensor_msgs/msg/Image"]:
                errors.append(f"{topic}: depth topic must be sensor_msgs/msg/Image")
        if errors:
            raise ValueError("Invalid recording topics: " + "; ".join(errors))

    def recording_status(self) -> dict:
        with self._discovery_lock:
            subscribed = self.subscribed_topics()
            # Standalone legacy recorders discover topics dynamically; Sessions
            # use explicit defaults and must also report not-yet-published topics.
            effective = (
                self.effective_topics()
                if self._selected_topics is not None or self._explicit_defaults
                else set(subscribed)
            )
        with self._queue_lock:
            return {
                "required_topics": sorted(self._required_topics),
                "effective_topics": sorted(effective),
                "subscribed_topics": subscribed,
                "message_counts": dict(self._message_counts),
                "last_message_ns": dict(self._last_message_ns),
                "queue_overflowed": self._queue_overflowed,
                "dropped_messages": self._dropped_messages,
                "notice": self._overflow_notice,
            }

    def mcap_files(self) -> list[Path]:
        return sorted((self.output_dir / "mcap").glob("*.mcap"))
