"""Bounded, physical-order lookup of control steps in indexed MCAP recordings.

MCAP log time can jump with the wall clock. Playback uses the recorded monotonic
clock and step sequence; chunk offsets only locate the bytes to inspect.
"""

from __future__ import annotations

import bisect
import json
from collections import OrderedDict
from pathlib import Path
from threading import RLock

from mcap.data_stream import ReadDataStream
from mcap.reader import make_reader
from mcap.records import Chunk, Message
from mcap.stream_reader import breakup_chunk

from linker_lerobot.recording.control_stream import TOPIC

IMAGE_TOPIC = "/linker/control_image/"


class ControlIndex:
    def __init__(self, path: Path):
        self.path = path
        self.fingerprint = self._fingerprint()
        self._lock = RLock()
        self._controls = OrderedDict()
        self.chunks_read = 0
        with path.open("rb") as file:
            summary = make_reader(file).get_summary()
        if summary is None or summary.statistics is None or not summary.chunk_indexes:
            raise ValueError("原始记录缺少可定位的 MCAP 索引，请先修复或补建索引")
        self.channels = summary.channels
        self.control_ids = {cid for cid, channel in self.channels.items() if channel.topic == TOPIC}
        self.frames = sum(summary.statistics.channel_message_counts.get(cid, 0) for cid in self.control_ids)
        if not self.frames:
            raise ValueError("原始记录中没有可回放的控制帧")
        self.chunks = sorted(summary.chunk_indexes, key=lambda chunk: chunk.chunk_start_offset)
        self.control_chunks = [
            i
            for i, chunk in enumerate(self.chunks)
            if any(cid in chunk.message_index_offsets for cid in self.control_ids)
        ]
        if not self.control_chunks:
            raise ValueError("原始记录缺少控制消息索引")
        self.cameras = sorted(
            {
                c.topic.removeprefix(IMAGE_TOPIC)
                for c in self.channels.values()
                if c.topic.startswith(IMAGE_TOPIC)
            }
        )
        self.first = self.rows(0)[0]
        self.last = self.rows(len(self.control_chunks) - 1)[-1]
        if self.first["step_id"] != 0 or self.last["step_id"] != self.frames - 1:
            raise ValueError("原始记录的索引与帧号不一致")
        self.start_ns = self.first["monotonic_ns"]
        self.duration = (self.last["monotonic_ns"] - self.start_ns) / 1e9
        if self.duration < 0:
            raise ValueError("原始记录的单调时钟异常")

    def _fingerprint(self):
        stat = self.path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def assert_unchanged(self):
        if self._fingerprint() != self.fingerprint:
            raise ValueError("原始记录已变化，请重新读取")

    def chunk_messages(self, index):
        self.assert_unchanged()
        chunk_index = self.chunks[index]
        with self.path.open("rb") as file:
            file.seek(chunk_index.chunk_start_offset + 9)
            chunk = Chunk.read(ReadDataStream(file))
        with self._lock:
            self.chunks_read += 1
        return [record for record in breakup_chunk(chunk, validate_crc=True) if isinstance(record, Message)]

    def rows(self, control_chunk):
        with self._lock:
            if control_chunk in self._controls:
                self._controls.move_to_end(control_chunk)
                return self._controls[control_chunk]
        rows = []
        for message in self.chunk_messages(self.control_chunks[control_chunk]):
            if message.channel_id not in self.control_ids:
                continue
            row = json.loads(message.data)
            if row.get("step_id") != message.sequence or row.get("receive_time_ns") != message.log_time:
                raise ValueError("原始记录的控制步和消息索引不一致")
            if not isinstance(row.get("monotonic_ns"), int):
                raise ValueError("原始记录缺少单调时钟")
            if rows and (
                row["step_id"] != rows[-1]["step_id"] + 1 or row["monotonic_ns"] <= rows[-1]["monotonic_ns"]
            ):
                raise ValueError("原始记录的帧号不连续或单调时钟异常")
            rows.append(row)
        if not rows:
            raise ValueError("控制消息索引指向空块")
        with self._lock:
            self._controls[control_chunk] = rows
            self._controls.move_to_end(control_chunk)
            while len(self._controls) > 128:
                self._controls.popitem(last=False)
        return rows

    def _find_chunk(self, value, field):
        left, right = 0, len(self.control_chunks)
        while left < right:
            middle = (left + right) // 2
            if self.rows(middle)[0][field] <= value:
                left = middle + 1
            else:
                right = middle
        return max(0, left - 1)

    def record(self, index):
        self.assert_unchanged()
        if not 0 <= index < self.frames:
            raise IndexError("帧号超出原始记录范围")
        rows = self.rows(self._find_chunk(index, "step_id"))
        offset = index - rows[0]["step_id"]
        if not 0 <= offset < len(rows) or rows[offset]["step_id"] != index:
            raise ValueError("原始记录的帧号不连续")
        return rows[offset]

    def at_time(self, seconds):
        self.assert_unchanged()
        target = self.start_ns + round(seconds * 1e9)
        rows = self.rows(self._find_chunk(target, "monotonic_ns"))
        offset = max(0, bisect.bisect_right([row["monotonic_ns"] for row in rows], target) - 1)
        return rows[offset]

    def range(self, start, end):
        self.assert_unchanged()
        if not 0 <= start < end <= self.frames:
            raise IndexError("帧范围超出原始记录")
        first = self._find_chunk(start, "step_id")
        last = self._find_chunk(end - 1, "step_id")
        rows = [row for i in range(first, last + 1) for row in self.rows(i) if start <= row["step_id"] < end]
        if [row["step_id"] for row in rows] != list(range(start, end)):
            raise ValueError("原始记录的帧号不连续")
        if any(b["monotonic_ns"] <= a["monotonic_ns"] for a, b in zip(rows[:-1], rows[1:], strict=True)):
            raise ValueError("原始记录的单调时钟异常")
        return rows

    def window(self, start, end):
        first = self.at_time(start)["step_id"]
        last = self.at_time(end)["step_id"]
        return self.range(first, min(self.frames, last + 2))

    def images(self, start, end, cameras=None):
        """Images precede each control step; include the preceding step's chunk.

        This works across wall-clock jumps and does not scan earlier image payloads.
        """
        selected = set(self.cameras if cameras is None else cameras)
        if not selected <= set(self.cameras):
            raise KeyError("原始记录中没有该画面")
        first = self.control_chunks[self._find_chunk(start - 1, "step_id")] if start else 0
        last = self.control_chunks[self._find_chunk(end - 1, "step_id")]
        for index in range(first, last + 1):
            for message in self.chunk_messages(index):
                channel = self.channels[message.channel_id]
                camera = channel.topic.removeprefix(IMAGE_TOPIC)
                if (
                    channel.topic.startswith(IMAGE_TOPIC)
                    and camera in selected
                    and start <= message.sequence < end
                ):
                    yield camera, channel.message_encoding, message
