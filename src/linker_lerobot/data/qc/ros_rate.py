"""Live ROS 2 topic-rate monitor (used by the web status rail and pre-record checks).

Subscribes generically (message type resolved from the graph) and keeps a sliding window of
receive times per topic. Independent ROS topic rate QC.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from linker_lerobot.ros2.context import Ros2Context


@dataclass
class TopicRate:
    topic: str
    msg_type: str
    hz: float = 0.0
    last_update: float | None = None
    count: int = 0
    min_hz: float | None = None

    @property
    def age_s(self) -> float:
        return float("inf") if self.last_update is None else time.time() - self.last_update

    def status(self, stale_s: float = 2.0) -> str:
        if self.count == 0 or self.age_s > stale_s:
            return "stale"
        if self.min_hz is not None and self.hz < self.min_hz:
            return "slow"
        return "ok"

    def to_dict(self, stale_s: float = 2.0) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "type": self.msg_type,
            "hz": round(self.hz, 2),
            "last_update": self.last_update,
            "count": self.count,
            "min_hz": self.min_hz,
            "status": self.status(stale_s),
        }


class TopicRateMonitor:
    def __init__(self, window_s: float = 2.0) -> None:
        self.window_s = window_s
        self._ctx = Ros2Context.acquire()
        self._lock = threading.Lock()
        self._times: dict[str, deque[float]] = {}
        self._rates: dict[str, TopicRate] = {}
        self._subs: dict[str, Any] = {}

    def watch(self, topic: str, min_hz: float | None = None, msg_type: str | None = None) -> bool:
        """Start watching ``topic``; returns False when its type is not (yet) discoverable."""
        from rosidl_runtime_py.utilities import get_message

        if topic in self._subs:
            self._rates[topic].min_hz = min_hz
            return True
        if msg_type is None:
            types = self._ctx.topics().get(topic)
            if not types:
                return False
            msg_type = types[0]
        cls = get_message(msg_type)
        self._times[topic] = deque(maxlen=2000)
        self._rates[topic] = TopicRate(topic=topic, msg_type=msg_type, min_hz=min_hz)

        def _cb(_msg, t=topic):
            now = time.time()
            with self._lock:
                self._times[t].append(now)
                r = self._rates[t]
                r.count += 1
                r.last_update = now

        self._subs[topic] = self._ctx.node.create_subscription(cls, topic, _cb, self._ctx.sensor_qos())
        return True

    def unwatch(self, topic: str) -> None:
        sub = self._subs.pop(topic, None)
        if sub is not None:
            self._ctx.node.destroy_subscription(sub)
        self._times.pop(topic, None)
        self._rates.pop(topic, None)

    def snapshot(self, stale_s: float = 2.0) -> list[dict[str, Any]]:
        now = time.time()
        out = []
        with self._lock:
            for t, r in self._rates.items():
                times = self._times[t]
                while times and now - times[0] > self.window_s:
                    times.popleft()
                r.hz = len(times) / self.window_s if times else 0.0
                out.append(r.to_dict(stale_s))
        return out

    def close(self) -> None:
        for t in list(self._subs):
            self.unwatch(t)
        self._ctx.release()
