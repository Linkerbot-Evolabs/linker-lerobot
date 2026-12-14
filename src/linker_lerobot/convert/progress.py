"""Conversion counters and heartbeat, independent of ordinary job log messages."""

from __future__ import annotations

import threading
import time

PHASES = {
    "precheck": (0.0, 0.05),
    "encode": (0.05, 0.85),
    "merge": (0.85, 0.93),
    "verify": (0.93, 0.99),
    "publish": (0.99, 0.99),
}


class ConversionProgress:
    def __init__(self, callback=None):
        self.callback = callback
        self.started = self.phase_started = time.monotonic()
        self.name, self.message = "precheck", "预检查"
        self.completed = 0
        self.total = None
        self.unit = "条示教"
        self.current_source = None
        self.actual_encoders = {}
        self.timings = {}
        self._last_emit = 0.0
        self._last_progress = 0.0
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if self.callback:
            self._thread = threading.Thread(
                target=self._heartbeat, name="linker-conversion-progress", daemon=True
            )
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join()
        self.emit(force=True)

    def _heartbeat(self):
        while not self._stop.wait(0.5):
            self.emit(force=True)

    def phase(self, name, total=None, message=None, *, unit=None):
        with self._lock:
            now = time.monotonic()
            self.timings[self.name] = self.timings.get(self.name, 0.0) + now - self.phase_started
            self.name, self.total, self.completed = name, total, 0
            self.message = message or name
            self.unit = (
                unit
                if unit is not None
                else {
                    "precheck": "条示教",
                    "encode": "张图像",
                    "merge": "个视频分块",
                    "verify": "项检查",
                    "publish": "",
                }[name]
            )
            if name in {"merge", "verify", "publish"}:
                self.current_source = None
            self.phase_started = now
            self.emit(force=True)

    def source(self, name):
        with self._lock:
            self.current_source = name
            self.emit(force=True)

    def encoders(self, values):
        with self._lock:
            self.actual_encoders.update(values)
            self.emit(force=True)

    def advance(self, count=1):
        with self._lock:
            self.completed += count
            self.emit()

    def update(self, completed, total):
        with self._lock:
            self.completed, self.total = completed, total
            self.emit()

    def emit(self, *, force=False):
        if not self.callback:
            return
        with self._lock:
            now = time.monotonic()
            if not force and now - self._last_emit < 0.5:
                return
            elapsed = now - self.phase_started
            rate = self.completed / elapsed if elapsed > 0 and self.completed else None
            eta = max(0, self.total - self.completed) / rate if self.total is not None and rate else None
            start, end = PHASES[self.name]
            fraction = min(1, self.completed / self.total) if self.total else 0
            self._last_progress = max(self._last_progress, start + (end - start) * fraction)
            metrics = {
                "phase": self.name,
                "completed": self.completed,
                "total": self.total,
                "unit": self.unit,
                "message": self.message,
                "source": self.current_source,
                "encoders": dict(self.actual_encoders),
                "rate": rate,
                "elapsed_s": now - self.started,
                "phase_elapsed_s": elapsed,
                "eta_s": eta,
                "timings": {**self.timings, self.name: self.timings.get(self.name, 0.0) + elapsed},
            }
            self.callback(self._last_progress, self.message, metrics)
            self._last_emit = now
