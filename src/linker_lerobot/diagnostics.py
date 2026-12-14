"""Best-effort local telemetry. Never blocks control on a recorder or writes hardware.

Inactive unless the user's independent recorder owns the local Unix socket. No ROS,
Torch, CUDA initialization, file writing, or thread creation at import time.
"""

from __future__ import annotations

import array
import copy
import fcntl
import hashlib
import json
import math
import os
import queue
import re
import socket
import stat
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_PACKET = 192_000
PROTOCOL = 1
_SECRET = re.compile(r"hf_[A-Za-z0-9]+|(?i:bearer)\s+\S+")


def endpoint():
    identity = hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]
    return Path(f"/tmp/linker-policy-diag-{os.getuid()}-{identity}.sock")


def sanitize(value):
    """JSON-compatible small payloads only; never serialize an arbitrary image/tensor."""
    if isinstance(value, dict):
        return {
            str(k): "[REDACTED]"
            if any(
                part in str(k).lower()
                for part in ("password", "secret", "api_key", "access_token", "authorization")
            )
            else sanitize(v)
            for k, v in value.items()
        }
    if isinstance(value, (tuple, list, array.array)):
        return [sanitize(v) for v in value]
    if isinstance(value, str):
        return _SECRET.sub("[REDACTED]", value)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value) if isinstance(value, Path) else f"<{type(value).__name__}: omitted>"


class Emitter:
    def __init__(self, path=None, capacity=512):
        self.path = Path(path) if path is not None else endpoint()
        self.queue = queue.Queue(maxsize=capacity)
        self.lock = threading.Lock()
        self.publish_lock = threading.Lock()
        self.thread = None
        self.next_check = 0.0
        self.active = False
        self.dropped = 0
        self.sequence = 0
        self.epoch = f"{os.getpid()}:{time.monotonic_ns()}"

    def enabled(self):
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + 0.5
            try:
                info = self.path.lstat()
                self.active = False
                if stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid():
                    # A crashed recorder may leave its socket pathname behind.
                    # Its exclusive lock, rather than mere existence, proves liveness.
                    with self.path.with_suffix(".lock").open("r") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            self.active = True
                        else:
                            fcntl.flock(lock, fcntl.LOCK_UN)
            except OSError:
                self.active = False
        return self.active

    def emit(self, kind, **fields):
        if not self.enabled():
            return
        # All instrumentation failures, including queue overflow, are diagnostic
        # losses. They must never become control failures or extend a deadline.
        try:
            wall_ns, mono_ns = time.time_ns(), time.monotonic_ns()
            frozen = copy.deepcopy(fields)
            if not self.publish_lock.acquire(blocking=False):
                self.dropped += 1
                return
            try:
                # Queue order defines sequence order across sensor/control/model
                # threads; deep-copy completion order must not create false gaps.
                self.sequence += 1
                event = {
                    "schema": PROTOCOL,
                    "kind": kind,
                    "pid": os.getpid(),
                    "producer": self.epoch,
                    "sequence": self.sequence,
                    "wall_ns": wall_ns,
                    "mono_ns": mono_ns,
                    "dropped_before": self.dropped,
                    **frozen,
                }
                self.queue.put_nowait(event)
            finally:
                self.publish_lock.release()
            if self.thread is None and self.lock.acquire(blocking=False):
                try:
                    if self.thread is None:
                        self.thread = threading.Thread(
                            target=self._send, name="policy-telemetry", daemon=True
                        )
                        self.thread.start()
                finally:
                    self.lock.release()
        except Exception:
            self.dropped += 1

    def _send_event(self, sock, item):
        try:
            item["telemetry_send_ns"] = time.monotonic_ns()
            packet = json.dumps(sanitize(item), separators=(",", ":"), allow_nan=False).encode()
            if len(packet) > MAX_PACKET:
                self.dropped += 1
            else:
                sock.sendto(packet, str(self.path))
        except Exception:
            # Malformed/cyclic metadata must not kill the background sender.
            self.dropped += 1

    def _send(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        sock.setblocking(False)
        while True:
            item = self.queue.get()
            try:
                self._send_event(sock, item)
            finally:
                self.queue.task_done()


_emitter = Emitter()


def enabled():
    return os.environ.get("LINKER_DIAGNOSTICS_DISABLED") != "1" and _emitter.enabled()


def emit(kind, **fields):
    if os.environ.get("LINKER_DIAGNOSTICS_DISABLED") != "1":
        _emitter.emit(kind, **fields)


def identity(snapshot, generation=None):
    return {
        "session_id": snapshot.get("session_id"),
        "generation": generation if generation is not None else snapshot.get("_generation"),
        "observation_id": snapshot.get("observation_id"),
        "observed_ns": snapshot.get("monotonic_ns"),
        "valid_until_ns": snapshot.get("valid_until_ns"),
    }
