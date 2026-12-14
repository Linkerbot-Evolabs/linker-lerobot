"""Record Python GC collection windows so control-loop freezes can be attributed.

A cyclic-collection pass stops every Python thread while it runs, so a 200 ms
collection looks exactly like a GIL-holding C call from the control thread: both
the ROS callback pool and the control loop miss their deadlines.  The hooks are
cheap (a monotonic timestamp at start/stop) and only answer diagnostics.

Each collection also records thread CPU time against wall time (a pause with
little CPU was descheduled or waiting, not scanning), how many objects the young
generation held and how many were freed, and the Python stack that triggered
it.  Only the slowest collection of each tick window keeps its stack.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import time

_lock = threading.Lock()
_installed = False
_state = {
    "generation": None,
    "started": 0.0,
    "last_ms": None,
    "last_end": None,
    "count": 0,
    "window_max_ms": 0.0,
    "window_gen2": 0,
    "window_count": 0,
    "window_total_ms": 0.0,
    "window_slowest": None,
    "started_cpu": 0.0,
    "young": None,
    "stack": None,
    "last_cpu_ms": None,
    "last_collected": None,
}

# Frames kept from the triggering stack; enough to reach the allocating caller.
_STACK_DEPTH = 8


def _stack(frame) -> list[str]:
    frames = []
    while frame is not None and len(frames) < _STACK_DEPTH:
        code = frame.f_code
        frames.append(f"{os.path.basename(code.co_filename)}:{frame.f_lineno} {code.co_name}")
        frame = frame.f_back
    return frames


def install() -> None:
    global _installed
    with _lock:
        if _installed:
            return
        _installed = True

        def callback(phase, info):  # runs inside gc, must never raise
            try:
                now = time.monotonic()
                if phase == "start":
                    _state["generation"] = info.get("generation")
                    _state["started"] = now
                    _state["started_cpu"] = time.thread_time()
                    _state["young"] = gc.get_count()[0]
                    # Frame 0 is this callback; the caller is the allocating code.
                    # A collection started from a thread without Python frames has none.
                    frame = sys._getframe(0).f_back
                    _state["stack"] = _stack(frame) if frame is not None else None
                elif phase == "stop" and _state["started"]:
                    ms = (now - _state["started"]) * 1000
                    cpu_ms = (time.thread_time() - _state["started_cpu"]) * 1000
                    _state["last_ms"] = ms
                    _state["last_cpu_ms"] = cpu_ms
                    _state["last_collected"] = info.get("collected")
                    _state["last_end"] = now
                    _state["count"] += 1
                    _state["window_count"] += 1
                    _state["window_total_ms"] += ms
                    _state["window_gen2"] += _state["generation"] == 2
                    if ms > _state["window_max_ms"]:
                        _state["window_max_ms"] = ms
                        _state["window_slowest"] = {
                            "ms": round(ms, 2),
                            "cpu_ms": round(cpu_ms, 2),
                            "generation": _state["generation"],
                            "young": _state["young"],
                            "collected": info.get("collected"),
                            "uncollectable": info.get("uncollectable"),
                            "thread": threading.current_thread().name,
                            "stack": _state["stack"],
                        }
            except Exception:  # noqa: BLE001 - diagnostics must not break collections
                pass

        gc.callbacks.append(callback)


# Long-lived robot/session objects dominate a gen2 scan but are never garbage.
# Moving them to the permanent generation and collecting far less often turns
# 150-300 ms stop-the-world pauses into rare, short ones; a recording session
# allocates enough per tick that default thresholds collect gen2 every ~8 s.
_TUNED = False


def tune(thresholds=(50_000, 50, 50)) -> bool:
    """Freeze existing objects and relax collection thresholds (once per process)."""
    global _TUNED
    with _lock:
        if _TUNED:
            return False
        gc.freeze()
        gc.set_threshold(*thresholds)
        _TUNED = True
        return True


def take_window() -> dict:
    """Collections since the previous call (slowest one in detail), then reset."""
    result = {
        "gc_window_max_ms": round(_state["window_max_ms"], 2),
        "gc_window_gen2": _state["window_gen2"],
        "gc_window_count": _state["window_count"],
        "gc_window_total_ms": round(_state["window_total_ms"], 2),
        "gc_window_slowest": _state["window_slowest"],
    }
    _state["window_max_ms"], _state["window_gen2"] = 0.0, 0
    _state["window_count"], _state["window_total_ms"], _state["window_slowest"] = 0, 0.0, None
    return result


def evidence() -> dict:
    """Most recent completed collection plus any collection still in progress."""
    now = time.monotonic()
    last_end = _state["last_end"]
    started = _state["started"]
    running = started > 0 and started > (last_end or 0.0)
    return {
        "gc_generation": _state["generation"],
        "gc_last_ms": round(_state["last_ms"], 2) if _state["last_ms"] is not None else None,
        "gc_last_cpu_ms": round(_state["last_cpu_ms"], 2) if _state["last_cpu_ms"] is not None else None,
        "gc_last_collected": _state["last_collected"],
        "gc_end_age_ms": round((now - last_end) * 1000, 1) if last_end is not None else None,
        "gc_free": gc.get_count(),
        "gc_in_progress_ms": round((now - started) * 1000, 1) if running else None,
        "gc_collections": _state["count"],
    }
