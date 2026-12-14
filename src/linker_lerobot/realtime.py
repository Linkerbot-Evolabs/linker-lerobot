"""Realtime readiness checks; no ROS or device connection is created here."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

PRIORITY = 50


def permissions():
    soft, hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
    return {
        "rtprio_soft": soft,
        "rtprio_hard": hard,
        "required_priority": PRIORITY,
        "memlock": list(resource.getrlimit(resource.RLIMIT_MEMLOCK)),
    }


def require_realtime():
    # Probe in a disposable child: never turn a whole launcher/executor into FIFO.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(50)); "
            "assert os.sched_getscheduler(0)==os.SCHED_FIFO; "
            "os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode:
        raise RuntimeError(
            f"无法申请 SCHED_FIFO / 50：当前实时优先级限制 {permissions()['rtprio_soft']}。"
            "请由管理员执行 scripts/setup_realtime.py，在新的登录会话中重试；尚未连接或上电机械臂。"
        )
    limits = permissions()
    if limits["memlock"][0] != resource.RLIM_INFINITY:
        raise RuntimeError(
            "实时调度探测通过，但 memlock 仍有限制；请应用 scripts/setup_realtime.py 并重新登录。尚未连接或上电机械臂。"
        )
    return limits


def threads(pid):
    result = []
    try:
        entries = list(Path(f"/proc/{pid}/task").iterdir())
    except FileNotFoundError:
        return result
    for entry in entries:
        try:
            tid = int(entry.name)
            result.append(
                {
                    "tid": tid,
                    "policy": os.sched_getscheduler(tid),
                    "priority": os.sched_getparam(tid).sched_priority,
                }
            )
        except (OSError, ValueError):
            continue
    return result


def memory_locked_kib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmLck:"):
                return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0


def wait_controller_realtime(pid, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        values = threads(pid)
        if memory_locked_kib(pid) > 0 and any(
            t["policy"] == os.SCHED_FIFO and t["priority"] == PRIORITY for t in values
        ):
            return values
        time.sleep(0.05)
    raise RuntimeError(f"控制进程 {pid} 未建立 FIFO / 50 线程或锁定内存；不会激活硬件。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int)
    args = parser.parse_args()
    result = wait_controller_realtime(args.pid) if args.pid else require_realtime()
    print(json.dumps(result))


if __name__ == "__main__":
    main()
