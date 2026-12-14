"""Per-user control/compute leases. Stdlib-only, including the pre-import CLI gate.

Locks belong to open file descriptions, so exec'd drivers and encoding children
retain protection even when their launcher dies. Metadata is advisory only.
"""

from __future__ import annotations

import argparse
import fcntl
import functools
import json
import os
import stat
import threading
import time
from pathlib import Path


class ResourceBusy(RuntimeError):  # noqa: N818
    pass


def process_start(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if text[0] == "Z" else text[19]
    except (OSError, IndexError):
        return None


def real_controllers():
    """Also detect pre-upgrade/unwrapped Rokae drivers; never rely on Session state."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid != os.getuid():
                continue
            argv = (entry / "cmdline").read_bytes().split(b"\0")
            if not argv or b"ros2_control_node" not in argv[0]:
                continue
            if "librokae_hardware" in (entry / "maps").read_text():
                found.append(
                    {"pid": int(entry.name), "mode": "control", "kind": "driver", "label": "Rokae arm driver"}
                )
        except (OSError, UnicodeError):
            continue
    return found


class RuntimeResources:
    def __init__(self, directory=None, *, scan=real_controllers):
        self.directory = Path(directory) if directory else Path(f"/tmp/linker-runtime-{os.getuid()}")
        self.scan = scan
        self.mutex = threading.RLock()
        self.fd = None
        self.mode = None
        self.references = 0
        self.pid = os.getpid()
        if os.environ.get("LINKER_RUNTIME_OWNER_PID") == str(self.pid):
            try:
                inherited = int(os.environ["LINKER_RUNTIME_LEASE_FD"])
                mode = os.environ["LINKER_RUNTIME_LEASE_MODE"]
                info = os.fstat(inherited)
                expected = (self._directory() / "mode.lock").stat()
                if mode not in {"compute", "control"} or (info.st_dev, info.st_ino) != (
                    expected.st_dev,
                    expected.st_ino,
                ):
                    raise ValueError("Inherited lease does not match the runtime lock")
                self.fd, self.mode, self.references = inherited, mode, 1
            except (KeyError, OSError, ValueError) as exc:
                raise RuntimeError("Invalid inherited runtime lease") from exc

    def _directory(self):
        self.directory.mkdir(mode=0o700, exist_ok=True)
        info = self.directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError(
                f"Runtime lock directory must be owned by this user with mode 0700: {self.directory}"
            )
        return self.directory

    def _open(self):
        fd = os.open(
            self._directory() / "mode.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600
        )
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode):
            os.close(fd)
            raise RuntimeError("Runtime lock file belongs to another user")
        return fd

    def _holders(self, legacy):
        holders = list(legacy)
        for path in self._directory().glob("owner-*.json"):
            try:
                item = json.loads(path.read_text())
                if process_start(item["pid"]) == item["start"] and not any(
                    h["pid"] == item["pid"] for h in holders
                ):
                    holders.append(item)
            except (OSError, ValueError, KeyError):
                continue
        return holders

    def status(self):
        with self.mutex:
            legacy = self.scan()
            holders = self._holders(legacy)
            if self.fd is not None:
                mode = self.mode
            else:
                fd = self._open()
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        mode = "control" if legacy else "idle"
                    except BlockingIOError:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                            mode = "control"
                        except BlockingIOError:
                            mode = "compute"
                finally:
                    os.close(fd)
            return {
                "mode": mode,
                "holders": [holder for holder in holders if holder["mode"] == mode],
                "control_allowed": mode != "compute",
                "compute_allowed": mode != "control",
            }

    def acquire(self, mode, label=""):
        if mode not in {"control", "compute"}:
            raise ValueError("Invalid runtime resource mode")
        with self.mutex:
            if os.getpid() != self.pid:
                raise RuntimeError(
                    "Do not reuse a runtime manager after fork; exec the child or create a new manager"
                )
            if self.fd is not None:
                if self.mode != mode:
                    self._busy(mode)
                self.references += 1
                return Lease(self)
            if mode == "compute" and self.scan():
                self._busy(mode)
            fd = self._open()
            try:
                fcntl.flock(fd, (fcntl.LOCK_SH if mode == "control" else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                self._busy(mode)
            try:
                # Best-effort legacy discovery; upgraded drivers use the atomic OS lock.
                if mode == "compute" and self.scan():
                    self._busy(mode)
                owner = {
                    "pid": self.pid,
                    "start": process_start(self.pid),
                    "mode": mode,
                    "label": label,
                    "created_at": time.time(),
                }
                target = self.directory / f"owner-{self.pid}.json"
                temporary = target.with_suffix(".tmp")
                temporary.write_text(json.dumps(owner))
                temporary.replace(target)
            except BaseException:
                os.close(fd)
                raise
            self.fd, self.mode, self.references = fd, mode, 1
            return Lease(self)

    def _busy(self, requested):
        if requested == "compute":
            raise ResourceBusy(
                "机械臂控制服务或其他离线进程仍在运行；请先停止臂驱动并等待现有计算完成，再开始转换。停止录制或断开网页不会停止臂驱动。"
            )
        raise ResourceBusy("离线任务正在排队或执行；请等待任务完成后再启动真机控制。")

    def release(self):
        with self.mutex:
            self.references -= 1
            if self.references == 0:
                # Never unlink mode.lock: replacing its inode would bypass live locks.
                os.close(self.fd)
                self.fd, self.mode = None, None
                (self.directory / f"owner-{self.pid}.json").unlink(missing_ok=True)

    def inherited_fds(self):
        with self.mutex:
            return (self.fd,) if self.fd is not None else ()


class Lease:
    def __init__(self, manager):
        self.manager, self.released = manager, False

    def release(self):
        with self.manager.mutex:
            if not self.released:
                self.released = True
                self.manager.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


_manager = None
_manager_lock = threading.Lock()


def resources():
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = RuntimeResources()
        return _manager


def compute_lease(label="offline processing"):
    return resources().acquire("compute", label)


def offline_operation(fn):
    @functools.wraps(fn)
    def guarded(*args, **kwargs):
        with compute_lease(fn.__name__):
            return fn(*args, **kwargs)

    return guarded


def lower_worker_priority():
    tid = threading.get_native_id()
    os.setpriority(os.PRIO_PROCESS, tid, max(10, os.getpriority(os.PRIO_PROCESS, tid)))


def inherited_fds():
    return resources().inherited_fds()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["control", "compute", "status"])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "status":
        print(json.dumps(resources().status(), ensure_ascii=False))
        return
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A command is required")
    with resources().acquire(args.mode, Path(command[0]).name):
        for fd in inherited_fds():
            os.set_inheritable(fd, True)
            os.environ["LINKER_RUNTIME_LEASE_FD"] = str(fd)
        os.environ["LINKER_RUNTIME_LEASE_MODE"] = args.mode
        os.environ["LINKER_RUNTIME_OWNER_PID"] = str(os.getpid())
        if args.mode == "compute":
            lower_worker_priority()
        os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
