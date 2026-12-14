#!/usr/bin/env python3
"""Serialize native CI runtime across repositories and terminate its entire process group."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

# Deliberately shared across runner users; opened with O_NOFOLLOW and O_EXCL.
DEFAULT_LOCK = "/tmp/linker-native-ci.lock"  # nosec B108


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-file", type=Path, default=os.environ.get("LINKER_CI_LOCK_FILE", DEFAULT_LOCK))
    parser.add_argument("--lock-timeout", type=float, default=1800)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required after --")

    # Open existing locks without O_CREAT: Linux protected_regular otherwise blocks
    # cooperating runner accounts from sharing a world-writable lock in /tmp.
    previous_umask = os.umask(0)
    try:
        try:
            created = os.open(args.lock_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
        except FileExistsError:
            pass
        else:
            os.close(created)
    finally:
        os.umask(previous_umask)
    lock_fd = os.open(args.lock_file, os.O_RDWR | os.O_NOFOLLOW)
    with os.fdopen(lock_fd, "r+") as lock:
        print(f"Waiting for native CI runtime lock: {args.lock_file}", flush=True)
        deadline = time.monotonic() + args.lock_timeout
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    parser.exit(1, "Timed out waiting for native CI runtime lock\n")
                time.sleep(0.1)
        env = os.environ.copy()
        # The two domains are reserved for all jobs protected by this host lock.
        # Unit tests and browser mocks deliberately use different domains.
        env.update(ROS_LOCALHOST_ONLY="1", LINKER_TEST_ROS_DOMAIN_ID="89", LINKER_MOCK_ROS_DOMAIN_ID="91")
        env["ROS_DOMAIN_ID"] = env["LINKER_TEST_ROS_DOMAIN_ID"]
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", int(env.get("LINKER_E2E_PORT", "0"))))
            env["LINKER_E2E_PORT"] = str(sock.getsockname()[1])
        with tempfile.TemporaryDirectory(prefix="linker-ci-") as runtime:
            env.setdefault("LINKER_E2E_DATA_ROOT", str(Path(runtime) / "data"))
            env.setdefault("E2E_OUTPUT_DIR", str(Path(runtime) / "training"))
            env["LINKER_CI_RUNTIME"] = runtime
            print(f"Native CI runtime: {runtime}, web port {env['LINKER_E2E_PORT']}", flush=True)
            process = subprocess.Popen(command, env=env, start_new_session=True, pass_fds=(lock.fileno(),))

            def forward(signum, _frame):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signum)

            def cancel(signum, frame):
                forward(signum, frame)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    forward(signal.SIGKILL, None)

            previous_handlers = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
            try:
                code = process.wait()
            finally:
                # Reap stray backend/sensor children before allowing another job to
                # reuse the reserved domains; normal command teardown already exits.
                forward(signal.SIGKILL, None)
                for sig, handler in previous_handlers.items():
                    signal.signal(sig, handler)
            return code if code >= 0 else 128 - code


if __name__ == "__main__":
    raise SystemExit(main())
