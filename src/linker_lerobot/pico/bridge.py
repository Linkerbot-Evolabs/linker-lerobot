"""Owned bridge process lifecycle, shared by CLI and workbench entrypoints."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path


class PicoBridgeProcess:
    def __init__(self):
        self.process = None
        self.log_path = None
        self.error = ""

    @property
    def owned(self):
        return self.process is not None and self.process.poll() is None

    def start(self, monitor, *, tcp_port=63901, grpc_port=60061, udp_port=29888, log_path=None):
        if self.owned:
            return
        self.error = ""
        if monitor.snapshot()["bridge_running"]:
            return  # external bridge: never claim ownership
        # An occupied official PC Service is not an input bridge.
        try:
            for label, port, kind in (
                ("TCP", tcp_port, socket.SOCK_STREAM),
                ("gRPC", grpc_port, socket.SOCK_STREAM),
                ("UDP", udp_port, socket.SOCK_DGRAM),
            ):
                endpoint = f"{label} 端口 {port}"
                with socket.socket(socket.AF_INET, kind) as probe:
                    if kind == socket.SOCK_STREAM:
                        # Match the servers: TIME_WAIT from the previous bridge
                        # must not look like a competing live process.
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    probe.bind(("0.0.0.0", port))
                    if kind == socket.SOCK_STREAM:
                        # Reusable bind alone can succeed beside another socket;
                        # verify that we could actually become the listener.
                        probe.listen(1)
        except OSError as exc:
            # Give DDS discovery a chance to identify an already-running bridge.
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if monitor.snapshot()["bridge_running"]:
                    return
                time.sleep(0.05)
            self.error = f"Pico {endpoint} 不可用且未发现对应 bridge；请检查官方 PC Service 或其他进程: {exc}"
            raise RuntimeError(self.error) from exc
        command = [
            sys.executable,
            "-m",
            "linker_lerobot.scripts.pico_bridge",
            "--tcp-port",
            str(tcp_port),
            "--grpc-port",
            str(grpc_port),
            "--udp-port",
            str(udp_port),
            "--ros-args",
            "-r",
            f"pico/state:={monitor.key[0]}",
            "-r",
            f"pico/input_status:={monitor.key[1]}",
        ]
        stream = None
        try:
            if log_path:
                self.log_path = Path(log_path)
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                stream = self.log_path.open("ab")
            self.process = subprocess.Popen(
                command, stdout=stream, stderr=subprocess.STDOUT if stream else None
            )
        finally:
            if stream:
                stream.close()
        try:
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"Pico bridge 启动失败，退出码 {self.process.returncode}；请查看日志")
                if monitor.snapshot()["bridge_running"]:
                    return
                time.sleep(0.05)
            raise RuntimeError("Pico bridge 诊断启动超时；请检查 ROS domain 和日志")
        except Exception as exc:
            self.error = str(exc)
            self.stop()
            raise

    def stop(self):
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)

    def snapshot(self):
        return {
            "owned": self.owned,
            "exit_code": self.process.poll() if self.process else None,
            "error": self.error,
            "log_path": str(self.log_path) if self.log_path else None,
        }

    def log_tail(self):
        if not self.log_path or not self.log_path.is_file():
            return ""
        with self.log_path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 12000))
            return stream.read().decode("utf-8", errors="replace")
