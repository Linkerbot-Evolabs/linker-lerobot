"""Event-loop watchdog: capture every thread's stack when the workbench stalls.

The workbench runs ROS/DDS and camera work on worker threads while the HTTP
server shares the process.  If a request handler leaves the event loop waiting on
a lock one of those threads holds, the server stops accepting connections and
writes no further log lines: from the outside the UI looks dead while the
process is still alive.  ptrace is restricted on the workstation, so no debugger
can be attached after the fact — the dump goes to a file under the data root
instead, and SIGUSR1 dumps stacks on demand.
"""

from __future__ import annotations

import asyncio
import faulthandler
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import IO

from linker_lerobot.data import DEFAULT_DATA_ROOT

logger = logging.getLogger(__name__)

WATCHDOG_ENV = "LINKER_LOOP_WATCHDOG"
DUMP_DIR_ENV = "LINKER_HANG_DUMP_DIR"

# A healthy loop answers within the probe interval, so silence this long means
# blocked rather than busy.
STALL_THRESHOLD_S = 10.0
PROBE_INTERVAL_S = 1.0
# While the loop stays stuck, keep dumping: a freeze that deepens (threads still
# piling up) then shows up in the later dump instead of only the first one.
REPEAT_INTERVAL_S = 30.0

_WATCHDOG: LoopWatchdog | None = None
_SIGNAL_DUMP: Path | None = None
_SIGNAL_HANDLE: IO[str] | None = None
# When a server instance last announced startup in this process, if ever.  The
# launcher asks whether a server started *after its own call began*, so a process
# that served earlier (a test hosting the app in-process) cannot make a stubbed
# launch take the exit path and lose the caller.
_SERVING_AT: float | None = None


def note_serving() -> None:
    """Record that an ASGI server announced startup here (called by the app)."""
    global _SERVING_AT
    _SERVING_AT = time.monotonic()


def serving_since(started_at: float) -> bool:
    """True when a server started in this process at or after ``started_at``."""
    return _SERVING_AT is not None and started_at <= _SERVING_AT


def hang_dump_dir(data_root: Path | str | None = None) -> Path:
    """Where hang dumps go: $LINKER_HANG_DUMP_DIR, else ``<data root>/logs``."""
    override = os.environ.get(DUMP_DIR_ENV)
    if override:
        return Path(override).expanduser()
    root = Path(data_root).expanduser() if data_root else DEFAULT_DATA_ROOT
    return root / "logs"


def dump_all_threads(path: Path, note: str = "") -> Path | None:
    """Append every thread's Python stack to ``path``; never raises."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            note = f"{datetime.now().isoformat(timespec='seconds')} {note}".rstrip()
            handle.write(f"===== {note} =====\n")
            handle.flush()
            faulthandler.dump_traceback(file=handle, all_threads=True)
            handle.write("\n")
        return path
    except Exception:  # noqa: BLE001 - diagnostics must never take the server down
        logger.exception("could not write thread dump to %s", path)
        return None


def enable_signal_dump(directory: Path) -> Path | None:
    """Dump all thread stacks on ``kill -USR1 <pid>``, into ``directory``.

    Fatal signals (SIGSEGV and friends) dump to stderr as usual.  Idempotent: the
    first call wins, so a reloaded worker does not stack handlers.  Call from the
    main thread.
    """
    global _SIGNAL_DUMP, _SIGNAL_HANDLE
    if _SIGNAL_DUMP is not None:
        return _SIGNAL_DUMP
    faulthandler.enable()
    path = Path(directory) / "hang-signal.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # faulthandler writes from a signal handler, so it needs a handle that
        # stays open for the life of the process.
        handle = path.open("a", encoding="utf-8")
        faulthandler.register(signal.SIGUSR1, file=handle, all_threads=True, chain=False)
    except Exception:  # noqa: BLE001
        logger.exception("could not arm SIGUSR1 stack dumps in %s", directory)
        return None
    _SIGNAL_DUMP, _SIGNAL_HANDLE = path, handle
    logger.info("SIGUSR1 stack dumps armed: kill -USR1 %d >> %s", os.getpid(), path)
    return path


class LoopWatchdog:
    """Watch the event loop from a plain thread and dump stacks when it stops."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        dump_dir: Path | str | None = None,
        *,
        threshold_s: float = STALL_THRESHOLD_S,
        probe_interval_s: float = PROBE_INTERVAL_S,
        repeat_interval_s: float = REPEAT_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
        dump: Callable[..., Path | None] = dump_all_threads,
    ) -> None:
        self._loop = loop
        self.dump_dir = Path(dump_dir) if dump_dir else hang_dump_dir()
        self._threshold_s = threshold_s
        self._probe_interval_s = probe_interval_s
        self._repeat_interval_s = repeat_interval_s
        self._clock = clock
        self._dump = dump
        self._beat_at = clock()
        self._stalled_since: float | None = None
        self._last_dump_at = 0.0
        self._dump_path: Path | None = None
        self._task: asyncio.Task | None = None
        self._thread: threading.Thread | None = None
        self._stopped = threading.Event()

    def start(self) -> None:
        self._task = self._loop.create_task(self._beat())
        self._thread = threading.Thread(target=self._watch, name="linker-loop-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _beat(self) -> None:
        while True:
            self._beat_at = self._clock()
            await asyncio.sleep(self._probe_interval_s)

    def _watch(self) -> None:
        while not self._stopped.wait(self._probe_interval_s):
            self.tick()

    def tick(self, now: float | None = None) -> Path | None:
        """One decision step; separated from the thread so tests can drive it."""
        now = self._clock() if now is None else now
        lag = now - self._beat_at
        if lag < self._threshold_s:
            if self._stalled_since is not None:
                logger.error(
                    "Event loop resumed after %.1fs stalled; stacks: %s",
                    now - self._stalled_since,
                    self._dump_path,
                )
                self._stalled_since = None
                self._dump_path = None
            return None
        if self._stalled_since is None:
            self._stalled_since = self._beat_at
            # One file per process: a freeze that happens twice in the same
            # second would otherwise mix two episodes under the same name.
            self._dump_path = self.dump_dir / f"hang-{os.getpid()}.log"
        if now - self._last_dump_at < self._repeat_interval_s:
            return None
        self._last_dump_at = now
        note = f"event loop stalled {lag:.1f}s (pid {os.getpid()}, threshold {self._threshold_s:.0f}s)"
        logger.error("%s; thread stacks -> %s", note, self._dump_path)
        return self._dump(self._dump_path, note=note)


def watchdog_from_env(
    loop: asyncio.AbstractEventLoop, data_root: Path | str | None = None
) -> LoopWatchdog | None:
    """Arm the watchdog when the launcher asked for it (see ``linker-lerobot-ui``)."""
    global _WATCHDOG
    if os.environ.get(WATCHDOG_ENV, "0") != "1":
        return None
    if os.environ.get("PYTEST_CURRENT_TEST"):  # a test called the launcher
        return None
    if _WATCHDOG is not None:
        return _WATCHDOG
    directory = hang_dump_dir(data_root)
    enable_signal_dump(directory)
    watchdog = LoopWatchdog(loop, directory)
    watchdog.start()
    _WATCHDOG = watchdog
    logger.info(
        "Event loop watchdog armed (stall > %.0fs); dumps -> %s", STALL_THRESHOLD_S, watchdog.dump_dir
    )
    return watchdog
