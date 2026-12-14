"""Hang diagnostics: a stalled event loop must leave a stack dump behind.

The workbench froze in the field with every thread parked on a lock and no way to
attach a debugger, so the watchdog and the SIGUSR1 hook are the only evidence
path; these tests pin the decisions that make a dump happen.
"""

import asyncio
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from linker_lerobot.web import watchdog


def test_dump_all_threads_writes_every_stack(tmp_path):
    path = watchdog.dump_all_threads(tmp_path / "logs" / "hang-test.log", note="unit test")

    assert path is not None and path.is_file()
    text = path.read_text()
    assert "unit test" in text
    # Which thread faulthandler labels "Current" varies with the process (a busy
    # test runner labels the blocks "Thread"), so assert on the frames instead:
    # real Python stacks, not an empty or truncated notice.
    assert re.search(r"thread 0x[0-9a-f]+ \(most recent call first\)", text, re.IGNORECASE)
    assert 'File "' in text and "line " in text
    # Repeated dumps append rather than truncate the earlier evidence.
    watchdog.dump_all_threads(path, note="second")
    assert "unit test" in path.read_text() and "second" in path.read_text()


def test_dump_all_threads_never_raises_on_an_unwritable_target(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")

    assert watchdog.dump_all_threads(blocker / "hang.log", note="x") is None


def test_signal_dump_is_armed_once(tmp_path, monkeypatch):
    registered = []
    monkeypatch.setattr(watchdog, "_SIGNAL_DUMP", None)
    monkeypatch.setattr(watchdog, "_SIGNAL_HANDLE", None)
    monkeypatch.setattr(watchdog.faulthandler, "register", lambda *a, **kw: registered.append((a, kw)))

    first = watchdog.enable_signal_dump(tmp_path)
    second = watchdog.enable_signal_dump(tmp_path)

    assert first == second == tmp_path / "hang-signal.log"
    assert len(registered) == 1
    ((args, kwargs),) = registered
    assert args[0] == signal.SIGUSR1 and kwargs["all_threads"] is True


def watchdog_with(tmp_path, *, threshold_s=10.0, repeat_interval_s=30.0, clock=None):
    dumps = []

    def dump(path, note=""):
        dumps.append((path, note))
        return path

    instance = watchdog.LoopWatchdog(
        loop=None,  # tick() is driven by hand here
        dump_dir=tmp_path,
        threshold_s=threshold_s,
        repeat_interval_s=repeat_interval_s,
        clock=clock or time.monotonic,
        dump=dump,
    )
    return instance, dumps


def test_tick_ignores_a_responsive_loop(tmp_path):
    wd, dumps = watchdog_with(tmp_path)
    wd._beat_at = 100.0

    assert wd.tick(now=105.0) is None
    assert dumps == []


def test_tick_dumps_once_then_respects_the_repeat_interval(tmp_path):
    wd, dumps = watchdog_with(tmp_path, threshold_s=10.0, repeat_interval_s=30.0)
    wd._beat_at = 100.0

    first = wd.tick(now=111.0)
    assert first is not None and first.name == f"hang-{os.getpid()}.log" and first.parent == tmp_path
    assert "stalled 11.0s" in dumps[0][1]

    assert wd.tick(now=120.0) is None  # still stuck, but no new file yet
    assert len(dumps) == 1

    assert wd.tick(now=142.0) is not None  # past the repeat interval
    assert len(dumps) == 2


def test_tick_reports_recovery_and_reopens_a_fresh_episode(tmp_path):
    wd, dumps = watchdog_with(tmp_path)
    wd._beat_at = 100.0

    stalled_path = wd.tick(now=111.0)
    assert wd.tick(now=112.0) is None
    assert wd._stalled_since is not None

    wd._beat_at = 113.0  # the beat coroutine ran again: the loop answered
    assert wd.tick(now=113.2) is None
    assert wd._stalled_since is None and wd._dump_path is None

    wd._beat_at = 200.0
    second = wd.tick(now=230.0)
    # A second episode appends to the same per-process file, under its own header.
    assert second == stalled_path and len(dumps) == 2
    assert dumps[1][1] != dumps[0][1]


def test_watchdog_dumps_when_a_running_loop_is_blocked(tmp_path):
    """End to end: block the loop thread and the watcher thread must notice."""
    loop = asyncio.new_event_loop()
    runner = threading.Thread(target=loop.run_forever, daemon=True)
    runner.start()
    dumps = []
    wd = watchdog.LoopWatchdog(
        loop,
        tmp_path,
        threshold_s=0.2,
        probe_interval_s=0.02,
        repeat_interval_s=5.0,
        dump=lambda path, note="": dumps.append((path, note)) or path,
    )
    wd.start()
    try:
        time.sleep(0.1)  # let the beat task get going
        loop.call_soon_threadsafe(time.sleep, 0.5)  # the loop is now unresponsive
        deadline = time.monotonic() + 5.0
        while not dumps and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        wd.stop()
        loop.call_soon_threadsafe(loop.stop)
        runner.join(2.0)
        loop.close()

    assert dumps, "a blocked loop must produce a dump"
    assert "stalled" in dumps[0][1]


def test_watchdog_from_env_is_off_unless_the_launcher_asks(tmp_path, monkeypatch):
    monkeypatch.delenv(watchdog.WATCHDOG_ENV, raising=False)
    monkeypatch.setattr(watchdog, "_WATCHDOG", None)

    assert watchdog.watchdog_from_env(None, tmp_path) is None


def test_hang_dump_dir_prefers_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(watchdog.DUMP_DIR_ENV, str(tmp_path / "dumps"))
    assert watchdog.hang_dump_dir() == tmp_path / "dumps"

    monkeypatch.delenv(watchdog.DUMP_DIR_ENV)
    assert watchdog.hang_dump_dir(tmp_path) == tmp_path / "logs"


def test_watchdog_from_env_starts_once_and_arms_the_signal_dump(tmp_path, monkeypatch):
    monkeypatch.setenv(watchdog.WATCHDOG_ENV, "1")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # simulate a real server
    monkeypatch.setenv(watchdog.DUMP_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(watchdog, "_WATCHDOG", None)
    armed = []
    monkeypatch.setattr(watchdog, "enable_signal_dump", lambda directory: armed.append(directory))
    built = []

    class FakeWatchdog:
        def __init__(self, loop, dump_dir):
            self.dump_dir = Path(dump_dir)
            built.append(self)

        def start(self):
            self.started = True

    monkeypatch.setattr(watchdog, "LoopWatchdog", FakeWatchdog)

    first = watchdog.watchdog_from_env(None, tmp_path)
    second = watchdog.watchdog_from_env(None, tmp_path)

    assert first is second is built[0] and built[0].started is True
    assert len(built) == 1 and armed == [tmp_path]


def test_launcher_keeps_its_return_path_when_uvicorn_is_stubbed(monkeypatch):
    """main() must return, not os._exit, when nothing actually served.

    The transport test calls main() inside this process; forcing the exit there
    killed the whole test run instead of failing one test.
    """
    import uvicorn

    from linker_lerobot.scripts import ui

    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: None)
    # Earlier in this process the app already served (a TestClient test), which is
    # exactly the state that used to take the exit path here.
    monkeypatch.setattr(watchdog, "_SERVING_AT", time.monotonic() - 1.0)
    monkeypatch.setattr(ui, "_exit_now", lambda code: pytest.fail("must not end the calling process"))

    assert ui.main(["--ros-transport", "system"]) == 0


def test_launcher_leaves_at_once_once_a_server_ran(tmp_path):
    """The other half: after a real serve, lingering non-daemon threads must not
    keep the process (and its port) alive — so the exit is not a normal return."""
    program = "\n".join(
        [
            "import threading",
            "import uvicorn",
            "from linker_lerobot.scripts import ui",
            "from linker_lerobot.web import watchdog",
            # A thread that never ends: a normal interpreter exit would wait for it.
            "threading.Thread(target=threading.Event().wait, daemon=False).start()",
            "def run(*args, **kwargs):",
            "    watchdog.note_serving()",
            "uvicorn.run = run",
            f"raise SystemExit(ui.main(['--data-root', {str(tmp_path)!r}]))",
        ]
    )

    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=120)

    assert done.returncode == 0, done.stderr
