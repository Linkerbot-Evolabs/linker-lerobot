"""Cooperative cancellation for the standalone pose CLI; owns no ROS or hardware.

Keep this guard outside the device context manager. Normal operation calls
``check()``; cancellation/hold cleanup deliberately does not, so repeated signals
cannot interrupt the stop handshake or destroy its ROS clients prematurely.
"""

from __future__ import annotations

import signal
import threading


class PoseCancelled(KeyboardInterrupt):
    """A requested process interruption, raised at a normal control-loop boundary."""

    def __init__(self, signum: int | None):
        self.signum = signum
        name = signal.Signals(signum).name if signum is not None else "cancellation request"
        super().__init__(f"Pose operation cancelled by {name}")


class PoseCancellation:
    """Keep SIGINT/SIGTERM cooperative until device cleanup has completed."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.signum: int | None = None
        self._previous: dict | None = None

    def __enter__(self) -> PoseCancellation:
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Pose cancellation signals must be managed by the process main thread")
        if self._previous is not None:
            raise RuntimeError("Pose cancellation guard is already active")
        previous = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
        installed = []
        try:
            for signum in previous:
                signal.signal(signum, self._request)
                installed.append(signum)
        except BaseException:
            for signum in installed:
                signal.signal(signum, previous[signum])
            raise
        self._previous = previous
        return self

    def _request(self, signum, _frame) -> None:
        # Record the first request before setting the Event: a repeated signal
        # must neither raise during cleanup nor re-enter Event.set's lock.
        if self.signum is None:
            self.signum = signum
            self.event.set()

    def check(self) -> None:
        if self.event.is_set():
            raise PoseCancelled(self.signum)

    def __exit__(self, *_exc) -> None:
        previous, self._previous = self._previous, None
        if previous is not None:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
