"""Background polling of the Linker ETG gloves and G7→O6 retargeting.

Owned by the web app (``AppState.glove``) and opened **lazily**, only while an
operator has the glove channel switched on in the pose editor.  Nothing here is
touched when a session starts, so data collection never depends on a glove being
plugged in.

Threading contract from the vendor documentation: one handle per glove, and both
handles polled alternately in a *single* loop — not one thread per glove.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from linker_lerobot.glove import sdk
from linker_lerobot.glove.paths import SIDES, GloveUnavailable
from linker_lerobot.glove.retarget import GloveRetargeter, Retargeted

logger = logging.getLogger(__name__)

POLL_INTERVAL_S = 0.008  # ~120 Hz device cadence
STALE_S = 0.5
LOW_CONFIDENCE = 0.5
# A pulled USB cable keeps returning an error on every poll.  Retire the side
# after this many consecutive failures instead of retrying a dead handle forever.
MAX_CONSECUTIVE_ERRORS = 60  # ~0.5 s at the 8 ms cadence
# Measured on hardware: the vendor runtime can stop producing solved frames while
# ``poll`` keeps returning OK/NO_UPDATE, so nothing looks broken.  Reopen the
# handle when no sample has been published for this long, bounded per open().
RECOVER_AFTER_S = 3.0
MAX_RECOVERIES = 3


@dataclass
class Sample:
    """Latest accepted frame for one side."""

    seq: int
    timestamp_ns: int
    monotonic: float
    positions: np.ndarray
    clamped: bool
    confidence: list[float] | None

    def public(self) -> dict:
        return {
            "seq": self.seq,
            "positions": [float(v) for v in self.positions],
            "clamped": self.clamped,
            "confidence": self.confidence,
        }


@dataclass
class SideState:
    connected: bool = False
    port: str | None = None
    error: str = ""
    fault: str = ""
    sample: Sample | None = None
    hz: float = 0.0
    errors: int = 0
    recoveries: int = 0
    last_recover: float = 0.0
    opened_at: float = 0.0
    _count: int = 0
    _window_start: float = field(default_factory=time.monotonic)


class GloveService:
    """Process-wide singleton; safe to call ``open``/``close`` from any thread."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handles: dict[str, sdk.Handle] = {}
        self._retargeters: dict[str, GloveRetargeter] = {}
        self._states: dict[str, SideState] = {side: SideState() for side in SIDES}
        self._last_error = ""
        self._fake = False
        self._pr_pulse = False

    # -- lifecycle ---------------------------------------------------------
    @property
    def opened(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def open(self, sides: list[str] | tuple[str, ...] = SIDES) -> None:
        """Start polling the requested gloves. Idempotent; raises if one is absent.

        **Additive**: sides that are already open are left alone, so two editors
        authoring the left and right hand do not close each other's device.
        """
        requested = [side for side in SIDES if side in sides]
        if not requested:
            raise ValueError("至少需要一只手套（left/right）")
        with self._lock:
            if all(side in self._handles for side in requested):
                return
            errors: list[str] = []
            self._fake = sdk.fake_mode()
            for side in requested:
                if side in self._handles:
                    continue
                state = self._states[side]
                state.error = ""
                state.fault = ""
                state.errors = 0
                state.recoveries = 0
                state.last_recover = 0.0
                try:
                    if self._fake:
                        from linker_lerobot.glove.fake import FakeHandle

                        handle = FakeHandle(side)
                        retargeter = FakeRetargeter(side)
                    else:
                        handle = sdk.Handle(side)
                        retargeter = GloveRetargeter(side)
                except GloveUnavailable as exc:
                    state.connected = False
                    state.error = str(exc)
                    errors.append(f"{side}: {exc}")
                    continue
                self._handles[side] = handle
                self._retargeters[side] = retargeter
                state.connected = True
                state.port = getattr(handle, "port", None)
                state.opened_at = time.monotonic()
            if len(self._handles) == 2 and not self._pr_pulse:
                sdk.set_pr_pulse(True)
                self._pr_pulse = True
            self._last_error = "；".join(errors)
            # Start the loop before raising: a half-success (one hand open, one absent)
            # must still stream the hand that did open.
            if self._handles and not self.opened:
                self._stop.clear()
                self._thread = threading.Thread(target=self._run, name="linker-glove", daemon=True)
                self._thread.start()
            if errors:
                # The caller asked for a glove it does not have; say so even if the
                # other hand opened, or the editor would claim a working channel.
                if not self._handles:
                    self._close_locked()
                raise GloveUnavailable(self._last_error)

    def close(self, sides: list[str] | tuple[str, ...] | None = None) -> None:
        """Release every glove, or only ``sides`` (so two editors cannot fight)."""
        with self._lock:
            if sides is None:
                self._close_locked()
                return
            for side in SIDES:
                if side in sides and side in self._handles:
                    self._close_side_locked(side)
            if not self._handles:
                self._close_locked()

    def close_side(self, side: str) -> None:
        """Retire one side (used when a handle stops answering) and keep the rest."""
        with self._lock:
            self._close_side_locked(side)

    def _close_side_locked(self, side: str) -> None:
        handle = self._handles.pop(side, None)
        retargeter = self._retargeters.pop(side, None)
        for resource, what in ((handle, "glove"), (retargeter, "retargeter")):
            if resource is not None:
                try:
                    resource.close()
                except Exception:  # noqa: BLE001 - teardown must not mask the first error
                    logger.exception("closing %s %s failed", side, what)
        state = self._states[side]
        state.connected = False
        state.port = None
        state.sample = None
        state.hz = 0.0
        state.errors = 0
        state._count = 0
        state._window_start = time.monotonic()

    def _close_locked(self) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        for side in list(self._handles):
            self._close_side_locked(side)
        # ``reset_pr_pulse`` is process-global; it must run even when the caller is
        # the polling thread (which skips the join), so guard on the flag that open()
        # set rather than on the thread reference.
        if self._pr_pulse:
            self._pr_pulse = False
            sdk.reset_pr_pulse()

    # -- polling -----------------------------------------------------------
    def _run(self) -> None:
        # Handles can be added after this thread starts (a second editor opening the
        # other hand), so frames are allocated lazily rather than pinned up front.
        frames: dict[str, sdk.HhSdkFrame] = {}
        while not self._stop.is_set():
            if not self._handles:
                # Every side was retired (cable pulled): nothing left to poll.
                break
            started = time.monotonic()
            for side, handle in list(self._handles.items()):
                if self._stop.is_set():
                    break
                frame = frames.get(side)
                if frame is None:
                    frame = frames[side] = sdk.HhSdkFrame()
                self._poll_once(side, handle, frame)
                self._maybe_recover(side)
            remaining = POLL_INTERVAL_S - (time.monotonic() - started)
            if remaining > 0:
                self._stop.wait(remaining)
        with self._lock:
            if threading.current_thread() is self._thread:
                self._thread = None
            if not self._handles and self._pr_pulse:
                self._pr_pulse = False
                sdk.reset_pr_pulse()

    def _poll_once(self, side: str, handle: sdk.Handle, frame: sdk.HhSdkFrame) -> None:
        state = self._states[side]
        try:
            code = handle.poll(frame)
        except Exception as exc:  # noqa: BLE001 - a dead handle must not kill the loop
            self._note_error(side, state, f"读取失败: {exc}")
            return
        if code != sdk.OK:
            self._note_error(side, state, f"读取返回错误 {code}")
            return
        status = int(frame.status)
        if status == sdk.STATUS_NO_UPDATE:
            return
        if status in (sdk.STATUS_UNSTABLE, sdk.STATUS_NO_SIGNAL):
            # Hold the previous sample: never publish a frame the solver rejected.
            state.errors = 0
            state.fault = "这一拍没有得到可用解" if status == sdk.STATUS_UNSTABLE else "手指没有跟上手势"
            return
        positions = np.array([[frame.pos_m[i][j] for j in range(3)] for i in range(sdk.JOINT_COUNT)])
        quats = np.array([[frame.quat_wxyz[i][j] for j in range(4)] for i in range(sdk.JOINT_COUNT)])
        retargeter = self._retargeters.get(side)
        if retargeter is None:
            return
        try:
            result: Retargeted = retargeter.retarget(positions, quats, int(frame.timestamp_ns))
        except ValueError as exc:
            state.fault = str(exc)
            return
        confidence = handle.confidence()
        state.errors = 0
        state.fault = ""
        state.sample = Sample(
            seq=int(frame.seq),
            timestamp_ns=int(frame.timestamp_ns),
            monotonic=time.monotonic(),
            positions=result.positions,
            clamped=result.clamped,
            confidence=None if confidence is None else [float(v) for v in confidence],
        )
        self._count(side, state)

    def _note_error(self, side: str, state: SideState, message: str) -> None:
        """Count a hard failure and retire the side once it is clearly gone.

        The vendor library keeps returning an error on a pulled cable forever, so
        without this the loop spins on a dead handle and never clears the switch.
        """
        state.fault = message
        state.errors += 1
        if state.errors < MAX_CONSECUTIVE_ERRORS:
            return
        state.error = f"{message}（已停止读取，请检查连接后重新开启）"
        logger.warning("retiring %s glove after %d consecutive errors", side, state.errors)
        self.close_side(side)

    def _maybe_recover(self, side: str) -> None:
        """Reopen a handle that is alive but has stopped publishing frames.

        Measured on hardware: ``poll`` can keep returning OK/``NO_UPDATE`` while the
        vendor runtime no longer produces solutions.  Nothing is faulted, so only
        the absence of new samples reveals it.  Without this the editor sits at a
        frozen ``hz`` and every gesture silently fails.
        """
        state = self._states[side]
        sample = state.sample
        if not state.connected or state.errors:
            return
        now = time.monotonic()
        # A fresh handle publishes within a fraction of a second; if it never does,
        # ``sample`` stays None and the reopen timer keeps running.
        last_evidence = sample.monotonic if sample is not None else state.opened_at
        if now - last_evidence < RECOVER_AFTER_S:
            return
        if now - state.last_recover < RECOVER_AFTER_S:
            return
        state.last_recover = now
        if state.recoveries >= MAX_RECOVERIES:
            state.error = "手套长时间没有新数据，已停止读取；请检查供电和连接后重新开启"
            logger.warning("giving up on %s glove after %d reopen attempts", side, state.recoveries)
            self.close_side(side)
            return
        state.recoveries += 1
        logger.warning("reopening %s glove: no sample for %.1f s", side, now - last_evidence)
        self._reopen(side)

    def _reopen(self, side: str) -> None:
        """Replace one side's handle. Runs on the polling thread."""
        with self._lock:
            if side not in self._handles:
                return
            # Release the port before recreating: probing an open port fails.
            self._close_side_locked(side)
            state = self._states[side]
            try:
                if self._fake:
                    from linker_lerobot.glove.fake import FakeHandle

                    handle = FakeHandle(side)
                    retargeter = FakeRetargeter(side)
                else:
                    handle = sdk.Handle(side)
                    retargeter = GloveRetargeter(side)
            except GloveUnavailable as exc:
                state.error = f"{exc}（自动重连失败，请检查连接后重新开启）"
                return
            self._handles[side] = handle
            self._retargeters[side] = retargeter
            state.connected = True
            state.port = getattr(handle, "port", None)
            state.fault = ""
            state.errors = 0
            state.opened_at = time.monotonic()

    @staticmethod
    def _count(side: str, state: SideState) -> None:
        state._count += 1
        now = time.monotonic()
        elapsed = now - state._window_start
        if elapsed >= 1.0:
            state.hz = state._count / elapsed
            state._count = 0
            state._window_start = now

    # -- reads -------------------------------------------------------------
    def snapshot(self, side: str) -> dict | None:
        state = self._states.get(side)
        if state is None or not state.connected or state.sample is None:
            return None
        sample = state.sample
        age = time.monotonic() - sample.monotonic
        if age > STALE_S:
            return None
        payload = sample.public()
        payload["age_s"] = age
        payload["hz"] = state.hz
        return payload

    def status(self) -> dict:
        from linker_lerobot.glove.paths import is_calibrated

        sides = {}
        for side, state in self._states.items():
            sample = state.sample
            low = False
            if sample is not None and sample.confidence:
                low = min(sample.confidence[:5]) < LOW_CONFIDENCE
            age = None if sample is None else time.monotonic() - sample.monotonic
            sides[side] = {
                "connected": state.connected,
                "port": state.port,
                "fault": state.fault,
                "error": state.error,
                # A frozen value would read as "working" long after the stream died.
                "hz": 0.0 if age is None or age > 1.0 else round(state.hz, 1),
                "low_confidence": low,
                "fresh": self.snapshot(side) is not None,
                # Without a profile the vendor runtime still streams, but fingers
                # "barely move" — surface it instead of letting it look broken.
                "calibrated": is_calibrated(side),
            }
        return {
            "available": self._installed(),
            "opened": self.opened,
            "fake": self._fake,
            "sides": sides,
            "error": self._last_error,
        }

    def _installed(self) -> bool:
        from linker_lerobot.glove.paths import hand_runtime_lib

        try:
            return hand_runtime_lib().is_file()
        except GloveUnavailable:
            return False


class FakeRetargeter:
    """Deterministic stand-in so the UI and tests run without hardware."""

    def __init__(self, side: str) -> None:
        import numpy as np

        from linker_lerobot.robots.hand import joint_tables

        self.side = side
        self._names = joint_tables.joint_names("o6", side)
        self._lower, self._upper = joint_tables.limits("o6", side)
        self._phase = np.linspace(0.0, np.pi, len(self._names))

    def retarget(self, pos_m, quat_wxyz, timestamp_ns: int = 0) -> Retargeted:
        import numpy as np

        signal = float(np.mean(np.linalg.norm(np.asarray(pos_m, dtype=float), axis=1)))
        blend = 0.5 + 0.5 * np.sin(signal * 40.0)
        positions = self._lower + (self._upper - self._lower) * blend * (0.5 + 0.5 * np.sin(self._phase))
        return Retargeted(
            positions=positions, clamped=False, raw=dict(zip(self._names, positions, strict=True))
        )

    def close(self) -> None:
        return None


_SERVICE: GloveService | None = None
_SERVICE_LOCK = threading.Lock()


def service() -> GloveService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = GloveService()
        return _SERVICE
