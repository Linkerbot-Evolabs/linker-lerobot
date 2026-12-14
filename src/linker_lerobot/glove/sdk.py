"""ctypes bindings for ``hand_sdk.h`` (Humanhand G7 glove runtime).

The library owns the serial port and runs its own solver thread; the caller polls
for the latest solved frame.  One handle per glove, one polling thread total —
the SDK documents that two handles must be polled alternately in the *same*
loop rather than each on its own thread.

Struct layouts are asserted at import time against the ``static_assert``s in the
vendor header, so a silent ABI change fails loudly instead of reading garbage.
"""

from __future__ import annotations

import ctypes
import glob
import threading
import time
from pathlib import Path

import numpy as np

from linker_lerobot.glove.paths import GloveUnavailable, hand_lib_dir, hand_runtime_lib, state_dir

JOINT_COUNT = 21
COIL_COUNT = 6

STATUS_OK = 0
STATUS_NO_UPDATE = 1
STATUS_NO_SIGNAL = 2
STATUS_UNSTABLE = 3

OK = 0

HAND_AUTO = 0
HAND_LEFT = 1
HAND_RIGHT = 2
HAND_ID = {"left": HAND_LEFT, "right": HAND_RIGHT}

DEFAULT_BAUD = 921600
PORT_PREFIXES = ("ttyACM", "ttyUSB", "ttyCH343USB")
DISCOVERY_TTL_S = 2.0

_DISCOVERY: tuple[dict[str, str] | None, float] = (None, 0.0)
_DISCOVERY_LOCK = threading.Lock()


class HhSdkConfig(ctypes.Structure):
    _fields_ = [
        ("serial_port", ctypes.c_char_p),
        ("baud", ctypes.c_int),
        ("hand", ctypes.c_int),
        ("profile_path", ctypes.c_char_p),
        ("cache_dir", ctypes.c_char_p),
    ]


class HhSdkFrame(ctypes.Structure):
    # ``float pos_m[21][3]`` is 21 rows of 3 floats: (c_float * 3) * 21.  The
    # reversed nesting has the same total size, so only the element-stride
    # assertion below catches it — and a transposed frame still "reads fine".
    _fields_ = [
        ("timestamp_ns", ctypes.c_int64),
        ("seq", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("pos_m", (ctypes.c_float * 3) * JOINT_COUNT),
        ("quat_wxyz", (ctypes.c_float * 4) * JOINT_COUNT),
        ("_pad", ctypes.c_uint8 * 4),
    ]


_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None


def _assert_layout() -> None:
    expected = {
        "HhSdkFrame": (HhSdkFrame, 608, {"pos_m": 16, "quat_wxyz": 268}),
    }
    for name, (struct, size, offsets) in expected.items():
        got = ctypes.sizeof(struct)
        if got != size:
            raise GloveUnavailable(f"{name} 大小 {got} != {size}，SDK ABI 与封装不匹配")
        for field, offset in offsets.items():
            got_offset = getattr(struct, field).offset
            if got_offset != offset:
                raise GloveUnavailable(f"{name}.{field} 偏移 {got_offset} != {offset}，SDK ABI 与封装不匹配")
    # ``float pos_m[21][3]`` has the same total size as (c_float * 21) * 3, so
    # only the per-element stride proves the nesting is the right way round.
    types = dict(HhSdkFrame._fields_)
    for field, width in (("pos_m", 3), ("quat_wxyz", 4)):
        element = types[field]._type_  # one row, e.g. c_float * 3
        if ctypes.sizeof(element) != ctypes.sizeof(ctypes.c_float) * width:
            raise GloveUnavailable(f"HhSdkFrame.{field} 元素步长错误，多维数组嵌套顺序与 C 声明不一致")


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind only the entry points this integration calls.

    ``hh_sdk_forearm_root`` / ``hh_sdk_poll_coils`` / the calibration menu and the
    pinch/mag-guard toggles are intentionally absent: the forearm module is not
    used, calibration runs through the vendor ``hand_mocap`` tool, and the
    remaining defaults are correct for authoring poses.
    """
    handle = ctypes.c_void_p
    try:
        lib.hh_sdk_create.argtypes = [ctypes.POINTER(HhSdkConfig)]
        lib.hh_sdk_create.restype = handle
        lib.hh_sdk_destroy.argtypes = [handle]
        lib.hh_sdk_destroy.restype = None
        lib.hh_sdk_poll.argtypes = [handle, ctypes.POINTER(HhSdkFrame)]
        lib.hh_sdk_poll.restype = ctypes.c_int
        lib.hh_sdk_hand.argtypes = [handle]
        lib.hh_sdk_hand.restype = ctypes.c_int
        lib.hh_sdk_probe_hand.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.hh_sdk_probe_hand.restype = ctypes.c_int
        lib.hh_sdk_set_pr_pulse.argtypes = [ctypes.c_int]
        lib.hh_sdk_set_pr_pulse.restype = None
        # C declares ``float out[6]`` — a pointer to float, not an array of pointers.
        lib.hh_sdk_coil_confidence.argtypes = [handle, ctypes.POINTER(ctypes.c_float)]
        lib.hh_sdk_coil_confidence.restype = ctypes.c_int
        lib.hh_sdk_version.argtypes = []
        lib.hh_sdk_version.restype = ctypes.c_char_p
        lib.hh_sdk_magpose_version.argtypes = []
        lib.hh_sdk_magpose_version.restype = ctypes.c_char_p
        lib.hh_sdk_abi_version.argtypes = []
        lib.hh_sdk_abi_version.restype = ctypes.c_int
    except AttributeError as exc:
        raise GloveUnavailable(f"{lib._name} 缺少预期的导出符号 ({exc})，SDK 版本不匹配") from exc
    return lib


def load(fresh: bool = False) -> ctypes.CDLL:
    """Load ``libhand_runtime.so`` with its TFLite neighbour pre-resolved.

    The runtime has ``RUNPATH=$ORIGIN`` and ``dlopen``s its TFLite neighbour by
    bare soname, so it resolves from its own directory.  Preloading by absolute
    path is belt-and-braces; mutating ``LD_LIBRARY_PATH`` here would be a no-op
    because glibc caches the search path at process start.
    """
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None and not fresh:
            return _LIB
        path = hand_runtime_lib()
        if not path.is_file():
            raise GloveUnavailable(f"缺少 {path}")
        _assert_layout()
        # The TFLite file must sit beside the runtime; keep the shipped layout.
        if not list(hand_lib_dir().glob("libtensorflowlite_c.so*")):
            raise GloveUnavailable(
                f"{hand_lib_dir()} 下缺少 libtensorflowlite_c.so*，它必须与 libhand_runtime.so 放在同一目录"
            )
        for candidate in sorted(glob.glob(str(hand_lib_dir() / "libtensorflowlite_c.so*"))):
            try:
                ctypes.CDLL(candidate, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue
        try:
            lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            raise GloveUnavailable(f"加载 {path.name} 失败: {exc}") from exc
        _LIB = _configure(lib)
        return _LIB


def version() -> dict:
    lib = load()
    return {
        "sdk": (lib.hh_sdk_version() or b"").decode() or None,
        "magpose": (lib.hh_sdk_magpose_version() or b"").decode() or None,
        "abi": int(lib.hh_sdk_abi_version()),
    }


def candidate_ports() -> list[str]:
    ports: list[str] = []
    for prefix in PORT_PREFIXES:
        ports.extend(sorted(glob.glob(f"/dev/{prefix}*")))
    return ports


def probe_hand(port: str, baud: int = DEFAULT_BAUD) -> str | None:
    """Read the left/right marker burned into the glove board, without streaming."""
    lib = load()
    code = int(lib.hh_sdk_probe_hand(port.encode(), baud))
    return {HAND_LEFT: "left", HAND_RIGHT: "right"}.get(code)


def discover() -> dict[str, str]:
    """Map side -> serial port for every reachable glove.

    ``hh_sdk_probe_hand`` blocks for ~5.6 s on a port that never answers, so the
    scan is expensive on a machine with unrelated serial devices.  The result is
    cached briefly: opening both gloves probes twice in a row, and a 2 s window
    is far shorter than any human replug.
    """
    global _DISCOVERY
    with _DISCOVERY_LOCK:
        cached, at = _DISCOVERY
        if cached is not None and time.monotonic() - at < DISCOVERY_TTL_S:
            return dict(cached)
        found: dict[str, str] = {}
        for port in candidate_ports():
            side = probe_hand(port)
            if side is not None and side not in found:
                found[side] = port
        _DISCOVERY = (dict(found), time.monotonic())
        return found


def set_pr_pulse(enabled: bool) -> None:
    """Dual-hand sample alignment (~1 Hz). Process-global; never send AT+PR yourself."""
    load().hh_sdk_set_pr_pulse(1 if enabled else 0)


def reset_pr_pulse() -> None:
    """Turn alignment back off; safe to call when nothing is loaded."""
    if _LIB is None:
        return
    import contextlib

    with contextlib.suppress(Exception):  # teardown path
        _LIB.hh_sdk_set_pr_pulse(0)


def fake_mode() -> bool:
    import os

    return os.environ.get("LINKER_GLOVE_FAKE", "").strip() not in {"", "0"}


def _precheck(port: str, cache: Path) -> None:
    """Fail with a useful reason before ``hh_sdk_create`` returns a bare NULL.

    The vendor library only prints its diagnosis to stdout, so the three causes
    worth distinguishing are checked here instead.
    """
    import os

    if not os.path.exists(port):
        raise GloveUnavailable(f"串口 {port} 不存在")
    if not os.access(port, os.R_OK | os.W_OK):
        raise GloveUnavailable(f"没有 {port} 的读写权限；请把当前用户加入 dialout 组并重新登录")
    try:
        cache.mkdir(parents=True, exist_ok=True)
        probe = cache / ".write-test"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        raise GloveUnavailable(f"SDK 缓存目录不可写: {cache} ({exc})") from exc


class Handle:
    """One glove. ``poll`` must be called from a single thread for the handle's life."""

    def __init__(
        self, side: str, port: str | None = None, *, baud: int = DEFAULT_BAUD, profile: bool = True
    ) -> None:
        if side not in HAND_ID:
            raise ValueError(f"glove side must be left/right, got {side!r}")
        self.side = side
        lib = load()
        self._lib = lib
        self.port = port or self._resolve_port()
        if port is not None:
            # A caller-supplied port was not vetted by discovery; only probe when
            # one is given explicitly so the normal path pays no 5.6 s timeout.
            reported = probe_hand(self.port, baud)
            if reported is not None and reported != side:
                raise GloveUnavailable(f"{self.port} 上是{reported}手套，与请求的 {side} 不符")
        cache = state_dir()
        # ``hh_sdk_create`` unpacks its embedded models into ``cache_dir`` and
        # does not create the directory itself; a missing dir makes it return NULL.
        _precheck(self.port, cache)
        # Calibration is done once with the vendor ``hand_mocap`` tool, which writes
        # ``hand_profile_<side>.bin``; we only ever point the runtime at that file.
        profile_file: Path | None = (cache / f"hand_profile_{side}.bin") if profile else None
        self.profile_path = profile_file
        config = HhSdkConfig(
            serial_port=self.port.encode(),
            baud=baud,
            hand=HAND_ID[side],
            profile_path=str(profile_file).encode() if profile_file else None,
            cache_dir=str(cache).encode(),
        )
        self._config = config  # keep the buffers alive for the handle's lifetime
        self._handle = lib.hh_sdk_create(ctypes.byref(config))
        if not self._handle:
            # The vendor library reports why only on stdout, with no error code.
            raise GloveUnavailable(
                f"打开 {side} 手套失败（{self.port}）。"
                "常见原因：串口打不开（需在 dialout 组、未被占用）、手套未响应或未通电、缓存目录不可写。"
            )
        actual = int(lib.hh_sdk_hand(self._handle))
        reported = {HAND_LEFT: "left", HAND_RIGHT: "right"}.get(actual)
        if reported is not None and reported != side:
            self.close()
            raise GloveUnavailable(f"{self.port} 上是{reported}手套，与请求的 {side} 不符")

    def _resolve_port(self) -> str:
        found = discover()
        port = found.get(self.side)
        if port is None:
            raise GloveUnavailable(
                f"没有找到 {self.side} 手套（已扫描 {', '.join(candidate_ports()) or '无串口设备'}）"
            )
        return port

    def poll(self, frame: HhSdkFrame) -> int:
        return int(self._lib.hh_sdk_poll(self._handle, ctypes.byref(frame)))

    def confidence(self) -> np.ndarray | None:
        out = (ctypes.c_float * COIL_COUNT)()
        if int(self._lib.hh_sdk_coil_confidence(self._handle, out)) != OK:
            return None
        return np.asarray(list(out), dtype=float)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._lib.hh_sdk_destroy(handle)

    def __enter__(self) -> Handle:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
