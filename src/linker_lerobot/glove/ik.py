"""ctypes bindings for ``robot_ik_sdk.h`` (G7 hand landmarks → O6 joint angles).

The solver takes the 20 same-side finger landmarks (``Near/Mid/Far/End`` ×
5 fingers) in palm-local metres and returns the active O6 joint angles in
radians.  Axis conversion is configured inside the solver
(``robot_from_g7_axes_row_major``), so glove coordinates are passed through
untouched.
"""

from __future__ import annotations

import ctypes
import threading

import numpy as np

from linker_lerobot.glove.paths import GloveUnavailable, ik_config, ik_library, ik_urdf

SUCCESS = 0
NOT_INITIALIZED = 1
INVALID_INPUT = 2
FAILED = 3
INTERNAL_ERROR = 4

ERRORS = {
    NOT_INITIALIZED: "重定向求解器未初始化",
    INVALID_INPUT: "手套关键点无效（数量、左右手或数值不合法）",
    FAILED: "重定向求解失败",
    INTERNAL_ERROR: "重定向求解器内部错误",
}

# Enum value of ROBOT_IK_INPUT_JOINT_LEFT_THUMB_NEAR / RIGHT_THUMB_NEAR.
_INPUT_BASE = {"left": 17, "right": 37}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
POINTS = ("near", "mid", "far", "end")

# Glove frame index 0 is the palm; indices 1..20 are the same 5x4 finger tuples.
GLOVE_FINGER_OFFSET = 1


class RobotIkConfig(ctypes.Structure):
    _fields_ = [
        ("urdf_path", ctypes.c_char_p),
        ("model_config_path", ctypes.c_char_p),
        ("enable_filter", ctypes.c_uint8),
    ]


class RobotIkJointPose(ctypes.Structure):
    _fields_ = [
        ("joint_name", ctypes.c_int),
        ("position_m", ctypes.c_double * 3),
        ("quaternion_xyzw", ctypes.c_double * 4),
    ]


class RobotIkInput(ctypes.Structure):
    _fields_ = [
        ("timestamp_ns", ctypes.c_int64),
        ("sequence", ctypes.c_uint64),
        ("joint_pose", ctypes.POINTER(RobotIkJointPose)),
        ("joint_count", ctypes.c_size_t),
    ]


class RobotIkJointOutput(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("rad", ctypes.c_double)]


class RobotIkResult(ctypes.Structure):
    _fields_ = [
        ("timestamp_ns", ctypes.c_int64),
        ("sequence", ctypes.c_uint64),
        ("joint_output", ctypes.POINTER(RobotIkJointOutput)),
        ("joint_count", ctypes.c_size_t),
    ]


def load() -> ctypes.CDLL:
    path = ik_library()
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise GloveUnavailable(f"加载 {path.name} 失败: {exc}") from exc
    lib.robot_ik_create.argtypes = []
    lib.robot_ik_create.restype = ctypes.c_void_p
    lib.robot_ik_destroy.argtypes = [ctypes.c_void_p]
    lib.robot_ik_destroy.restype = None
    lib.robot_ik_version.argtypes = []
    lib.robot_ik_version.restype = ctypes.c_char_p
    lib.robot_ik_init.argtypes = [ctypes.c_void_p, ctypes.POINTER(RobotIkConfig)]
    lib.robot_ik_init.restype = ctypes.c_int
    lib.robot_ik_create_result.argtypes = [ctypes.c_void_p]
    lib.robot_ik_create_result.restype = RobotIkResult
    lib.robot_ik_solve.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(RobotIkInput),
        ctypes.POINTER(RobotIkResult),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.robot_ik_solve.restype = ctypes.c_int
    return lib


class Retargeter:
    """One O6 side. Not thread-safe: the owning service pins it to one thread."""

    def __init__(self, side: str, *, enable_filter: bool = False, cache: bool = True) -> None:
        if side not in ("left", "right"):
            raise ValueError(f"glove side must be left/right, got {side!r}")
        self.side = side
        self._lib = _load_cached() if cache else load()
        self._urdf = str(ik_urdf(side)).encode()
        self._config_path = str(ik_config(side)).encode()
        config = RobotIkConfig(self._urdf, self._config_path, 1 if enable_filter else 0)
        self._config = config
        self._ik = self._lib.robot_ik_create()
        if not self._ik:
            raise GloveUnavailable("无法创建 G7→O6 重定向求解器实例")
        if int(self._lib.robot_ik_init(self._ik, ctypes.byref(config))) != 1:
            self.close()
            raise GloveUnavailable(f"初始化 O6 {side} 重定向求解器失败（URDF 或配置无效）")
        self._poses = (RobotIkJointPose * 20)()
        # The result struct is an instance-owned read-only view: ``joint_output``
        # and its names stay valid until init/destroy, so create it once.
        self._result = self._lib.robot_ik_create_result(self._ik)
        self._sequence = 0

    def solve(
        self, positions: np.ndarray, quaternions_wxyz: np.ndarray, timestamp_ns: int = 0
    ) -> dict[str, float]:
        """``positions``/``quaternions`` are the 20 finger tuples (palm excluded)."""
        pos = np.asarray(positions, dtype=float)
        quat = np.asarray(quaternions_wxyz, dtype=float)
        if pos.shape != (20, 3) or quat.shape != (20, 4):
            raise ValueError(f"expected 20x3 positions and 20x4 quaternions, got {pos.shape} {quat.shape}")
        base = _INPUT_BASE[self.side]
        for i, pose in enumerate(self._poses):
            pose.joint_name = base + i
            for axis in range(3):
                pose.position_m[axis] = float(pos[i, axis])
            # Vendor frame is w,x,y,z; the solver wants x,y,z,w.  The documented
            # contract is unit-norm xyzw, so pass it correctly.  (Measured against
            # this solver build: orientation is validated but does not change the
            # O6 result — only the 20 positions drive the solve.  Keep the mapping
            # right anyway; do not assume the output depends on it.)
            w, x, y, z = (float(v) for v in quat[i])
            pose.quaternion_xyzw[0] = x
            pose.quaternion_xyzw[1] = y
            pose.quaternion_xyzw[2] = z
            pose.quaternion_xyzw[3] = w
        self._sequence += 1
        request = RobotIkInput(int(timestamp_ns), self._sequence, self._poses, len(self._poses))
        result = self._result
        error = ctypes.c_char_p()
        code = int(
            self._lib.robot_ik_solve(
                self._ik, ctypes.byref(request), ctypes.byref(result), ctypes.byref(error)
            )
        )
        if code != SUCCESS:
            detail = (error.value or b"").decode(errors="replace")
            raise ValueError(f"{ERRORS.get(code, f'重定向错误 {code}')}{': ' + detail if detail else ''}")
        angles = {
            _strip_prefix(result.joint_output[i].name.decode()): float(result.joint_output[i].rad)
            for i in range(result.joint_count)
        }
        if not angles:
            raise ValueError("重定向没有产生任何关节角")
        return angles

    def close(self) -> None:
        ik, self._ik = getattr(self, "_ik", None), None
        if ik:
            self._lib.robot_ik_destroy(ik)

    def __enter__(self) -> Retargeter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _strip_prefix(name: str) -> str:
    for prefix in ("lh_", "rh_"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


_CACHE: dict[str, ctypes.CDLL] = {}
_CACHE_LOCK = threading.Lock()


def _load_cached() -> ctypes.CDLL:
    with _CACHE_LOCK:
        lib = _CACHE.get("lib")
        if lib is None:
            lib = _CACHE["lib"] = load()
        return lib
