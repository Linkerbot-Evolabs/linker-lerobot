"""Locate the Linker ETG glove and G7→O6 retargeting shared libraries.

Both vendor SDKs are proprietary (``LICENSE``: licensed customers only, no
redistribution), so they are never vendored into this repository.  Extract them
with ``scripts/setup_glove_sdk.sh`` (default ``~/.local/share/letg1``) or point
``LINKER_GLOVE_SDK_ROOT`` at an existing copy; this module finds the two products
by their stable marker files, so a version bump does not need a code change.
"""

from __future__ import annotations

import os
from pathlib import Path

SIDES = ("left", "right")
ENV_ROOT = "LINKER_GLOVE_SDK_ROOT"
DEFAULT_ROOT = "~/.local/share/letg1"
HAND_MARKER = "include/hand_sdk.h"
IK_MARKER = "include/robot_ik_sdk/robot_ik_sdk.h"
_MAX_DEPTH = 4

_DATA_ROOT: Path | None = None


class GloveUnavailable(RuntimeError):  # noqa: N818
    """The SDK is not installed, the device is absent, or the ABI does not match."""


def sdk_root() -> Path:
    return Path(os.environ.get(ENV_ROOT, DEFAULT_ROOT)).expanduser()


def _find(marker: str) -> Path | None:
    root = sdk_root()
    if not root.is_dir():
        return None
    direct = root / marker
    if direct.is_file():
        return root
    for depth in range(1, _MAX_DEPTH + 1):
        pattern = "/".join(["*"] * depth) + "/" + marker
        for candidate in sorted(root.glob(pattern)):
            if candidate.is_file():
                return candidate.parents[len(Path(marker).parts) - 1]
    return None


def hand_root() -> Path:
    found = _find(HAND_MARKER)
    if found is None:
        raise GloveUnavailable(
            f"找不到手套 SDK（{sdk_root()} 下缺少 {HAND_MARKER}）。"
            f"请先运行 scripts/setup_glove_sdk.sh，或设置 {ENV_ROOT}。"
        )
    return found


def ik_root() -> Path:
    found = _find(IK_MARKER)
    if found is None:
        raise GloveUnavailable(
            f"找不到 G7→O6 重定向 SDK（{sdk_root()} 下缺少 {IK_MARKER}）。"
            f"请先运行 scripts/setup_glove_sdk.sh，或设置 {ENV_ROOT}。"
        )
    return found


def _arch_dir(root: Path, sub: str) -> Path:
    import platform

    machine = platform.machine()
    arch = "aarch64" if machine in {"aarch64", "arm64"} else "x86_64"
    path = root / sub / arch
    return path if path.is_dir() else root / sub


def hand_lib_dir() -> Path:
    return _arch_dir(hand_root(), "lib/linux")


def hand_runtime_lib() -> Path:
    return hand_lib_dir() / "libhand_runtime.so"


def ik_lib_dir() -> Path:
    return ik_root() / "lib"


def ik_library() -> Path:
    root = ik_root()
    for name in ("libg7_o6_ik_sdk.so.4", "libg7_o6_ik_sdk.so"):
        path = root / "lib" / name
        if path.exists():
            return path
    raise GloveUnavailable(f"{root / 'lib'} 下没有 libg7_o6_ik_sdk.so")


def ik_urdf(side: str) -> Path:
    side = _side(side)
    path = ik_root() / "models" / "O6" / side / f"linkerhand_o6_{side}.urdf"
    if not path.is_file():
        raise GloveUnavailable(f"缺少 O6 {side} 模型: {path}")
    return path


def ik_config(side: str) -> Path:
    side = _side(side)
    path = ik_root() / "config" / f"g7_o6_{side}_hand.json"
    if not path.is_file():
        raise GloveUnavailable(f"缺少 O6 {side} 求解配置: {path}")
    return path


def state_dir(root: Path | None = None) -> Path:
    """Per-user calibration profile and solver cache, never the process CWD.

    ``root`` wins, then the module override set by the web app (which knows the
    real data root from ``create_app(data_root=...)``), then ``LINKER_DATA_ROOT``
    read *at call time*, then the default.  Resolving at call time matters:
    importing ``DEFAULT_DATA_ROOT`` would freeze the value before the workbench
    has had a chance to configure it.
    """
    base = root or _DATA_ROOT
    if base is None:
        env = os.environ.get("LINKER_DATA_ROOT", "").strip()
        if env:
            base = Path(env).expanduser()
        else:
            from linker_lerobot.data import DEFAULT_DATA_ROOT

            base = Path(DEFAULT_DATA_ROOT)
    path = Path(base) / "glove"
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_data_root(root: Path) -> None:
    """Point calibration profiles at the workbench's actual data root."""
    global _DATA_ROOT
    _DATA_ROOT = Path(root)


def profile_path(side: str) -> Path:
    return state_dir() / f"hand_profile_{_side(side)}.bin"


def is_calibrated(side: str) -> bool:
    """Whether a profile exists for this side (the vendor writes it on ``solve``)."""
    try:
        return profile_path(side).is_file()
    except OSError:
        return False


def _side(side: str) -> str:
    if side not in SIDES:
        raise ValueError(f"glove side must be left/right, got {side!r}")
    return side


def check() -> dict:
    """Diagnostics for ``python -c 'from linker_lerobot.glove.paths import check'``."""
    from linker_lerobot.glove import ik, sdk

    result: dict = {"root": str(sdk_root()), "installed": False, "sides": {}}
    try:
        result["hand"] = str(hand_runtime_lib())
        result["ik"] = str(ik_library())
        sdk.load(fresh=True)
        for side in SIDES:
            ik.Retargeter(side, cache=False)
        result["installed"] = True
    except Exception as exc:  # noqa: BLE001 - diagnostics surface the reason verbatim
        result["error"] = str(exc)
    return result
