"""Site-local Pico mapping and pose-library baseline.

The source checkout deliberately does not carry station configuration.  This
module keeps the portable *meaning* of a station in ``site-config.json`` so a
new checkout or data root cannot silently fall back to template defaults.

Only portable settings are compared: Pico axes/bindings/scales, effective hand
models and the per-side pose libraries.  Machine-specific paths, calibration,
IP addresses and initial poses stay outside the fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from linker_lerobot.data.store import atomic_write_json

BASELINE_FILENAME = "site-config.json"
SCHEMA = 1
MAX_DIFFERENCES = 64

PORTABLE_TELEOP_KEYS = (
    "type",
    "arm_control_backend",
    "control_hz",
    "sides",
    "hand_model",
    "hand_models",
    "state_topic",
    "diagnostics_topic",
    "position_scale",
    "rotation_scale",
    "rotation_kp",
    "fine_scale",
    "max_step_m",
    "max_step_rad",
    "linear_speed_m_s",
    "angular_speed_rad_s",
    "grip_threshold",
    "axis_click_threshold",
    "long_press_s",
    "stale_timeout_s",
    "max_tracking_jump_m",
    "max_tracking_jump_rad",
    "follow_orientation",
    "xr_to_robot",
    "yaw_offset_deg",
    "mapping_profile",
    "input_bindings",
    "side_overrides",
    "enable_home",
)


def portable_teleop(teleop: dict[str, Any]) -> dict[str, Any]:
    """The mapping subset that can move between machines with the same hardware.

    Paths, ids, calibration directories, autostart flags and the legacy shared
    menu are machine/runtime state and deliberately excluded.
    """
    return _canonical({key: teleop[key] for key in PORTABLE_TELEOP_KEYS if key in teleop})


class SiteConfigError(ValueError):
    """The site baseline is missing, malformed or cannot be applied."""


class SiteConfigMismatchError(SiteConfigError):
    """The effective session configuration no longer matches the site baseline."""

    def __init__(self, differences: list[dict[str, Any]], message: str = "") -> None:
        self.differences = differences
        super().__init__(message or format_differences(differences))

    def to_dict(self) -> dict[str, Any]:
        return {"code": "site_config_mismatch", "message": str(self), "differences": self.differences}


def station_dir_from_env() -> Path | None:
    value = os.environ.get("LINKER_STATION_DIR") or os.environ.get("STATION_DIR")
    if not value:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_dir() else None


def pose_dir_from_env(station: Path | None = None) -> Path | None:
    value = os.environ.get("HAND_GESTURE_POSE_DIR")
    if value:
        return Path(value).expanduser().resolve()
    return (station / "poses").resolve() if station is not None else None


def _canonical(value: Any) -> Any:
    """JSON-safe deterministic form used by every digest and diff."""
    if isinstance(value, dict):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=lambda item: str(item))}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SiteConfigError("站点配置包含非有限数值，不能建立基线")
        return 0.0 if value == 0 else value
    raise SiteConfigError(f"站点配置包含不可序列化类型：{type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(_canonical(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _robot_sides(robot: Any) -> list[str]:
    if hasattr(robot, "sides"):
        return list(robot.sides)
    side = robot.get("side", "right") if isinstance(robot, dict) else "right"
    return ["left", "right"] if side == "both" else [side]


def hand_models_from_robot(robot: Any) -> dict[str, str | None]:
    """Effective hand model per robot side; ``None`` means no hand configured."""
    from linker_lerobot.teleoperators.hand_models import normalize_model

    models: dict[str, str | None] = {}
    for side in _robot_sides(robot):
        if hasattr(robot, "hand_for"):
            hand = robot.hand_for(side)
            model = None if hand.type == "none" else hand.model
        else:
            hand = robot.get(f"{side}_hand") or robot.get("hand")
            model = None if not isinstance(hand, dict) or hand.get("type") == "none" else hand.get("model")
        models[side] = normalize_model(model) if isinstance(model, str) else None
    return models


def decode_pico_teleop(teleop: Any):
    """Decode a preset teleop dict; return ``None`` for other teleoperator types."""
    if teleop is None:
        return None
    if hasattr(teleop, "sides") and hasattr(teleop, "mapping_profile"):
        return teleop
    if not isinstance(teleop, dict) or teleop.get("type") != "linker_pico":
        return None
    import draccus

    import linker_lerobot.teleoperators  # noqa: F401
    from lerobot.teleoperators.config import TeleoperatorConfig

    return draccus.decode(TeleoperatorConfig, teleop)


def pico_mapping(teleop: Any, hand_models: dict[str, str | None] | None = None) -> dict[str, Any]:
    """Return the effective, portable Pico mapping used for following and gestures."""
    from linker_lerobot.teleoperators.hand_models import hand_model_for
    from linker_lerobot.teleoperators.pico.mapping import resolve_bindings

    sides = list(teleop.sides)
    bindings = resolve_bindings(teleop.mapping_profile, teleop.input_bindings)
    models = dict(hand_models or {})
    for side in sides:
        models.setdefault(side, hand_model_for(teleop, side))
    side_overrides = {}
    for side in sides:
        config = teleop.side_config(side)
        side_overrides[side] = {name: getattr(config, name) for name in config.__dataclass_fields__}
    return _canonical(
        {
            "arm_control_backend": teleop.arm_control_backend,
            "control_hz": teleop.control_hz,
            "mapping_profile": teleop.mapping_profile,
            "sides": sides,
            "hand_models": {side: models.get(side) for side in sides},
            "input_bindings": {side: bindings[side] for side in sides if side in bindings},
            "side_overrides": side_overrides,
            "grip_threshold": teleop.grip_threshold,
            "axis_click_threshold": teleop.axis_click_threshold,
            "long_press_s": teleop.long_press_s,
            "stale_timeout_s": teleop.stale_timeout_s,
            "fine_scale": teleop.fine_scale,
            "max_tracking_jump_m": teleop.max_tracking_jump_m,
            "max_tracking_jump_rad": teleop.max_tracking_jump_rad,
            "enable_home": teleop.enable_home,
            "state_topic": teleop.state_topic,
            "diagnostics_topic": teleop.diagnostics_topic,
        }
    )


@contextmanager
def _pose_directory(path: Path | None):
    if path is None:
        yield
        return
    previous = os.environ.get("HAND_GESTURE_POSE_DIR")
    os.environ["HAND_GESTURE_POSE_DIR"] = str(path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HAND_GESTURE_POSE_DIR", None)
        else:
            os.environ["HAND_GESTURE_POSE_DIR"] = previous


def pose_library_snapshot(
    pose_dir: Path | None,
    sides: list[str],
    hand_models: dict[str, str | None],
) -> dict[str, Any]:
    """Per-side pose names/revisions and menu preferences; never starts motion."""
    if pose_dir is None or not any(hand_models.get(side) for side in sides):
        return {side: {"model": hand_models.get(side), "poses": {}, "menu": None} for side in sides}
    with _pose_directory(pose_dir):
        try:
            from linker_lerobot.hands import poses
            from linker_lerobot.teleoperators.contract import PrimitiveMenu
        except ModuleNotFoundError as exc:
            raise SiteConfigError("当前环境缺少手势原语运行库，无法建立站点姿态库基线") from exc
        snapshot: dict[str, Any] = {}
        for side in sides:
            model = hand_models.get(side)
            if not model:
                snapshot[side] = {"model": None, "poses": {}, "menu": None}
                continue
            try:
                library = poses.load_library(model, side)
                entries = {
                    name: poses.snapshot(entry)["revision"]
                    for name, entry in sorted(library.get("entries", {}).items())
                }
                preferences = library.get("preferences")
                menu = preferences if preferences is not None else PrimitiveMenu(model).menu
                errors = {
                    str(name): str(message) for name, message in sorted((library.get("errors") or {}).items())
                }
                snapshot[side] = {
                    "model": model,
                    "poses": entries,
                    "menu": list(menu) if menu is not None else None,
                    "errors": errors,
                }
            except Exception as exc:  # noqa: BLE001 - a broken library must be visible in the diff
                snapshot[side] = {
                    "model": model,
                    "poses": {},
                    "menu": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        return snapshot


def build_baseline(
    teleop: Any,
    pose_dir: Path | None,
    hand_models: dict[str, str | None] | None = None,
    *,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mapping = pico_mapping(teleop, hand_models)
    sides = list(teleop.sides)
    models = dict(hand_models or {})
    from linker_lerobot.teleoperators.hand_models import hand_model_for

    for side in sides:
        models.setdefault(side, hand_model_for(teleop, side))
    libraries = pose_library_snapshot(pose_dir, sides, models)
    value = {
        "schema": SCHEMA,
        "pico_mapping": mapping,
        "pico_mapping_sha256": digest(mapping),
        "pose_libraries": libraries,
        "pose_libraries_sha256": digest(libraries),
    }
    if source:
        value["source"] = _canonical(source)
    return _canonical(value)


def baseline_from_preset(
    preset: dict[str, Any], pose_dir: Path, *, source: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    teleop = decode_pico_teleop(preset.get("teleop"))
    if teleop is None:
        return None
    robot = preset.get("robot") or {}
    source = source or {"preset_name": preset.get("name")}
    return build_baseline(teleop, pose_dir, hand_models_from_robot(robot), source=source)


def mapping_from_preset(preset: dict[str, Any]) -> dict[str, Any] | None:
    """Effective portable Pico mapping stored in a preset; None for non-Pico presets."""
    teleop = decode_pico_teleop(preset.get("teleop"))
    if teleop is None:
        return None
    return pico_mapping(teleop, hand_models_from_robot(preset.get("robot") or {}))


def baseline_path(station: Path | str) -> Path:
    return Path(station).expanduser().resolve() / BASELINE_FILENAME


def load_baseline(station: Path | str) -> dict[str, Any] | None:
    path = baseline_path(station)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SiteConfigError(f"站点映射基线无法读取：{path}: {exc}") from exc
    except ValueError as exc:
        raise SiteConfigError(f"站点映射基线不是有效 JSON：{path}: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise SiteConfigError(f"站点映射基线格式错误：{path}")
    mapping = value.get("pico_mapping")
    libraries = value.get("pose_libraries")
    if not isinstance(mapping, dict) or not isinstance(libraries, dict):
        raise SiteConfigError(f"站点映射基线缺少 pico_mapping/pose_libraries：{path}")
    if value.get("pico_mapping_sha256") != digest(mapping):
        raise SiteConfigError(f"站点映射基线校验失败（pico_mapping 被修改）：{path}")
    if value.get("pose_libraries_sha256") != digest(libraries):
        raise SiteConfigError(f"站点映射基线校验失败（pose_libraries 被修改）：{path}")
    return value


def write_baseline(station: Path | str, baseline: dict[str, Any]) -> Path:
    path = baseline_path(station)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, baseline)
    with suppress(OSError):
        path.chmod(0o600)
    return path


def _diff_value(path: str, expected: Any, actual: Any, output: list[dict[str, Any]]) -> None:
    if len(output) >= MAX_DIFFERENCES:
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual), key=str):
            child = f"{path}.{key}" if path else str(key)
            if key not in expected:
                output.append({"path": child, "baseline": None, "actual": actual[key], "kind": "added"})
            elif key not in actual:
                output.append({"path": child, "baseline": expected[key], "actual": None, "kind": "missing"})
            else:
                _diff_value(child, expected[key], actual[key], output)
        return
    if isinstance(expected, list) and isinstance(actual, list):
        if expected == actual:
            return
        if all(not isinstance(item, (dict, list)) for item in [*expected, *actual]):
            added = [item for item in actual if item not in expected]
            missing = [item for item in expected if item not in actual]
            if len(missing) <= 8 and len(added) <= 8:
                if missing:
                    output.append({"path": path, "baseline": missing, "actual": None, "kind": "missing"})
                if added:
                    output.append({"path": path, "baseline": None, "actual": added, "kind": "added"})
                return
        output.append({"path": path, "baseline": expected, "actual": actual, "kind": "changed"})
        return
    if expected != actual:
        output.append({"path": path, "baseline": expected, "actual": actual, "kind": "changed"})


def _compare_pose_libraries(baseline: Any, actual: Any) -> list[dict[str, Any]]:
    """Baseline poses must remain available; new user poses and menu items do not block."""
    differences: list[dict[str, Any]] = []
    baseline = baseline if isinstance(baseline, dict) else {}
    actual = actual if isinstance(actual, dict) else {}
    for side in sorted(set(baseline) | set(actual), key=str):
        expected = baseline.get(side) if isinstance(baseline.get(side), dict) else {}
        current = actual.get(side) if isinstance(actual.get(side), dict) else {}
        if expected.get("model") != current.get("model"):
            differences.append(
                {
                    "path": f"pose_libraries.{side}.model",
                    "baseline": expected.get("model"),
                    "actual": current.get("model"),
                    "kind": "changed",
                }
            )
        _diff_value(
            f"pose_libraries.{side}.errors",
            expected.get("errors") or {},
            current.get("errors") or {},
            differences,
        )
        if current.get("error") and current.get("error") != expected.get("error"):
            differences.append(
                {
                    "path": f"pose_libraries.{side}.error",
                    "baseline": expected.get("error"),
                    "actual": current.get("error"),
                    "kind": "changed",
                }
            )
        expected_poses = expected.get("poses") if isinstance(expected.get("poses"), dict) else {}
        current_poses = current.get("poses") if isinstance(current.get("poses"), dict) else {}
        for name, revision in sorted(expected_poses.items()):
            path = f"pose_libraries.{side}.poses.{name}"
            if name not in current_poses:
                differences.append({"path": path, "baseline": revision, "actual": None, "kind": "missing"})
            elif current_poses[name] != revision:
                differences.append(
                    {
                        "path": path,
                        "baseline": revision,
                        "actual": current_poses[name],
                        "kind": "changed",
                    }
                )
    return differences


def compare_baseline(baseline: dict[str, Any], actual: dict[str, Any]) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    _diff_value("pico_mapping", baseline.get("pico_mapping"), actual.get("pico_mapping"), differences)
    differences.extend(_compare_pose_libraries(baseline.get("pose_libraries"), actual.get("pose_libraries")))
    return differences


def compare_mappings(expected: dict[str, Any], actual: dict[str, Any]) -> list[dict[str, Any]]:
    """Differences between two effective Pico mappings, using baseline-style paths."""
    differences: list[dict[str, Any]] = []
    _diff_value("pico_mapping", expected, actual, differences)
    return differences


def split_differences(
    differences: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split baseline differences into mapping, pose-library and unknown groups.

    Unknown paths stay separate so callers can keep them blocking instead of
    silently accepting a future baseline field they do not understand.
    """
    mapping_differences: list[dict[str, Any]] = []
    pose_differences: list[dict[str, Any]] = []
    other_differences: list[dict[str, Any]] = []
    for item in differences:
        path = str(item.get("path", ""))
        if path.startswith("pico_mapping"):
            mapping_differences.append(item)
        elif path.startswith("pose_libraries"):
            pose_differences.append(item)
        else:
            other_differences.append(item)
    return mapping_differences, pose_differences, other_differences


def _short(value: Any, limit: int = 240) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= limit else text[: limit - 1] + "…"


def format_difference_lines(differences: list[dict[str, Any]], *, limit: int = 20) -> list[str]:
    """Human-readable diff bullets, without the CLI acceptance hint."""
    lines = [
        f"- {item.get('path', '?')}: 基线={_short(item.get('baseline'))} 当前={_short(item.get('actual'))}"
        for item in differences[:limit]
    ]
    if len(differences) > limit:
        lines.append(f"- ……还有 {len(differences) - limit} 项差异")
    return lines


DEFAULT_DIFFERENCE_HINT = (
    "请在网页保存预设后运行 site-check --preset <预设名> --write 接受网页配置为新基线，"
    "或导入站点配置；站点 preset.json 已是当前配置时可直接运行 site-check --write。"
)


def format_differences(
    differences: list[dict[str, Any]], *, hint: str | None = DEFAULT_DIFFERENCE_HINT
) -> str:
    if not differences:
        return "Pico 映射与姿态库和站点基线一致"
    lines = ["Pico 映射/姿态库与站点基线不一致：", *format_difference_lines(differences)]
    if hint:
        lines.append(hint)
    return "\n".join(lines)


def check_site_config(
    station: Path | str,
    teleop: Any,
    hand_models: dict[str, str | None] | None = None,
    *,
    pose_dir: Path | None = None,
) -> dict[str, Any]:
    station_path = Path(station).expanduser().resolve()
    actual = build_baseline(teleop, pose_dir or pose_dir_from_env(station_path), hand_models)
    baseline = load_baseline(station_path)
    if baseline is None:
        return {
            "ok": False,
            "missing_baseline": True,
            "baseline_path": str(baseline_path(station_path)),
            "pose_dir": str(pose_dir or pose_dir_from_env(station_path) or ""),
            "message": (
                f"站点尚未建立 Pico 映射基线：{baseline_path(station_path)}；"
                "请运行 deployment.py site-check --station ... --write 启用不一致阻断。"
            ),
            "actual": actual,
        }
    differences = compare_baseline(baseline, actual)
    return {
        "ok": not differences,
        "missing_baseline": False,
        "baseline_path": str(baseline_path(station_path)),
        "pose_dir": str(pose_dir or pose_dir_from_env(station_path) or ""),
        "differences": differences,
        "message": format_differences(differences),
        "actual": actual,
    }


def check_session_site(
    teleop: Any,
    robot: Any,
    *,
    station: Path | None = None,
    pose_dir: Path | None = None,
) -> dict[str, Any]:
    """Preflight used by the web session before any device is connected."""
    if getattr(teleop, "type", "") != "linker_pico":
        return {"ok": True, "skipped": "not linker_pico"}
    station = station or station_dir_from_env()
    if station is None:
        return {"ok": True, "skipped": "no station environment"}
    return check_site_config(
        station,
        teleop,
        hand_models_from_robot(robot),
        pose_dir=pose_dir or pose_dir_from_env(station),
    )


def require_site_match(report: dict[str, Any]) -> None:
    if report.get("missing_baseline"):
        raise SiteConfigMismatchError([], str(report.get("message", "站点尚未建立 Pico 映射基线")))
    if report.get("differences"):
        raise SiteConfigMismatchError(report["differences"], str(report.get("message", "")))


def public_report(report: dict[str, Any]) -> dict[str, Any]:
    """Web/CLI-safe summary without dumping complete pose libraries."""
    return {
        "ok": bool(report.get("ok")),
        "skipped": report.get("skipped", ""),
        "missing_baseline": bool(report.get("missing_baseline")),
        "baseline_path": report.get("baseline_path"),
        "pose_dir": report.get("pose_dir"),
        "message": report.get("message", ""),
        "differences": report.get("differences", [])[:MAX_DIFFERENCES],
    }
