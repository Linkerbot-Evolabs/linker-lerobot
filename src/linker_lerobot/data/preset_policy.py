"""Opt-in station baselines, kept outside editable presets and browser drafts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from linker_lerobot.data.models import Preset

SETTINGS = ("robot", "teleop", "fps", "primitive_speed", "hand_mode", "recording", "include_images")


class PresetPolicyError(ValueError):
    """The configured baseline cannot be read or has an invalid contract."""


class FixedPresetConflictError(ValueError):
    """An edit would replace the configuration of a fixed preset."""


def settings(preset: Preset | dict) -> dict:
    value = preset.model_dump() if isinstance(preset, Preset) else preset
    return {key: value[key] for key in SETTINGS}


@dataclass(frozen=True)
class PresetPolicy:
    data_root: Path
    default_preset: str | None
    presets: dict[str, Preset]
    baseline_id: str | None
    mode: str = "mcap"

    def public(self) -> dict:
        return {
            "data_root": str(self.data_root),
            "default_preset": self.default_preset,
            "locked_presets": sorted(self.presets),
            "baseline_id": self.baseline_id,
        }

    def require_settings(self, name: str | None, actual: dict) -> None:
        expected = self.presets.get(name or "")
        if expected is None:
            return
        changed = [key for key, value in settings(expected).items() if actual.get(key) != value]
        if changed:
            raise FixedPresetConflictError(
                f"固定预设 {name} 的参数与基线不一致（{', '.join(changed)}）；"
                "请重新选择固定预设，或将修改另存为新名称。"
            )

    def require_save(self, preset: Preset) -> None:
        self.require_settings(preset.name, settings(preset))

    def require_delete(self, name: str) -> None:
        if name in self.presets:
            raise FixedPresetConflictError(f"固定预设 {name} 不能删除；如需调试，请另存为新名称。")

    def require_session(self, body: Any, robot: dict, teleop: dict | None, fps, primitive_speed) -> None:
        if body.preset not in self.presets:
            return
        self.require_settings(
            body.preset,
            {
                "robot": robot,
                "teleop": teleop,
                "fps": fps,
                "primitive_speed": primitive_speed,
                "hand_mode": body.hand_mode,
                "recording": body.recording.model_dump(),
                "include_images": body.include_images,
            },
        )
        if body.mode != self.mode or body.teleop_is_joint_space or body.policy_id or body.policy:
            raise FixedPresetConflictError(
                f"固定预设 {body.preset} 用于 {self.mode} 遥操采集；切换控制方式请另存配置。"
            )

    def verify_saved(self, presets: list[Preset]) -> None:
        available = {preset.name: preset for preset in presets}
        for name in self.presets:
            if name not in available:
                raise FixedPresetConflictError(f"固定预设 {name} 缺失，请恢复已归档基线。")
            self.require_save(available[name])


def load_policy(data_root: Path | str) -> PresetPolicy:
    root = Path(data_root).expanduser().resolve()
    path = root / "preset-policy.json"
    if not path.exists():
        return PresetPolicy(root, None, {}, None)
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
        if not isinstance(value, dict) or type(value.get("schema")) is not int or value["schema"] != 1:
            raise ValueError("schema must be 1")
        entries = value["presets"]
        if not isinstance(entries, dict) or not entries:
            raise ValueError("presets must be a nonempty object")
        presets = {}
        for name, entry in entries.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("preset name must not be empty")
            preset = Preset.model_validate(entry)
            if preset.name != name:
                raise ValueError("preset key and name differ")
            presets[name] = preset
        default = value["default_preset"]
        if not isinstance(default, str) or default not in presets:
            raise ValueError("default_preset must name a fixed preset")
        mode = value.get("mode", "mcap")
        if mode not in {"mcap", "direct"}:
            raise ValueError("mode must be mcap or direct")
        return PresetPolicy(root, default, presets, hashlib.sha256(raw).hexdigest(), mode)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise PresetPolicyError(f"固定预设规则读取失败：{path}: {exc}") from exc
