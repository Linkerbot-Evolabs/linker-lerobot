"""Local resource paths for reproduction examples; no model or robot imports."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

LOCAL_TRAINING_FIELDS = (
    ("output_dir",),
    ("dataset", "root"),
    ("policy", "pretrained_path"),
    ("env", "robot", "calibration_dir"),
    ("env", "processor", "inverse_kinematics", "urdf_path"),
)


def resolve_local_path(value: str | Path, base: str | Path) -> Path:
    """Expand home BEFORE joining the base, so '~/x' cannot become base/'~/x'."""
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base).expanduser() / path).resolve()


def resolve_training_paths(config: dict, base: str | Path) -> dict:
    """Normalize only known local fields, preserving model IDs and input config."""
    result = deepcopy(config)
    for keys in LOCAL_TRAINING_FIELDS:
        node = result
        for key in keys[:-1]:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict) and node.get(keys[-1]):
            node[keys[-1]] = str(resolve_local_path(node[keys[-1]], base))
    return result
