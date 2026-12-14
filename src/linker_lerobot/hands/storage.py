"""Explicit pose storage shared by station, CLI and workbench entrypoints."""

import os
from pathlib import Path


def require_pose_directory() -> Path:
    value = os.environ.get("HAND_GESTURE_POSE_DIR", "").strip()
    if not value:
        raise ValueError(
            "HAND_GESTURE_POSE_DIR is required. Load the station environment with "
            "scripts/deployment.py env --station PATH, or explicitly select a pose directory."
        )
    path = Path(value).expanduser().absolute()
    if path.exists() and not path.is_dir():
        raise ValueError(f"Pose directory is not a directory: {path}")
    if path.resolve() != path:
        raise ValueError(f"Pose directory must not traverse a symlink: {path}")
    return path


def configure_mock_pose_directory(data_root: Path) -> None:
    """Mock CLI/workbench runs own a library alongside their own data, never in legacy HOME."""
    if not os.environ.get("HAND_GESTURE_POSE_DIR", "").strip():
        os.environ["HAND_GESTURE_POSE_DIR"] = str(data_root.resolve() / "poses")
    require_pose_directory()
