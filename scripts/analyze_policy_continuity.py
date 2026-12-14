#!/usr/bin/env python3
"""Offline publication-clock diagnostics; never starts ROS or hardware."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from linker_lerobot.scripts.policy_continuity import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
