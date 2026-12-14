#!/usr/bin/env python3
"""Run in the activated capture environment. Offline, no ROS nodes or motion."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from linker_lerobot.scripts.policy_hand_analysis import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
