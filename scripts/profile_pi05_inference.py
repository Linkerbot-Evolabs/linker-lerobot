#!/usr/bin/env python3
"""Run with the installed model Python. Recorded inputs only; no ROS or RPC listener."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from linker_lerobot.scripts.pi05_profile import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
