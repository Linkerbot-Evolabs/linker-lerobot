#!/usr/bin/env python3
"""Run the small LeRobot reference evaluation in the installed simulation environment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from linker_lerobot.scripts.pi05_libero import main  # noqa: E402

if __name__ == "__main__":
    main()
