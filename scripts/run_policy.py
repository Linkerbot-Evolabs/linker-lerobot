#!/usr/bin/env python3
"""Use the installed capture environment; keep all daily settings in configs/policies/pi05/session.json."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from linker_lerobot.scripts.policy_session import main  # noqa: E402

if __name__ == "__main__":
    main()
