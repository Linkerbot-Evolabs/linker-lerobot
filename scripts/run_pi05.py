#!/usr/bin/env python3
"""Run PI0.5 in its explicitly installed, isolated Conda environment."""

import subprocess
import sys

from policy_environment import run_model


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        print(
            "Usage: python3 scripts/run_pi05.py [prepare|benchmark|check|serve|client] "
            "[--config PATH] [--offline] [--reference RUN_DIR] [--session-config PATH] "
            "[--manifest PATH] [--rtc-compare]\n"
            "Default: benchmark. Settings: configs/policies/pi05/inference.json.\n"
            "Install first: bash scripts/setup_pi05_conda.sh [--env NAME].\n"
            "Select environment with LINKER_POLICY_CONDA_ENV (default: linker-lerobot-policy).\n"
            "No environment installation occurs during execution; --offline never downloads assets."
        )
        return 0
    return run_model(sys.argv[1:] or ["benchmark"])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"PI0.5: {exc}")
