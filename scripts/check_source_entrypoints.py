#!/usr/bin/env python3
"""Smoke-test installed CLI help from an unrelated directory.

Each child owns its compute lease. Run the checker under ci_run.py without an
additional parent compute lease, like the browser test orchestrator.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = (
    "linker-lerobot-check",
    "linker-lerobot-ui",
    "linker-lerobot-teleop",
    "linker-lerobot-record",
    "linker-lerobot-convert",
    "lerobot-train",
)


def main() -> int:
    environment = os.environ.copy()
    # Keep ROS overlays, but require the installed project instead of PYTHONPATH injection.
    environment["PYTHONPATH"] = os.pathsep.join(
        item
        for item in environment.get("PYTHONPATH", "").split(os.pathsep)
        if item and Path(item).resolve() not in {ROOT, ROOT / "src"}
    )
    failures = []
    with tempfile.TemporaryDirectory(prefix="linker-cli-smoke-") as directory:
        for command in COMMANDS:
            executable = Path(sys.executable).parent / command
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "src/linker_lerobot/runtime_resources.py"),
                        "compute",
                        "--",
                        str(executable),
                        "--help",
                    ],
                    cwd=directory,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if result.returncode or "usage:" not in (result.stdout + result.stderr).lower():
                    failures.append(f"{command}: exit {result.returncode}\n{result.stderr[-2000:]}")
            except (OSError, subprocess.TimeoutExpired) as exc:
                failures.append(f"{command}: {exc}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"Installed source CLI help passed from an unrelated directory: {len(COMMANDS)} commands.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
