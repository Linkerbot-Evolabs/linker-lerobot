#!/usr/bin/env python3
"""Enter the station environment and run only the independent read-only recorder."""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from linker_lerobot.scripts.policy_diagnostics import parser, read_profile, run  # noqa: E402


def main():
    args = parser().parse_args()
    if args.worker or args.no_ros:
        run(args)
        return
    # Source the installed station environment only. No deployment start/stop,
    # model RPC Ready/Setup, controller service or robot instance is used.
    import deployment

    _, station, station_cfg, _ = read_profile(args.profile, args.station)
    env = deployment.environment(station_cfg, station)
    env["PYTHONUNBUFFERED"] = "1"
    commands = [
        "set -eo pipefail",
        "source " + shlex.quote(str(Path(station_cfg["conda_base"]) / "etc/profile.d/conda.sh")),
        "source " + shlex.quote(str(ROOT / "scripts/activate_linker.sh")),
        "exec " + shlex.join(["python", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]),
    ]
    os.execvpe("bash", ["bash", "-c", "\n".join(commands)], env)


if __name__ == "__main__":
    main()
