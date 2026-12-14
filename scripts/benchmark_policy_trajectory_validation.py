#!/usr/bin/env python3
"""Read-only whole-curve SDK latency benchmark; never commands a robot."""

import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from linker_lerobot.scripts.policy_trajectory_benchmark import parser, run  # noqa: E402


def main():
    args = parser().parse_args()
    if args.worker:
        return run(args)
    import deployment

    from linker_lerobot.scripts.policy_diagnostics import read_profile

    _, station, cfg, _ = read_profile(args.profile, args.station)
    env = deployment.environment(cfg, station)
    commands = [
        "set -eo pipefail",
        "source " + shlex.quote(str(Path(cfg["conda_base"]) / "etc/profile.d/conda.sh")),
        "source " + shlex.quote(str(ROOT / "scripts/activate_linker.sh")),
    ]
    if args.ros_overlay:
        commands.append("source " + shlex.quote(str(args.ros_overlay.resolve() / "setup.bash")))
    commands.append(
        "exec " + shlex.join(["python", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"])
    )
    os.execvpe("bash", ["bash", "-c", "\n".join(commands)], env)


if __name__ == "__main__":
    raise SystemExit(main())
