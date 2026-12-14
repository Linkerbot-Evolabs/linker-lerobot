"""Offline latency calibration: python -m linker_lerobot.scripts.latency --help."""

import argparse
import json
from pathlib import Path

from linker_lerobot.data.latency import estimate_step_latency, load_latency_profile
from linker_lerobot.data.store import atomic_write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON traces or an existing calibration profile")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--bind-episode", help="Attach the validated profile to a saved episode")
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    result = (
        load_latency_profile(args.input)
        if args.validate
        else estimate_step_latency(**json.loads(args.input.read_text()))
    )
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        atomic_write_json(args.output, result)
    if args.bind_episode:
        from linker_lerobot.data import DataRoot
        from linker_lerobot.data.latency import bind_episode_latency

        profile_path = args.input if args.validate else args.output
        if profile_path is None:
            parser.error("--bind-episode requires --validate or --output")
        result = bind_episode_latency(DataRoot(args.data_root), args.bind_episode, [profile_path])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
