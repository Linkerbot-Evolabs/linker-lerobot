"""``linker-lerobot-convert``: dataset format conversions.

linker-lerobot-convert mcap2lerobot --mcap EP_DIR/mcap/x.mcap --out ~/linker-lerobot/data/datasets/cup --repo-id linker/cup --fps 30 --task "pick the cup"
linker-lerobot-convert episode --episode-id 20260917_201756_host_cup --out ... --repo-id ...   (uses the episode's MCAP + task)
linker-lerobot-convert lerobot2h5 --root DATASET_ROOT --out out.h5
linker-lerobot-convert push --root DATASET_ROOT --repo-id org/name [--private]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from linker_lerobot.runtime_resources import offline_operation


@offline_operation
def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("mcap2lerobot", help="one MCAP recording -> LeRobot dataset")
    m.add_argument("--mcap", required=True, help=".mcap file or directory of chunks of one recording")
    m.add_argument("--out", required=True, help="dataset root to create")
    m.add_argument("--repo-id", required=True)
    m.add_argument("--fps", type=int, default=30)
    m.add_argument(
        "--alignment-clock",
        default="receive",
        choices=("receive", "source"),
        help="cross-topic timestamp clock: host MCAP receive time (default) or verified ROS source time",
    )
    m.add_argument("--task", default="")
    m.add_argument("--version", default="v3.0", choices=("v2.1", "v3.0"))
    m.add_argument(
        "--camera", action="append", default=[], help="key=topic (repeatable); default: descriptor/auto"
    )
    m.add_argument("--camera-transport", default="auto", choices=("auto", "image", "ffmpeg"))
    m.add_argument("--episodes-file", default=None)
    m.add_argument("--no-video", action="store_true")
    m.add_argument("--overwrite", action="store_true")

    e = sub.add_parser("episode", help="convert a recorded episode (by id) using its task/subtasks")
    e.add_argument("--episode-id", required=True)
    e.add_argument("--data-root", default=None)
    e.add_argument("--out", default=None, help="default: <data_root>/datasets/<episode-id>")
    e.add_argument("--repo-id", default=None)
    e.add_argument("--fps", type=int, default=None)
    e.add_argument("--version", default="v3.0", choices=("v2.1", "v3.0"))
    e.add_argument("--overwrite", action="store_true")

    h = sub.add_parser("lerobot2h5", help="LeRobot dataset -> HDF5 (one file per episode or single file)")
    h.add_argument("--root", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--per-episode", action="store_true")

    p = sub.add_parser("push", help="push a local LeRobot dataset to the Hugging Face Hub")
    p.add_argument("--root", required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--private", action="store_true")
    p.add_argument("--tags", nargs="*", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "mcap2lerobot":
        from linker_lerobot.convert import ConvertRequest, convert_mcap

        cams = dict(kv.split("=", 1) for kv in args.camera) or None
        root = convert_mcap(
            ConvertRequest(
                mcap=Path(args.mcap),
                output_root=Path(args.out),
                repo_id=args.repo_id,
                fps=args.fps,
                alignment_clock=args.alignment_clock,
                single_task=args.task,
                codebase_version=args.version,
                camera_topics=cams,
                camera_transport=args.camera_transport,
                episodes_file=Path(args.episodes_file) if args.episodes_file else None,
                use_videos=not args.no_video,
                overwrite=args.overwrite,
            )
        )
        print(root)
    elif args.cmd == "episode":
        from linker_lerobot.convert.episode_convert import convert_episode
        from linker_lerobot.data import DataRoot

        data = DataRoot(args.data_root)
        root = convert_episode(
            data,
            args.episode_id,
            out=Path(args.out) if args.out else None,
            repo_id=args.repo_id,
            fps=args.fps,
            codebase_version=args.version,
            overwrite=args.overwrite,
        )
        print(root)
    elif args.cmd == "lerobot2h5":
        from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5

        for p_ in lerobot_to_h5(Path(args.root), Path(args.out), per_episode=args.per_episode):
            print(p_)
    elif args.cmd == "push":
        from linker_lerobot.convert.hub import push_dataset

        print(push_dataset(Path(args.root), args.repo_id, private=args.private, tags=args.tags))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
