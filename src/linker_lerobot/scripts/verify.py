"""``linker-lerobot-verify``: check a LeRobot dataset (v2.1 / v3.0) on disk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from linker_lerobot.runtime_resources import offline_operation


@offline_operation
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--skip-videos", action="store_true")
    ap.add_argument("--strict-video", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    from linker_lerobot.convert import verify_dataset

    res = verify_dataset(Path(args.root), skip_videos=args.skip_videos, strict_video=args.strict_video)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"{'OK' if res['ok'] else 'FAIL'}  {args.root}  v={res['codebase_version']} episodes={res['total_episodes']} frames={res['total_frames']} fps={res['fps']}"
        )
        for e in res["errors"]:
            print("  -", e)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
