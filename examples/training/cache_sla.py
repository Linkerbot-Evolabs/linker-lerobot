#!/usr/bin/env python
# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Extract frozen geometric supervision once, without instantiating a student."""

import argparse
from pathlib import Path

from lerobot.configs.default import DatasetConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.sla_pi05.cache import write_sla_cache
from lerobot.policies.sla_pi05.configuration_sla_pi05 import SLAPI05Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--video-backend", default="pyav")
    parser.add_argument("--teacher", required=True, help="Teacher checkpoint file or directory")
    parser.add_argument("--teacher-model", choices=("auto", "vggt", "omnivggt"), default="auto")
    parser.add_argument("--teacher-layer", type=int, default=-1)
    parser.add_argument("--adaptive-layers", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-size", type=int, default=32, help="Frames per safetensors shard")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.dataset_root / "meta/info.json").is_file():
        parser.error("--dataset-root must point to a local LeRobot dataset")
    source = DatasetConfig(
        repo_id=args.repo_id,
        root=str(args.dataset_root),
        revision=args.revision,
        video_backend=args.video_backend,
    )
    dataset = LeRobotDataset(
        source.repo_id,
        root=source.root,
        revision=source.revision,
        video_backend=source.video_backend,
        return_uint8=True,
    )
    policy = SLAPI05Config(
        device=args.device,
        vggt_weight_path=args.teacher,
        align_target_model=args.teacher_model,
        vggt_layers_align=args.teacher_layer,
        vggt_adapt_layers_align=args.adaptive_layers,
    )
    digest = write_sla_cache(dataset, source, policy, args.output, shard_size=args.shard_size)
    print(f"{len(dataset)} frames cached at {args.output.resolve()}")
    print(f"SLA_CACHE_SHA256={digest}")


if __name__ == "__main__":
    main()
