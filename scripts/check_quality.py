#!/usr/bin/env python3
"""Run the same pinned, read-only Python checks locally, in pre-commit and in CI.

The maintained Linker runtime, plugins, helpers and tests form one check set.
The upstream model, training and service files changed by this integration are checked too.
Other upstream files, provenance copies and generated protobuf keep their own checks.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUFF_VERSION = "0.16.9"
PATHS = (
    "src/linker_lerobot",
    "src/lerobot/async_inference/policy_server.py",
    "src/lerobot/async_inference/constants.py",
    "src/lerobot/common/train_utils.py",
    "src/lerobot/configs/train.py",
    "src/lerobot/datasets/image_writer.py",
    "src/lerobot/datasets/lerobot_dataset.py",
    "src/lerobot/datasets/video_utils.py",
    "src/lerobot/datasets/v30/convert_dataset_v21_to_v30.py",
    "src/lerobot/policies/factory.py",
    "src/lerobot/policies/pretrained.py",
    "src/lerobot/policies/pi05/modeling_pi05.py",
    "src/lerobot/policies/pi05/configuration_pi05.py",
    "src/lerobot/policies/pi05/processor_pi05.py",
    "src/lerobot/policies/pi05/capacity.py",
    "src/lerobot/policies/pi05/rtc.py",
    "src/lerobot/policies/pi05/rtc_norm.py",
    "src/lerobot/policies/pi05/rtc_sampling.py",
    "src/lerobot/policies/pi05/native_alignment",
    "src/lerobot/policies/sla_pi05",
    "src/lerobot/policies/rtc/configuration_rtc.py",
    "src/lerobot/policies/rtc/modeling_rtc.py",
    "src/lerobot/scripts/lerobot_train.py",
    "src/lerobot/configs/default.py",
    "src/lerobot/configs/value.py",
    "src/lerobot/configs/value_eval.py",
    "src/lerobot/configs/value_reward.py",
    "src/lerobot/configs/value_train.py",
    "src/lerobot/datasets/factory.py",
    "src/lerobot/datasets/recap.py",
    "src/lerobot/policies/__init__.py",
    "src/lerobot/processor/__init__.py",
    "src/lerobot/processor/converters.py",
    "src/lerobot/processor/normalize_processor.py",
    "src/lerobot/processor/recap_processor.py",
    "src/lerobot/scripts/lerobot_value_eval.py",
    "src/lerobot/scripts/lerobot_value_infer.py",
    "src/lerobot/scripts/lerobot_value_train.py",
    "src/lerobot/rl/__init__.py",
    "src/lerobot/rl/actor.py",
    "src/lerobot/rl/algorithm_training.py",
    "src/lerobot/rl/algorithms/__init__.py",
    "src/lerobot/rl/algorithms/sac/__init__.py",
    "src/lerobot/rl/data_sources/data_mixer.py",
    "src/lerobot/rl/learner.py",
    "src/lerobot/rl/recap.py",
    "src/lerobot/rl/train_rl.py",
    "src/lerobot/rl/trainer.py",
    "src/lerobot/values",
    "src/lerobot/utils/train_utils.py",
    "src/lerobot/utils/training_hooks.py",
    "src/lerobot/utils/telemetry.py",
    "src/lerobot/__version__.py",
    "src/lerobot_robot_linker",
    "src/lerobot_camera_linker",
    "src/lerobot_teleoperator_linker",
    "scripts",
    "examples/training/cache_sla.py",
    "examples/training/summarize_ablations.py",
    "tests/linker",
    "tests/async_inference",
    "tests/datasets/test_reader_migration.py",
    "tests/scripts",
    "tests/value",
    "tests/datasets/test_recap.py",
    "tests/datasets/test_recap_loading.py",
    "tests/processor/test_recap_processor.py",
    "tests/gpu",
    "web/e2e",
)


def main() -> int:
    executable = [sys.executable, "-m", "ruff"]
    version = subprocess.run([*executable, "--version"], text=True, capture_output=True, check=False)
    if version.returncode or version.stdout.strip() != f"ruff {RUFF_VERSION}":
        print(
            f"Install the project's pinned checker: python -m pip install ruff=={RUFF_VERSION}",
            file=sys.stderr,
        )
        return 2
    result = 0
    for args in (("check",), ("format", "--check")):
        check = subprocess.run([*executable, *args, *PATHS], cwd=ROOT, check=False)
        result = max(result, check.returncode)
    inventory = subprocess.run([sys.executable, "scripts/check_upstream_changes.py"], cwd=ROOT, check=False)
    return max(result, inventory.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
