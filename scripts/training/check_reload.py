#!/usr/bin/env python3
"""Cloud GPU acceptance: reload one checkpoint with real recorded data, without ROS."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def check_reload(checkpoint: Path) -> dict:
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_dataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.pi05 import processor_pi05  # noqa: F401 - saved processor registration
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.utils.random_utils import load_rng_state
    from linker_lerobot.policy_checkpoint import validate_normalizers

    checkpoint = checkpoint.resolve()
    pretrained, state = checkpoint / "pretrained_model", checkpoint / "training_state"
    assert torch.cuda.is_available(), "This stage requires the cloud GPU"
    config = TrainPipelineConfig.from_pretrained(pretrained / "train_config.json")
    # Deployment reads config.json, while train_config.json supplies the dataset recipe.
    config.policy = PreTrainedConfig.from_pretrained(pretrained, local_files_only=True)
    config.policy.pretrained_path = pretrained
    config.policy.device = "cuda"
    config.policy.rtc_config = None
    config.policy.gradient_checkpointing = False
    dataset = make_dataset(config)
    policy = make_policy(cfg=config.policy, ds_meta=dataset.meta, rename_map=config.rename_map)
    pre, post = make_pre_post_processors(
        config.policy,
        pretrained_path=pretrained,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    validate_normalizers(config.policy, pre, post)
    batch = pre(next(iter(DataLoader(dataset, batch_size=1, num_workers=0, shuffle=False))))
    policy.eval()
    policy.requires_grad_(False)
    with torch.no_grad(), policy.precision_context():
        loss, _ = policy(batch)
        actions = policy.predict_action_chunk(batch)
    assert torch.isfinite(loss).all() and torch.isfinite(actions).all()
    assert actions.shape == (1, config.policy.chunk_size, config.policy.output_features["action"].shape[0])
    physical = post(actions.clone())
    assert torch.isfinite(physical).all()
    prefix_verified = False
    if config.policy.rtc_training_max_delay > 0:
        delay = config.policy.rtc_training_max_delay
        policy.config.rtc_config = RTCConfig(enabled=True, mode="trained")
        policy.init_rtc_processor()
        with torch.no_grad(), policy.precision_context():
            continued = policy.predict_action_chunk(
                batch, prev_chunk_left_over=actions.clone(), inference_delay=delay
            )
        assert torch.isfinite(continued).all() and torch.equal(continued[:, :delay], actions[:, :delay])
        prefix_verified = True

    def sample_rng():
        return random.random(), np.random.random(), torch.rand(8), torch.rand(8, device="cuda")

    load_rng_state(state)
    first = sample_rng()
    load_rng_state(state)
    second = sample_rng()
    assert first[0] == second[0] and first[1] == second[1]
    assert torch.equal(first[2], second[2]) and torch.equal(first[3], second[3])
    return {
        "passed": True,
        "checkpoint": str(checkpoint),
        "loss": loss.item(),
        "shape": list(actions.shape),
        "trained_prefix_verified": prefix_verified,
        "rng_restore": True,
    }


def main() -> None:
    if not __debug__:
        raise RuntimeError("Acceptance checks require assertions: unset PYTHONOPTIMIZE and omit -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Directory containing pretrained_model and training_state"
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = check_reload(args.checkpoint)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        with args.report.open("x") as stream:
            stream.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
