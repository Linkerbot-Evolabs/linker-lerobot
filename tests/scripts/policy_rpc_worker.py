"""Software-only RPC fixture for two independently installed Python environments."""

import argparse
import json
import signal
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.policy_server import PolicyServer
from lerobot.configs.types import FeatureType, PolicyFeature
from linker_lerobot.scripts.pi05_service import start_server


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            image_features={
                "observation.images.camera": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 4, 4)),
            }
        )

    def reset(self):
        pass

    def predict_action_chunk(self, batch):
        assert tuple(batch["observation.images.camera"].shape) == (1, 3, 4, 4)
        return batch["observation.state"][:, None, :].repeat(1, 2, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ready-file", required=True)
    args = parser.parse_args()
    service = PolicyServer(PolicyServerConfig(port=9999, inference_latency=0, obs_queue_timeout=0.05))
    with (
        patch(
            "lerobot.async_inference.policy_server.get_policy_class",
            return_value=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Policy()),
        ),
        patch(
            "lerobot.async_inference.policy_server.PreTrainedConfig.from_pretrained",
            return_value=SimpleNamespace(),
        ),
        patch(
            "lerobot.async_inference.policy_server.make_pre_post_processors",
            return_value=(lambda data: data, lambda actions: actions.cpu()),
        ),
    ):
        server, port = start_server(service, "127.0.0.1:0")
        from pathlib import Path

        Path(args.ready_file).write_text(
            json.dumps({"port": port, "numpy": np.__version__, "prefix": sys.prefix})
        )
        signal.signal(signal.SIGTERM, lambda *_: server.stop(0))
        try:
            server.wait_for_termination()
        finally:
            server.stop(0).wait()
            service.stop()


if __name__ == "__main__":
    main()
