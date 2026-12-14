"""Compatibility boundaries between the 0.6.1 framework and Linker integrations."""

import importlib
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file


def test_processor_types_share_identity_across_old_and_new_imports():
    from lerobot import lerobot_types
    from lerobot.processor import core

    assert core.TransitionKey is lerobot_types.TransitionKey
    assert core.EnvTransition is lerobot_types.EnvTransition


def test_installed_plugins_register_linker_devices():
    from lerobot.cameras import CameraConfig
    from lerobot.robots import RobotConfig
    from lerobot.teleoperators import TeleoperatorConfig
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    register_third_party_plugins()
    assert "linker_arm_hand" in RobotConfig.get_known_choices()
    assert "ros2_image" in CameraConfig.get_known_choices()
    assert "linker_keyboard" in TeleoperatorConfig.get_known_choices()


@pytest.mark.parametrize("series", ["so100", "so101"])
def test_so_follower_old_imports_share_registered_config(series):
    from lerobot.robots import so_follower

    legacy = importlib.import_module(f"lerobot.robots.{series}_follower")
    name = f"{series.upper()}FollowerConfig"
    assert getattr(legacy, name) is getattr(so_follower, name)


@pytest.mark.parametrize("saved_compiled", [False, True])
def test_checkpoint_loads_across_compile_wrapper_names(tmp_path, saved_compiled):
    from lerobot.policies.pretrained import PreTrainedPolicy

    def model(compiled):
        layer = torch.nn.Linear(3, 2)
        if compiled:
            wrapped = torch.nn.Module()
            wrapped.add_module("_orig_mod", layer)
            layer = wrapped
        return torch.nn.Sequential(layer)

    source = model(saved_compiled)
    target = model(not saved_compiled)
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), path)
    PreTrainedPolicy._load_as_safetensor(target, str(path), "cpu", strict=True)
    expected = {key.replace("._orig_mod.", "."): value for key, value in source.state_dict().items()}
    actual = {key.replace("._orig_mod.", "."): value for key, value in target.state_dict().items()}
    assert expected.keys() == actual.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_camera_peek_preserves_unconsumed_frame_and_enforces_age():
    from linker_lerobot.cameras.ros2_image.camera_ros2_image import Ros2ImageCamera
    from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig
    from linker_lerobot.ros2.latest_cache import LatestCache

    camera = Ros2ImageCamera(Ros2ImageCameraConfig(topic="/test/image", width=8, height=6))
    camera._cache = LatestCache()
    pixels = np.full((6, 8, 3), 42, dtype=np.uint8)
    camera._cache.put(pixels)
    np.testing.assert_array_equal(camera.read_latest(max_age_ms=500), pixels)
    assert camera._last_seq == 0
    np.testing.assert_array_equal(camera.async_read(timeout_ms=0), pixels)
    with pytest.raises(TimeoutError, match="no new frame"):
        camera.async_read(timeout_ms=0)
    camera._cache.put(pixels, received_monotonic=time.monotonic() - 0.1)
    with pytest.raises(TimeoutError, match="no fresh frame"):
        camera.read_latest(max_age_ms=10)
    camera._cache = None


def test_legacy_reward_classifier_processors_remain_available():
    from lerobot.policies.factory import make_policy_config, make_pre_post_processors

    config = make_policy_config("reward_classifier", device="cpu")
    preprocessor, postprocessor = make_pre_post_processors(config)
    assert preprocessor.steps
    assert postprocessor.steps


def test_vine_factory_creates_and_reloads_existing_checkpoint(tmp_path):
    from lerobot.policies.factory import make_policy
    from tests.policies.test_vine_policy import make_config

    metadata = SimpleNamespace(
        features={
            "observation.state": {"dtype": "float32", "shape": (6,), "names": None},
            "action": {"dtype": "float32", "shape": (3,), "names": None},
        },
        stats={},
    )
    config = make_config()
    source = make_policy(config, ds_meta=metadata)
    source.save_pretrained(tmp_path)
    config.pretrained_path = tmp_path
    restored = make_policy(config, ds_meta=metadata)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
