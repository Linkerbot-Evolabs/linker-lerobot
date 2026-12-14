"""Encoded camera frames must retain their timestamps when loaded for training."""

import numpy as np
import pytest
import torch
from PIL import Image

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.video_utils import (
    FrameTimestampError,
    VideoDecoderCache,
    decode_video_frames_pyav,
    decode_video_frames_torchcodec,
    encode_video_frames,
)


@pytest.fixture
def hevc_video(tmp_path):
    pytest.importorskip("torchcodec")
    images = tmp_path / "images"
    images.mkdir()
    for index in range(12):
        image = np.full((120, 160, 3), index * 20, dtype=np.uint8)
        Image.fromarray(image).save(images / f"frame-{index:06d}.png")
    video = tmp_path / "camera.mp4"
    encode_video_frames(images, video, 30, video_encoder=RGBEncoderConfig(vcodec="hevc", g=2))
    return video


def test_hevc_seeking_matches_encoded_frames_in_any_order(hevc_video):
    cache = VideoDecoderCache(max_size=1)
    try:
        for indices in ([5], [7, 1, 7, 0, 11], list(range(12))):
            timestamps = [index / 30 for index in indices]
            actual = decode_video_frames_torchcodec(
                hevc_video, timestamps, 1e-4, decoder_cache=cache, return_uint8=True
            )
            expected = decode_video_frames_pyav(hevc_video, timestamps, 1e-4, return_uint8=True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert cache.size() == 1
    finally:
        cache.clear()
    assert cache.size() == 0


def test_exact_seeking_still_rejects_misaligned_timestamps(hevc_video):
    cache = VideoDecoderCache(max_size=1)
    try:
        with pytest.raises(FrameTimestampError):
            decode_video_frames_torchcodec(hevc_video, [5 / 30 + 0.005], 1e-4, decoder_cache=cache)
    finally:
        cache.clear()
