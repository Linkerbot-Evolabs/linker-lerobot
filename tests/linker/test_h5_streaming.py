"""Bounded decoded-image lifetime and atomic HDF5 publication regressions."""

import weakref
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5


@pytest.fixture
def fake_reader(tmp_path, monkeypatch):
    from linker_lerobot.data import dataset_reader

    root = tmp_path / "source"
    root.mkdir()
    image_refs = []
    observed = SimpleNamespace(max_live=0, reads=0, clears=0, fail_at=None, change_shape_at=None)

    class Reader:
        def __init__(self, **kwargs):
            self.meta = SimpleNamespace(
                fps=30,
                total_episodes=2,
                camera_keys=["observation.images.head", "observation.images.wrist"],
                episodes=[
                    {"dataset_from_index": 0, "dataset_to_index": 40},
                    {"dataset_from_index": 40, "dataset_to_index": 80},
                ],
                features={
                    "observation.state": {
                        "names": ["a.pos", "a.vel", "a.effort", "thumb.force", "r_ee_pos_x"]
                    },
                    "action": {"names": ["a.pos"]},
                },
            )
            self._video_cache = SimpleNamespace(clear=self.clear)

        def clear(self):
            observed.clears += 1

        def __getitem__(self, i):
            observed.reads += 1
            if i == observed.fail_at:
                raise RuntimeError("decoder failed")
            image_refs[:] = [ref for ref in image_refs if ref() is not None]
            # The old list-of-all-frames implementation accumulates these tensors.
            if len(image_refs) > 4:
                raise AssertionError("Exporter retained decoded images from previous steps")
            values = {}
            for key in self.meta.camera_keys:
                image = torch.full((3, 8, 12 if i != observed.change_shape_at else 14), (i % 10) / 10)
                image_refs.append(weakref.ref(image))
                values[key] = image
            observed.max_live = max(observed.max_live, len(image_refs))
            return {
                "observation.state": torch.tensor([i / 10, 0.5, 0.0, 3.0, 0.2]),
                "linker.state_valid": torch.tensor([1, i != 0, 0, 1, 1]),
                "action": torch.tensor([i / 10 + 0.1]),
                "timestamp": torch.tensor((i % 40) / 30),
                "observation.depth.head": torch.ones((2, 3)) * i,
                "task": f"task-{i // 40}",
                **values,
            }

    monkeypatch.setattr(dataset_reader, "DatasetReader", Reader)
    return root, observed


@pytest.mark.parametrize("per_episode", [False, True])
@pytest.mark.parametrize("compress", [False, True])
def test_streaming_keeps_only_current_images_and_preserves_h5_layout(
    fake_reader, tmp_path, per_episode, compress
):
    root, observed = fake_reader
    out = tmp_path / ("episodes" if per_episode else "all.h5")
    progress = []
    outputs = lerobot_to_h5(
        root,
        out,
        per_episode=per_episode,
        compress=compress,
        progress=lambda value, _: progress.append(value),
    )
    assert observed.reads == 80 and observed.max_live <= 4 and observed.clears >= 2
    assert progress[-1] == 1.0 and progress == sorted(progress)
    assert len(outputs) == (2 if per_episode else 1)
    for episode in (0, 1):
        with h5py.File(outputs[episode] if per_episode else outputs[0]) as handle:
            group = handle if per_episode else handle[f"episode_{episode:04d}"]
            assert handle.attrs["export_complete"]
            assert group.attrs["frames"] == 40 and group.attrs["task"] == f"task-{episode}"
            assert group["observations/state"].shape == (40, 5)
            assert group["observations/qpos"].shape == (40, 1)
            np.testing.assert_allclose(group["observations/qvel"][:, 0], 0.5)
            assert not group["observations/effort_valid"][:].any()
            assert bool(group["observations/qvel_valid"][0, 0]) is (episode != 0)
            np.testing.assert_allclose(group["action"][5, 0], (episode * 40 + 5) / 10 + 0.1)
            assert group["observations/depth/head"].shape == (40, 2, 3)
            assert group["observations/depth/head"].attrs["unit"] == "m"
            image = group["observations/images/head"]
            if compress:
                import cv2

                decoded = cv2.imdecode(image[5], cv2.IMREAD_COLOR)
                assert decoded.shape == (8, 12, 3)
                np.testing.assert_allclose(decoded, 127, atol=2)
            else:
                assert image.shape == (40, 8, 12, 3)
                np.testing.assert_array_equal(image[5], np.full((8, 12, 3), 127, np.uint8))
    assert not list(tmp_path.glob(".*.stage-*"))


@pytest.mark.parametrize("per_episode", [False, True])
def test_decoder_failure_never_publishes_partial_outputs(fake_reader, tmp_path, per_episode):
    root, observed = fake_reader
    observed.fail_at = 45  # First episode already written; the whole export still rolls back.
    out = tmp_path / "destination"
    with pytest.raises(RuntimeError, match="decoder failed"):
        lerobot_to_h5(root, out, per_episode=per_episode)
    assert not out.exists()
    assert not list(tmp_path.glob(".*.stage-*"))
    assert root.exists() and observed.clears >= 2


def test_existing_output_is_preserved_without_decoding(fake_reader, tmp_path):
    root, observed = fake_reader
    out = tmp_path / "previous.h5"
    out.write_bytes(b"previous export")
    with pytest.raises(FileExistsError):
        lerobot_to_h5(root, out, per_episode=False)
    assert out.read_bytes() == b"previous export" and observed.reads == 0


def test_shape_change_aborts_export(fake_reader, tmp_path):
    root, observed = fake_reader
    observed.change_shape_at = 4
    with pytest.raises(ValueError, match="shape changed"):
        lerobot_to_h5(root, tmp_path / "bad.h5", per_episode=False)
    assert not (tmp_path / "bad.h5").exists()


def test_selected_episode_retains_original_index(fake_reader, tmp_path):
    root, observed = fake_reader
    out = lerobot_to_h5(root, tmp_path / "selected", episodes=[1])[0]
    assert out.name == "episode_0001.hdf5" and observed.reads == 40
    with h5py.File(out) as f:
        assert f.attrs["task"] == "task-1"


@pytest.mark.parametrize("indices", [[], [-1], [2], [0, 0], [True]])
def test_invalid_episode_selection_publishes_nothing(fake_reader, tmp_path, indices):
    root, observed = fake_reader
    out = tmp_path / "invalid"
    with pytest.raises(ValueError, match="episode indices"):
        lerobot_to_h5(root, out, episodes=indices)
    assert not out.exists() and observed.reads == 0


def test_interrupted_export_does_not_publish_completed_filename(fake_reader, tmp_path):
    root, observed = fake_reader

    def interrupt(*_):
        raise KeyboardInterrupt

    out = tmp_path / "interrupted.h5"
    with pytest.raises(KeyboardInterrupt):
        lerobot_to_h5(root, out, per_episode=False, progress=interrupt)
    assert not out.exists() and not list(tmp_path.glob(".*.stage-*"))
    assert observed.reads == 1 and observed.clears >= 1


def test_failed_jpeg_encoding_does_not_publish_output(fake_reader, tmp_path, monkeypatch):
    import cv2

    root, _ = fake_reader
    monkeypatch.setattr(cv2, "imencode", lambda *_: (False, None))
    out = tmp_path / "bad-jpeg"
    with pytest.raises(ValueError, match="JPEG encoding failed"):
        lerobot_to_h5(root, out, compress=True)
    assert not out.exists() and not list(tmp_path.glob(".*.stage-*"))
