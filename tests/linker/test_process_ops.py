import json

import numpy as np
import pytest


@pytest.fixture
def tiny_dataset(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "tiny"
    features = {
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["a.pos", "b.pos"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["a.pos", "b.pos"]},
        "observation.images.cam": {
            "dtype": "video",
            "shape": (120, 160, 3),
            "names": ["height", "width", "channels"],
        },
    }
    ds = LeRobotDataset.create(
        "linker/tiny",
        30,
        root=root,
        robot_type="mock",
        features=features,
        use_videos=True,
        image_writer_threads=2,
    )
    for ep in range(2):
        for i in range(30):
            img = np.zeros((120, 160, 3), dtype=np.uint8)  # >=64 px: tiny frames crash the SVT-AV1 encoder
            img[:, : (i * 5) % 160] = 200
            ds.add_frame(
                {
                    "observation.state": np.array([i / 30, ep], dtype=np.float32),
                    "action": np.array([i / 30 + 0.1, ep], dtype=np.float32),
                    "observation.images.cam": img,
                    "task": f"task{ep}",
                }
            )
        ds.save_episode()
    ds.finalize()
    return root


def _info(root):
    return json.loads((root / "meta" / "info.json").read_text())


def test_resample_trim_crop(tiny_dataset, tmp_path):
    from linker_lerobot.convert import verify_dataset
    from linker_lerobot.process import ops

    r = ops.resample(tiny_dataset, tmp_path / "fps15", 15)
    assert _info(r)["fps"] == 15 and _info(r)["total_frames"] == 30 and verify_dataset(r)["ok"]
    r = ops.trim_episode(tiny_dataset, tmp_path / "trim", 0, 0.2, 0.5)
    assert _info(r)["total_episodes"] == 2 and _info(r)["total_frames"] == 30 + 10 and verify_dataset(r)["ok"]
    r = ops.crop_resize(tiny_dataset, tmp_path / "crop", crop=(0, 0, 128, 96), resize=(96, 72))
    assert _info(r)["features"]["observation.images.cam"]["shape"] == [72, 96, 3] and verify_dataset(r)["ok"]


def test_delete_remove_merge(tiny_dataset, tmp_path):
    from linker_lerobot.process import ops

    r = ops.delete_episodes(tiny_dataset, tmp_path / "del", [1])
    assert _info(r)["total_episodes"] == 1
    r = ops.remove_features(tiny_dataset, tmp_path / "pruned", ["observation.images.cam"])
    assert "observation.images.cam" not in _info(r)["features"]
    r = ops.merge([tiny_dataset, tmp_path / "del"], tmp_path / "merged")
    assert _info(r)["total_episodes"] == 3


def test_h5_export(tiny_dataset, tmp_path):
    import h5py

    from linker_lerobot.convert.lerobot_to_h5 import lerobot_to_h5

    files = lerobot_to_h5(tiny_dataset, tmp_path / "h5", per_episode=True)
    assert len(files) == 2
    with h5py.File(files[0]) as f:
        assert f["observations/qpos"].shape == (30, 2) and f["observations/images/cam"].shape == (
            30,
            120,
            160,
            3,
        )


def test_v21_export_and_stats(tiny_dataset, tmp_path):
    from linker_lerobot.convert.v30_v21 import v30_to_v21
    from linker_lerobot.process import ops

    ops.recompute_stats(tiny_dataset)
    assert (tiny_dataset / "meta" / "stats.json").is_file()
    out = v30_to_v21(tiny_dataset, tmp_path / "v21")
    assert _info(out)["codebase_version"] == "v2.1"
    assert len(list((out / "data").rglob("episode_*.parquet"))) == 2


def test_merge_schema_mismatch_preserves_output(tiny_dataset, tmp_path):
    import shutil

    from linker_lerobot.process import ops

    other = tmp_path / "other"
    shutil.copytree(tiny_dataset, other)
    info = _info(other)
    info["features"]["action"]["names"].reverse()
    (other / "meta" / "info.json").write_text(json.dumps(info))
    out = tmp_path / "existing"
    out.mkdir()
    marker = out / "keep.txt"
    marker.write_text("unchanged")
    with pytest.raises(ValueError, match="schema mismatch"):
        ops.merge([tiny_dataset, other], out)
    assert marker.read_text() == "unchanged"


@pytest.fixture
def arm_dataset(tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "arm"
    joints = [f"joint{i}" for i in range(1, 8)]
    names = [f"right_arm.{j}.pos" for j in joints]
    features = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": names},
        "action": {"dtype": "float32", "shape": (7,), "names": names},
    }
    ds = LeRobotDataset.create(
        "linker/arm", 30, root=root, robot_type="mock", features=features, use_videos=False
    )
    for ep in range(3):
        for i in range(20):
            q = np.array([0.0, -0.4, 0.0, -1.6, 0.0, 1.3, 0.0], dtype=np.float32) + 0.01 * i
            ds.add_frame({"observation.state": q, "action": q, "task": f"t{ep}"})
        ds.save_episode()
    ds.finalize()
    return root


def test_fk_augment_and_split(arm_dataset, tmp_path, arm7_urdf):
    pytest.importorskip("pinocchio")
    from linker_lerobot.process import ops

    r = ops.fk_augment(arm_dataset, tmp_path / "ee", arm7_urdf, "ee_link", side="right")
    feats = _info(r)["features"]
    assert "right_ee_pos_x" in feats and "right_ee_ori_w" in feats
    parts = ops.split(arm_dataset, tmp_path / "split", {"train": [0, 1], "val": [2]})
    assert set(parts) == {"train", "val"} and _info(parts["train"])["total_episodes"] == 2
    assert _info(parts["val"])["total_episodes"] == 1
