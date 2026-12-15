import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.sim_dataset import ACTION, IMAGE, STATE, project


def _source(root):
    directory = root / "data/chunk-000"
    episodes = root / "meta/episodes/chunk-000"
    directory.mkdir(parents=True)
    episodes.mkdir(parents=True)
    right, finger, left = "right_arm.j1.pos", "right_hand.j2.pos", "left_arm.j1.pos"
    spec = {
        ACTION: [finger, left, right],
        STATE: [right, left, "right_arm.j1.vel", finger],
        "linker.state_valid": [right, left, "right_arm.j1.vel", finger],
    }
    features = {k: {"names": names, "shape": [len(names)], "dtype": "float32"} for k, names in spec.items()}
    cols = {
        k: pa.array([list(range(len(names)))], pa.list_(pa.float32(), len(names)))
        for k, names in spec.items()
    }
    stats = {k: {"max": list(range(len(names))), "count": [1]} for k, names in spec.items()}
    episode = {"stats/action/max": [[0, 1, 2]], "stats/action/count": [[1]]}
    for cam in ("head", "left"):
        key = IMAGE + cam
        features[key] = {"dtype": "video", "shape": [224, 224, 3]}
        stats[key] = {"count": [1]}
        episode[f"videos/{key}/file_index"] = [0]
        path = root / "videos" / key / "chunk-000"
        path.mkdir(parents=True)
        (path / "file-000.mp4").write_bytes(cam.encode())
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "features": features,
        "total_frames": 1,
        "total_episodes": 1,
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/stats.json").write_text(json.dumps(stats))
    pq.write_table(pa.table(cols), directory / "file-000.parquet")
    pq.write_table(pa.table(episode), episodes / "file-000.parquet")
    pq.write_table(pa.table({"task_index": [0]}), root / "meta/tasks.parquet")


def test_project_by_name_and_keep_quality_flags(tmp_path):
    source, output = tmp_path / "source", tmp_path / "train"
    _source(source)
    options = {"side": "right", "cameras": ["head=front"]}
    report = project(source, **options)
    assert report["source_indices"][STATE] == [0, 3]
    assert report["source_indices"][ACTION] == [2, 0]
    assert project(source, output=output, **options) == report
    data = pq.read_table(output / "data/chunk-000/file-000.parquet")
    assert data[STATE].to_pylist() == [[0, 3]]
    assert data[ACTION].to_pylist() == [[2, 0]]
    assert data["linker.state_valid"].to_pylist() == [[0, 3]]
    stats = json.loads((output / "meta/stats.json").read_text())
    assert stats[ACTION] == {"count": [1], "max": [2, 0]}
    episode = pq.read_table(output / "meta/episodes/chunk-000/file-000.parquet")
    assert episode["stats/action/max"].to_pylist() == [[2, 0]]
    assert "videos/observation.images.front/file_index" in episode.column_names
    assert not (output / "videos/observation.images.left").exists()
    assert (output / "videos/observation.images.front/chunk-000/file-000.mp4").read_bytes() == b"head"
    assert not (output / "meta/linker/hardware_contract.json").exists()
    assert project(source, reference=output, **options)["reference_info_sha256"]
    with pytest.raises(FileExistsError):
        project(source, output=output, **options)
    with pytest.raises(ValueError, match="source"):
        project(source, output=source / "train", **options)


def test_project_rejects_mismatched_camera_and_reference(tmp_path):
    _source(tmp_path)
    with pytest.raises(ValueError, match="Invalid camera"):
        project(tmp_path, side="right", cameras=["missing"])
    with pytest.raises(ValueError, match="Duplicate camera"):
        project(tmp_path, side="right", cameras=["left=front", "head=front"])
    with pytest.raises(ValueError, match="Reference"):
        project(tmp_path, side="right", reference=tmp_path)
