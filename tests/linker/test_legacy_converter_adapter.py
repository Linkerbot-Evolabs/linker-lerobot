"""Keep legacy converter imports and supported writer calling conventions stable."""

from types import SimpleNamespace

import numpy as np

from linker_lerobot.convert import alignment, legacy_pipeline, legacy_schema, lerobot_adapter, v30_v21
from linker_lerobot.data_eng import data_convert_lerobot as legacy


def test_legacy_imports_resolve_to_extracted_implementations():
    assert legacy.BagConvertConfig is legacy_schema.BagConvertConfig
    assert legacy.LatestMessageCache is alignment.LatestMessageCache
    assert legacy.convert_bag_to_episode is legacy_pipeline.convert_bag_to_episode
    assert legacy._materialize_lerobot_v21_layout is v30_v21._materialize_lerobot_v21_layout
    assert legacy.LeRobotDataset is lerobot_adapter.LeRobotDataset


def test_baseline_writer_receives_only_supported_create_arguments(tmp_path, monkeypatch):
    received = {}

    class BaselineDataset:
        @staticmethod
        def create(repo_id, fps, features, root, robot_type, use_videos):
            received.update(
                repo_id=repo_id,
                fps=fps,
                features=features,
                root=root,
                robot_type=robot_type,
                use_videos=use_videos,
            )
            return received

    monkeypatch.setattr(lerobot_adapter, "LeRobotDataset", BaselineDataset)
    cfg = SimpleNamespace(repo_id="fixture/raw", fps=30, root=tmp_path, robot_type="mock", video=True)
    result = lerobot_adapter.create_dataset(cfg, {"action": {"shape": [1]}}, streaming_encoding=True)
    assert result["repo_id"] == "fixture/raw"
    assert result["root"] == tmp_path
    assert "vcodec" not in result and "streaming_encoding" not in result


def test_baseline_frame_keeps_task_inside_frame_without_mutating_input(monkeypatch):
    monkeypatch.setattr(lerobot_adapter, "_ADD_FRAME_ACCEPTS_KWARGS", False)
    monkeypatch.setattr(lerobot_adapter, "_SAVE_EPISODE_ACCEPTS_PARALLEL", False)
    frames, saved = [], []
    writer = SimpleNamespace(add_frame=frames.append, save_episode=lambda: saved.append(True))
    action = np.asarray([0.2], dtype=np.float32)
    frame = {"action": action}
    lerobot_adapter.add_dataset_frame(writer, frame, task="reach", timestamp=0.5)
    lerobot_adapter.save_dataset_episode(writer, parallel_encoding=True)
    assert frames[0]["task"] == "reach" and frames[0]["action"] is action
    assert "task" not in frame and "timestamp" not in frames[0]
    assert saved == [True]


def test_retained_keyword_writer_receives_task_timestamp_and_parallel_setting(monkeypatch):
    monkeypatch.setattr(lerobot_adapter, "_ADD_FRAME_ACCEPTS_KWARGS", True)
    monkeypatch.setattr(lerobot_adapter, "_SAVE_EPISODE_ACCEPTS_PARALLEL", True)
    received = {}

    def add_frame(frame, *, task, timestamp):
        received.update(frame=frame, task=task, timestamp=timestamp)

    def save_episode(*, parallel_encoding):
        received["parallel_encoding"] = parallel_encoding

    writer = SimpleNamespace(add_frame=add_frame, save_episode=save_episode)
    lerobot_adapter.add_dataset_frame(writer, {"action": [0.2]}, task="reach", timestamp=0.5)
    lerobot_adapter.save_dataset_episode(writer, parallel_encoding=False)
    assert received == {
        "frame": {"action": [0.2]},
        "task": "reach",
        "timestamp": 0.5,
        "parallel_encoding": False,
    }
