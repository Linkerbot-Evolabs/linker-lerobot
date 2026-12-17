"""One local LeRobot writer per recording, finalized before review or resumption."""

import fcntl
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH
from lerobot.utils.constants import DEFAULT_FEATURES
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

from .review import dataset_path


class Recording:
    def __init__(self, root, name, task, robot, *, location_id="default", image_size=None):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("Enter the task instruction before recording.")
        self.path = dataset_path(root, name)
        self.location_id = location_id
        self.image_size = image_size
        self.task = task.strip()
        self.scene = getattr(robot.config, "scene", "push_ball")
        self.frames = 0
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self._lock = self.path.with_name("." + name + ".lock").open("a")
        self._stage = None
        try:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"另一处录制正在使用数据集 {self.path}") from exc
            observations = robot.observation_features.copy()
            if image_size is not None:
                width, height = image_size
                for camera in robot.cameras:
                    observations[camera] = (height, width, 3)
            features = {
                **hw_to_dataset_features(robot.action_features, "action"),
                **hw_to_dataset_features(observations, "observation"),
            }
            options = {
                "repo_id": f"local/{name}",
                "rgb_encoder": RGBEncoderConfig(vcodec="h264"),
                "encoder_threads": 2,
            }
            self._stage = TemporaryDirectory(prefix=".recording-", dir=self.path.parent)
            stage = Path(self._stage.name) / "episode"
            self._resume = self.path.exists()
            if self._resume:
                metadata = self.path / "meta/info.json"
                if not metadata.is_file():
                    raise ValueError(
                        f"{self.path} 已存在。请填写新的数据集名称，或选择已有的 LeRobot 数据集。"
                    )
                info = json.loads(metadata.read_text())
                if info.get("sim_scene", "push_ball") != self.scene:
                    raise ValueError("该数据集来自另一场景，请使用新的数据集名称。")
                if info["robot_type"] != robot.name or info["fps"] != robot.config.fps:
                    raise ValueError("Dataset robot or fps differs from the current simulation.")
                if set(info["features"]) != features.keys() | DEFAULT_FEATURES.keys():
                    raise ValueError("Dataset feature set differs from the current simulation.")
                for key, desired in features.items():
                    actual = info["features"][key]
                    if desired["dtype"] == "video" and tuple(actual["shape"][:2]) != desired["shape"][:2]:
                        height, width = actual["shape"][:2]
                        raise ValueError(
                            f"追加到此数据集须选择 {width} × {height} 采集分辨率，或使用新数据集名称。"
                        )
                    if (
                        actual["names"] != desired["names"]
                        or tuple(actual["shape"]) != tuple(desired["shape"])
                        or actual["dtype"] != desired["dtype"]
                    ):
                        raise ValueError(f"Dataset feature {key} differs from the current simulation.")
                if (info["data_path"], info["video_path"]) != (DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH):
                    raise ValueError("Appending requires the standard LeRobot v3 shard layout.")
                # Resume only needs existing metadata. Its writer emits fresh data, video
                # and episode shards, so completed episodes stay readable throughout encoding.
                shutil.copytree(self.path / "meta", stage / "meta")
                self.data = LeRobotDataset.resume(root=stage, **options)
            else:
                self.data = LeRobotDataset.create(
                    root=stage,
                    features=features,
                    robot_type=robot.name,
                    fps=robot.config.fps,
                    **options,
                )
        except Exception:
            self._release()
            raise

    def append(self, obs, sent):
        self.data.add_frame(
            {
                **build_dataset_frame(self.data.features, obs, "observation"),
                **build_dataset_frame(self.data.features, sent, "action"),
                "task": self.task,
            }
        )
        self.frames += 1

    def finish(self, save):
        try:
            if save:
                self.data.save_episode(parallel_encoding=False)
            else:
                self.data.clear_episode_buffer()
            self.data.finalize()
            if save:
                info_path = self.data.root / "meta/info.json"
                info = json.loads(info_path.read_text())
                info["sim_scene"] = self.scene
                info_path.write_text(json.dumps(info, indent=4, ensure_ascii=False) + "\n")
                if self._resume:
                    self._publish_append()
                else:
                    self.data.root.rename(self.path)
        finally:
            try:
                self.data.finalize()
            finally:
                self._release()

    def _publish_append(self):
        stage = self.data.root
        # On native resume the previous shards are immutable. Publish each new shard,
        # then the updated metadata. The dataset totals in info.json are published last.
        files = list(stage.glob("data/**/*.parquet")) + list(stage.glob("videos/**/*.mp4"))
        files.extend(
            p
            for p in stage.glob("meta/episodes/**/*.parquet")
            if not (self.path / p.relative_to(stage)).exists()
        )
        globals_ = [stage / "meta" / name for name in ("tasks.parquet", "stats.json", "info.json")]
        published = []
        try:
            for src in [*files, *globals_]:
                dst = self.path / src.relative_to(stage)
                if not dst.resolve().is_relative_to(self.path):
                    raise ValueError("Dataset shard resolves outside its root.")
                dst.parent.mkdir(parents=True, exist_ok=True)
                previous = None
                if dst.exists():
                    if src not in globals_:
                        raise FileExistsError(f"Episode shard already exists: {dst}")
                    previous = Path(self._stage.name) / dst.name
                    os.link(dst, previous)
                src.replace(dst)
                published.append((dst, previous))
        except Exception:
            for dst, previous in reversed(published):
                if previous is None:
                    dst.unlink()
                else:
                    previous.replace(dst)
            raise

    def _release(self):
        self._lock.close()
        if self._stage:
            self._stage.cleanup()
