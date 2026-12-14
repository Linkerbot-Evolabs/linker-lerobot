"""Dataset reader with video decoders owned by each reader, not shared across web jobs."""

import threading
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import INFO_PATH
from lerobot.datasets.video_utils import VideoDecoderCache, decode_video_frames_torchcodec


class DatasetReader(LeRobotDataset):
    def __init__(self, *args, **kwargs):
        # Every caller here reads a dataset that was produced locally. Upstream treats a missing
        # meta/info.json as "not cached yet" and goes to the Hub, which turns a wrong --root into an
        # unrelated 404 on a repo id that was never meant to be published.
        root = kwargs.get("root", args[1] if len(args) > 1 else None)
        if root is not None and not (Path(root) / INFO_PATH).exists():
            raise FileNotFoundError(
                f"{Path(root) / INFO_PATH} is missing; {root} is not a LeRobot dataset root "
                "(convert the episode first, or point --root at the converted dataset)"
            )
        super().__init__(*args, **kwargs)
        self._video_cache = VideoDecoderCache()
        self._video_lock = threading.Lock()

    def _query_videos(self, query_timestamps, ep_idx):
        if self.video_backend != "torchcodec":
            return super()._query_videos(query_timestamps, ep_idx)
        # The upstream cache protects creation, but concurrent seek/decode on one decoder can crash.
        with self._video_lock:
            ep = self.meta.episodes[ep_idx]
            item = {}
            for key, timestamps in query_timestamps.items():
                offset = ep[f"videos/{key}/from_timestamp"]
                frames = decode_video_frames_torchcodec(
                    self.root / self.meta.get_video_file_path(ep_idx, key),
                    [offset + ts for ts in timestamps],
                    self.tolerance_s,
                    decoder_cache=self._video_cache,
                )
                item[key] = frames.squeeze(0)
            return item
