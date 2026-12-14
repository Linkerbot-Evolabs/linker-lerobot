"""Convert one recorded episode (MCAP mode) into a LeRobot dataset and link it back."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path

from linker_lerobot.convert.mcap_to_lerobot import ConvertRequest, convert_mcap
from linker_lerobot.data import DataRoot, Episode, utcnow
from linker_lerobot.runtime_resources import offline_operation

logger = logging.getLogger(__name__)


def episode_task_text(ep: Episode) -> str:
    t = ep.task_snapshot
    if t is None:
        return "teleop"
    return t.description or t.name


@offline_operation
def convert_episode(
    data: DataRoot,
    episode_id: str,
    *,
    out: Path | None = None,
    repo_id: str | None = None,
    fps: int | None = None,
    codebase_version: str = "v3.0",
    overwrite: bool = False,
    trim_window_ns: tuple[int, int] | None = None,
    video_encoder: str = "auto",
    progress_callback=None,
) -> Path:
    ep = data.episodes.get(episode_id)
    if ep is None:
        raise FileNotFoundError(f"episode {episode_id} not found under {data.episodes.root}")
    if ep.mode != "mcap" or not ep.mcap_files:
        raise ValueError(f"episode {episode_id} has no MCAP recording (mode={ep.mode})")
    ep_dir = data.episodes.dir_for(episode_id)
    mcap = ep_dir / ep.mcap_files[0] if len(ep.mcap_files) == 1 else ep_dir / "mcap"
    out = out or (data.datasets_dir / episode_id)
    repo_id = repo_id or f"linker/{episode_id}"

    @contextmanager
    def publish(stage):
        from linker_lerobot.data.capture import load_manifest
        from linker_lerobot.data.lineage import view_descriptor

        with data.episodes.edit(episode_id) as current:
            if (
                current.annotation_revision != ep.annotation_revision
                or current.latency_calibration != ep.latency_calibration
            ):
                raise ValueError("Annotations changed during conversion; regenerate from the latest revision")
            manifest = load_manifest(stage)
            yield
            current.lerobot_root = str(out)
            current.lerobot_repo_id = repo_id
            current.lerobot_episode_index = 0
            current.derived_stale = False
            current.updated_at = utcnow()
            current.derived_views = [v for v in current.derived_views if v["root"] != str(out)]
            if manifest:
                current.derived_views.extend(
                    view_descriptor(out, item) for item in manifest["episodes"].values()
                )

    root = convert_mcap(
        ConvertRequest(
            mcap=mcap,
            output_root=out,
            repo_id=repo_id,
            fps=int(fps if fps is not None else ep.fps or 30),
            single_task=episode_task_text(ep),
            codebase_version=codebase_version,
            overwrite=overwrite,
            episode_snapshot=ep.model_dump(),
            publish_guard=publish,
            video_encoder=video_encoder,
            progress_callback=progress_callback,
            extra={
                "episode_id": episode_id,
                "task_id": ep.task_id,
                "episode_dir": str(ep_dir),
                "trim_window_ns": trim_window_ns,
            },
        )
    )
    return root
