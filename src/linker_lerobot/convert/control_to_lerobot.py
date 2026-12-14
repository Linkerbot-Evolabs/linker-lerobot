"""Materialize recorded control steps without re-aligning independent sensor topics."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import numpy as np

from linker_lerobot.data.capture import (
    capture_features,
    frame_extras,
    write_episode_manifest,
    write_episode_success,
)
from linker_lerobot.data.protocol import PROTOCOL_VERSION
from linker_lerobot.recording.control_stream import read_control_stream

logger = logging.getLogger(__name__)


def _write_episode_outcomes(output: Path, views: list[dict]) -> None:
    """Persist ``episode_success`` for RECAP; unlabelled episodes stay unlabelled.

    The LeRobot writer cannot carry extra episode metadata, so the column is
    patched in after conversion.  Episodes without a real terminal label are
    reported: RECAP target builders then reject the dataset with a missing-label
    error instead of inheriting an invented default.
    """
    outcomes = {index: view.get("outcome") for index, view in enumerate(views)}
    missing = write_episode_success(output, outcomes)
    if missing:
        logger.warning(
            "episode_success not written for episodes %s (outcome missing or not success/failure); "
            "the dataset is not ready for RECAP training until every episode is labelled",
            missing,
        )


def convert_control_stream(
    path: Path,
    output: Path,
    repo_id: str,
    *,
    episode: dict,
    fps: int,
    use_videos=True,
    window=None,
    windows=None,
    single_task="",
    camera_topics=None,
    raw_paths=None,
    video_encoder="auto",
    progress=None,
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    if output.exists():
        raise FileExistsError(output)
    if episode.get("fps") and fps != int(episode["fps"]):
        raise ValueError("Control-step conversion preserves acquisition FPS; resample a VLA view separately")
    rows = [row for row, _ in read_control_stream(path, camera_names=[])]
    if not rows:
        raise ValueError("empty control stream")
    if window and windows is not None:
        raise ValueError("Specify either a trim window or episodes_file, not both")
    windows = (
        windows
        if windows is not None
        else ([{"start_time_ns": window[0], "end_time_ns": window[1]}] if window else [{}])
    )
    if not windows:
        raise ValueError("episodes_file contains no windows")
    from linker_lerobot.data.lineage import derive_episode

    views = []
    for index, bounds in enumerate(windows):
        if bool("start_time_ns" in bounds) != bool("end_time_ns" in bounds):
            raise ValueError("Both window timestamps are required")
        start, end = (
            bounds.get("start_time_ns", rows[0]["receive_time_ns"]),
            bounds.get("end_time_ns", rows[-1]["receive_time_ns"]),
        )
        if start >= end:
            raise ValueError("Window start must precede end")
        selected = [i for i, row in enumerate(rows) if start <= row["receive_time_ns"] <= end]
        if episode.get("outcome") == "failure" and episode.get("outcome_frame") is not None:
            terminal = int(episode["outcome_frame"])
            if terminal not in [i for i, row in enumerate(rows) if row.get("action_valid")]:
                raise ValueError("failure frame must reference a valid action")
            if terminal in selected:
                # Keep the failure action and its successor observation; discard
                # the post-failure rollout that was recorded after the operator
                # had already decided the attempt failed.
                selected = [i for i in selected if i <= terminal + 1]
                if terminal + 1 < len(rows) and terminal + 1 not in selected:
                    selected.append(terminal + 1)
                    selected.sort()
        if len(selected) < 2:
            raise ValueError("Window requires an action and a successor observation")
        view = derive_episode({**episode, "records": rows}, selected, index)
        override = bounds.get("task") or single_task
        if override:
            task = copy.deepcopy(view.get("task_snapshot") or {"id": "conversion", "name": override})
            task["description"] = override
            view["task_snapshot"] = task
            view["source_annotations"]["task_snapshot"] = copy.deepcopy(task)
        views.append((view, set(selected)))
    descriptor = episode["robot_descriptor"]
    from linker_lerobot.hardware_contract import shared_hardware

    shared_hardware([descriptor])
    names = [item["name"] for item in descriptor["canonical_schema"]["observations"]]
    actions = [item["name"] for item in descriptor["canonical_schema"]["actions"]]
    from linker_lerobot.recording.control_stream import control_camera_names

    available = control_camera_names(path)
    camera_map = {key: key for key in available}
    if camera_topics is not None:
        by_topic = {topic: key for key, topic in descriptor.get("cameras", {}).items() if topic}
        camera_map = {}
        for name, topic in camera_topics.items():
            key = by_topic.get(topic, topic)
            if not name or "." in name or key not in available:
                raise ValueError(f"Unknown recorded camera or invalid output key: {name}={topic}")
            camera_map[name] = key
    first_index = min(views[0][1])
    first_images = next(
        images
        for _, images in read_control_stream(
            path,
            camera_names=list(set(camera_map.values())),
            frame_indices=[first_index],
            decode_workers=2,
        )
    )
    first_images = {name: first_images[key] for name, key in camera_map.items()}
    observations = dict.fromkeys(names, float)
    observations.update({key: image.shape for key, image in first_images.items()})
    features = {
        **hw_to_dataset_features(observations, "observation", use_videos),
        **hw_to_dataset_features(dict.fromkeys(actions, float), "action", use_videos),
        **capture_features(names),
        "sub_task_index": {"dtype": "int64", "shape": (1,), "names": None},
    }
    from linker_lerobot.data.depth import DepthAlignment

    depth_mapping = (
        episode.get("collection_metadata", {})
        .get("recording", {})
        .get("selection", {})
        .get("depth_topics", {})
    )
    probe = DepthAlignment(raw_paths or [], depth_mapping, fps)
    depth_metadata = copy.deepcopy(probe.metadata)
    features.update(probe.features())
    probe.close()
    from linker_lerobot.convert.video_writer import StreamingVideoWriter

    writer = (
        StreamingVideoWriter(output, fps, features, encoder=video_encoder, progress=progress)
        if use_videos and first_images
        else None
    )
    dataset = None
    try:
        dataset = LeRobotDataset.create(
            repo_id,
            fps,
            root=output,
            features=features,
            robot_type=descriptor.get("robot_type", "linker_arm_hand"),
            use_videos=use_videos,
            image_writer_threads=0 if writer else 4 * len(first_images),
            video_writer=writer,
        )
        if progress:
            progress.phase(
                "encode",
                sum(len(indices) for _, indices in views) * (len(camera_map) if writer else 1),
                "读取与 AV1 编码" if writer else "写入控制与图像",
                unit="张图像" if writer else "帧",
            )
        for view, selected_set in views:
            if writer:
                writer.begin_episode(dataset.num_episodes, len(selected_set))
            depth = DepthAlignment(raw_paths or [], depth_mapping, fps)
            task = view.get("task_snapshot") or {}
            task_text = task.get("description") or task.get("name") or "teleop"
            for row_index, (_, images) in enumerate(
                read_control_stream(
                    path,
                    camera_names=list(set(camera_map.values())),
                    frame_indices=selected_set,
                    decode_workers=2,
                )
            ):
                row = view["records"][row_index]
                images = {name: images[key] for name, key in camera_map.items()}
                dataset.add_frame(
                    {
                        **build_dataset_frame(features, {**row["observation"], **images}, "observation"),
                        **build_dataset_frame(features, row["action"], "action"),
                        **frame_extras(row, names),
                        "sub_task_index": np.array([row["subtask_index"]], np.int64),
                        "task": task_text,
                        **depth.frame(row["receive_time_ns"]),
                    }
                )
                if progress and writer is None:
                    progress.advance()
            depth.close()
            dataset.save_episode()
        dataset.finalize()
        _write_episode_outcomes(output, [view for view, _ in views])
    finally:
        if "depth" in locals():
            depth.close()
        if dataset is not None:
            dataset.stop_image_writer()
        elif writer is not None:
            writer.close()
    if progress:
        progress.phase("verify", None, "统计与数据校验")
    for view, _ in views:
        view["protocol_version"] = PROTOCOL_VERSION
        view["depth"] = copy.deepcopy(depth_metadata)
        view["depth_available"] = bool(depth_metadata)
        view.setdefault("preprocessing", {})["camera_selection"] = camera_map
        write_episode_manifest(output, view, view.pop("records"), source_dir=path.parent)
    from linker_lerobot.data.capture import MANIFEST, load_manifest
    from linker_lerobot.data.store import atomic_write_json
    from linker_lerobot.data.training import recompute_masked_stats

    recompute_masked_stats(output)
    manifest = load_manifest(output)
    manifest["finalized"] = True
    atomic_write_json(output / MANIFEST, manifest)
    from linker_lerobot.hardware_contract import write_dataset_contract

    write_dataset_contract(output, descriptor, preprocessing={"camera_selection": camera_map})
    return output
