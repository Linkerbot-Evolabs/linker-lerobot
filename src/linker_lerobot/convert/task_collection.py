"""Build one standard LeRobot behavior-cloning dataset from a task's raw clips.

Raw episodes remain untouched. Only reviewed successful demonstrations contribute;
invalid/end-point actions are removed and discontinuities become separate episodes.
"""

from __future__ import annotations

import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
from filelock import FileLock

from linker_lerobot.cameras.preprocessing import letterbox_square as _image
from linker_lerobot.data.capture import configuration_identity
from linker_lerobot.data.collections import check_collection, collection_episodes, task_lock
from linker_lerobot.data.eligibility import vla_exclusion
from linker_lerobot.data.models import utcnow
from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.data.transactions import staged_output

TRAINING_VIEW = "meta/linker/training_view.json"


def source_signature(ep):
    return {
        k: ep.model_dump().get(k)
        for k in (
            "id",
            "annotation_revision",
            "valid",
            "outcome",
            "outcome_frame",
            "save_status",
            "frames",
            "fps",
            "task_snapshot",
            "calibration_snapshot",
            "collection_root",
        )
    }


def _rows(path):
    from mcap.reader import make_reader

    from linker_lerobot.recording.control_stream import TOPIC

    with path.open("rb") as stream:
        return [
            json.loads(message.data)
            for _, _, message in make_reader(stream).iter_messages(topics=[TOPIC], log_time_order=False)
        ]


def _camera_names(path):
    from linker_lerobot.recording.control_stream import control_camera_names

    return control_camera_names(path)


def prepare_training_sources(data, episodes, camera_names: list[str] | None = None):
    """Validate the entire batch before encoding and resolve its shared RGB channels."""
    import struct

    from mcap.exceptions import McapError

    if not episodes:
        raise ValueError("没有已保存且标记有效成功的示教")
    if camera_names is not None and (
        not camera_names
        or len(camera_names) != len(set(camera_names))
        or any(not name.strip() for name in camera_names)
    ):
        raise ValueError("请至少选择一路训练相机，且不能重复")
    from linker_lerobot.hardware_contract import shared_hardware

    shared_hardware([episode.robot_descriptor for episode in episodes])
    reference = None
    available_cameras = []
    for episode in episodes:
        if episode.mode != "mcap":
            raise ValueError("统一生成训练集目前要求 MCAP 原始录制")
        path = data.episodes.dir_for(episode.id) / "control.mcap"
        if not path.is_file():
            raise ValueError(f"{episode.id} 缺少 control.mcap")
        names = [x["name"] for x in episode.robot_descriptor["canonical_schema"]["actions"]]
        if not names or len(names) != len(set(names)) or any(not name.endswith(".pos") for name in names):
            raise ValueError(f"{episode.id} 的训练动作必须是唯一命名的关节位置目标")
        # Camera output geometry is intentionally excluded: native and
        # downscaled recordings both produce the same letterboxed training
        # view. Non-camera configuration/artifact differences still reject.
        contract = {
            "关节名称或顺序": names,
            "帧率": int(episode.fps or 30),
            "配置哈希": configuration_identity(episode.calibration_snapshot),
        }
        if reference is None:
            reference = contract
        else:
            differences = [
                f"{key}不一致（基准 {expected!r}，当前 {contract[key]!r}）"
                for key, expected in reference.items()
                if contract[key] != expected
            ]
            if differences:
                raise ValueError(f"{episode.id}：{'；'.join(differences)}；请分开生成")
        try:
            cameras = set(_camera_names(path))
        except (OSError, ValueError, EOFError, McapError, struct.error) as exc:
            raise ValueError(f"{episode.id} 的原始相机索引无法读取：{exc}") from exc
        if not cameras:
            raise ValueError(f"{episode.id} 没有同步 RGB，无法生成视觉训练集")
        available_cameras.append(cameras)
    # Older clients omit camera_names. Match the UI's explicit default instead of
    # silently including a camera that disappears later in the batch.
    cameras = sorted(set.intersection(*available_cameras) if camera_names is None else camera_names)
    if not cameras:
        raise ValueError("这些示教没有共有的 RGB 相机，请选择具有相同训练视角的示教分开生成")
    for episode, available in zip(episodes, available_cameras, strict=True):
        missing = sorted(set(cameras) - available)
        if missing:
            raise ValueError(f"{episode.id} 缺少所选训练相机：{', '.join(missing)}")
    return reference["关节名称或顺序"], cameras, reference["帧率"]


def _segments(rows, episode, names, cameras, fps):
    """Return valid, continuous raw row ranges and explicit exclusion counts."""
    groups, current, excluded = [], [], Counter()
    valid_actions = [i for i, r in enumerate(rows) if r.get("action_valid")]
    success = episode.outcome_frame
    if success is None and valid_actions:
        success = valid_actions[-1]
    if success not in valid_actions:
        raise ValueError(f"{episode.id} 的成功帧无效，请重新审查")
    previous = None
    for i, row in enumerate(rows):
        reason = vla_exclusion(row, i, success)
        if not reason and any(not row.get("validity", {}).get(n) for n in names):
            reason = "invalid_joint_feedback"
        if not reason:
            values = [row.get(field, {}).get(n, np.nan) for field in ("observation", "action") for n in names]
            if not np.isfinite(values).all():
                reason = "nonfinite_joint"
        if not reason:
            for camera in cameras:
                sample = row.get("samples", {}).get(camera, {})
                age = sample.get("age_s")
                if sample.get("timestamp_regressed") or (
                    age is not None and (not np.isfinite(age) or age > max(3 / fps, 0.1))
                ):
                    reason = "stale_camera"
                    break
        stamp = row.get("monotonic_ns")
        if not isinstance(stamp, int):
            raise ValueError(f"{episode.id} 缺少单调时钟，不能生成均匀采样训练集")
        contiguous = previous is not None and previous.get("transition_valid", False)
        if previous is not None:
            dt = (stamp - previous["monotonic_ns"]) / 1e9
            contiguous = contiguous and 0 < dt <= max(3 / fps, 0.1)
        if reason or current and not contiguous:
            if len(current) >= 2:
                groups.append(current)
            else:
                excluded["isolated_frame"] += len(current)
            current = []
        if reason:
            excluded[reason] += 1
        else:
            current.append(i)
        previous = row
    if len(current) >= 2:
        groups.append(current)
    else:
        excluded["isolated_frame"] += len(current)
    return groups, dict(excluded)


def _uniform_samples(rows, indices, fps):
    stamps = np.asarray([rows[i]["monotonic_ns"] for i in indices], dtype=np.int64)
    # Latest-before sampling retains causality, including small acquisition jitter.
    # The final valid target is held for at most one nominal period.
    count = int(np.ceil((stamps[-1] - stamps[0]) / 1e9 * fps)) + 1
    ticks = stamps[0] + np.rint(np.arange(count) * 1e9 / fps).astype(np.int64)
    selected = np.searchsorted(stamps, ticks, side="right") - 1
    return [indices[i] for i in selected], ticks.tolist()


def _quantiles(root):
    import pyarrow.dataset as pds

    table = pds.dataset(str(root / "data"), format="parquet").to_table(
        columns=["observation.state", "action"]
    )
    stats = json.loads((root / "meta/stats.json").read_text())
    for key in table.column_names:
        values = np.asarray(table[key].to_pylist(), dtype=np.float64)
        stats[key].update(
            q01=np.quantile(values, 0.01, axis=0).tolist(), q99=np.quantile(values, 0.99, axis=0).tolist()
        )
    atomic_write_json(root / "meta/stats.json", stats)


def generate_collection(
    data,
    task_id,
    out: Path,
    *,
    image_size=224,
    camera_names: list[str] | None = None,
    ctx=None,
    lease=None,
    video_encoder="auto",
):
    from linker_lerobot.convert.progress import ConversionProgress
    from linker_lerobot.runtime_resources import compute_lease

    try:
        with (
            compute_lease("generate_collection"),
            ConversionProgress(ctx.report if ctx else None) as progress,
        ):
            return _generate_collection(
                data,
                task_id,
                out,
                image_size=image_size,
                camera_names=camera_names,
                ctx=ctx,
                lease=lease,
                video_encoder=video_encoder,
                progress=progress,
            )
    finally:
        if lease is not None:
            lease.release()


def _generate_collection(
    data,
    task_id,
    out,
    *,
    image_size,
    camera_names,
    ctx,
    lease,
    video_encoder,
    progress,
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from linker_lerobot.convert.verify import verify_dataset
    from linker_lerobot.convert.video_writer import StreamingVideoWriter, validate_encoder
    from linker_lerobot.recording.control_stream import read_control_stream

    lock = lease or task_lock(data, task_id)
    if lease is None:
        lock.acquire()
    try:
        validate_encoder(video_encoder)
        task = data.tasks.get(task_id)
        if task is None:
            raise ValueError("任务不存在")
        collection = check_collection(data, task)
        episodes = collection_episodes(data, task)
        if any(e.save_status in {"recording", "saving"} for e in episodes):
            raise ValueError("请结束录制并等待保存完成")
        selected = [
            e for e in episodes if e.save_status == "saved" and e.valid is True and e.outcome == "success"
        ]
        if not selected:
            raise ValueError("没有已保存且标记有效成功的示教")
        if not 64 <= image_size <= 1024:
            raise ValueError("训练图像边长必须在 64 到 1024 之间")
        names, cameras, fps = prepare_training_sources(data, selected, camera_names)
        if ctx:
            ctx.log(f"整批预检查通过：{len(selected)} 条示教；训练相机：{', '.join(cameras)}；帧率：{fps}")
        sources = [
            {"path": str(data.episodes.path_for(e.id).resolve()), "signature": source_signature(e)}
            for e in selected
        ]

        @contextmanager
        def unchanged(stage):
            with ExitStack() as stack:
                for source in sources:
                    stack.enter_context(FileLock(source["path"] + ".lock"))
                    from linker_lerobot.data.models import Episode

                    actual = Episode.model_validate_json(Path(source["path"]).read_text())
                    if source_signature(actual) != source["signature"]:
                        raise ValueError("生成期间原始标注发生变化，请重新生成")
                yield

        out = Path(out)
        if out.parent.resolve() != (collection / "datasets").resolve():
            raise ValueError("训练集必须生成在任务目录的 datasets 子目录中")
        with staged_output(
            out, sources=[data.episodes.dir_for(e.id) for e in selected], publish_guard=unchanged
        ) as stage:
            dataset = writer = None
            segments, counts, skipped, prepared = [], {}, [], []
            progress.phase("precheck", len(selected), "检查有效片段与采样位置")
            for ep in selected:
                progress.source(ep.id)
                path = data.episodes.dir_for(ep.id) / "control.mcap"
                before = path.stat()
                rows = _rows(path)
                groups, excluded = _segments(rows, ep, names, cameras, fps)
                counts[ep.id] = excluded
                if groups:
                    plans = [_uniform_samples(rows, group, fps) for group in groups]
                    prepared.append(
                        (ep, plans, [row["step_id"] for row in rows], (before.st_size, before.st_mtime_ns))
                    )
                else:
                    skipped.append(
                        {"episode_id": ep.id, "reason": "没有连续的有效示教；请复核成功帧与数据质量"}
                    )
                progress.advance()
            del rows
            if not prepared:
                raise ValueError("全部示教被质量检查排除，请检查成功帧和原始反馈")
            from linker_lerobot.hardware_contract import shared_hardware

            hardware = shared_hardware([ep.robot_descriptor for ep, *_ in prepared])
            source_images = {}
            source_geometries = {}
            if hardware is not None:
                for ep, plans, *_ in prepared:
                    path = data.episodes.dir_for(ep.id) / "control.mcap"
                    _, images = next(
                        read_control_stream(path, camera_names=cameras, frame_indices=[plans[0][0][0]])
                    )
                    source_geometries[ep.id] = {
                        f"observation.images.{key}": list(image.shape) for key, image in images.items()
                    }
                if source_geometries:
                    # Mixed source resolutions are valid because every source is
                    # letterboxed to the same training view. The newest recording
                    # defines the live/deployment geometry recorded in the contract.
                    latest = max(prepared, key=lambda item: (item[0].started_at, item[0].id))
                    source_images = source_geometries[latest[0].id]
            mixed_source_images = (
                len({json.dumps(value, sort_keys=True) for value in source_geometries.values()}) > 1
            )
            if mixed_source_images and ctx:
                ctx.log(
                    "训练源图像分辨率不一致，已按各自源几何 letterbox；部署 contract 采用最新一条的几何："
                    + json.dumps(source_images, ensure_ascii=False)
                )
            features = {
                "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
                "action": {"dtype": "float32", "shape": (len(names),), "names": names},
                **{
                    f"observation.images.{key}": {
                        "dtype": "video",
                        "shape": (image_size, image_size, 3),
                        "names": ["height", "width", "channels"],
                    }
                    for key in cameras
                },
            }
            try:
                writer = StreamingVideoWriter(stage, fps, features, encoder=video_encoder, progress=progress)
                dataset = LeRobotDataset.create(
                    f"linker/{task.id.lower()}_{out.name}",
                    fps,
                    root=stage,
                    robot_type=prepared[0][0].robot_descriptor.get("robot_type", "linker_arm_hand"),
                    features=features,
                    use_videos=True,
                    video_writer=writer,
                )
                total_images = sum(len(indices) for _, plans, _, _ in prepared for indices, _ in plans) * len(
                    cameras
                )
                progress.phase("encode", total_images, "读取、缩放与 AV1 编码")
                for ep, plans, step_ids, fingerprint in prepared:
                    progress.source(ep.id)
                    path = data.episodes.dir_for(ep.id) / "control.mcap"

                    def check_source(path=path, fingerprint=fingerprint, episode_id=ep.id):
                        stat = path.stat()
                        if (stat.st_size, stat.st_mtime_ns) != fingerprint:
                            raise ValueError(f"{episode_id} 原始控制流在生成期间发生变化")

                    check_source()
                    plan_index, position = 0, 0
                    prompt = ep.task_snapshot.description or ep.task_snapshot.name
                    needed = sorted({index for indices, _ in plans for index in indices})
                    writer.begin_episode(dataset.num_episodes, len(plans[0][0]))
                    stream = read_control_stream(
                        path,
                        camera_names=cameras,
                        frame_indices=needed,
                        decode_workers=2,
                        image_transform=lambda image: _image(image, image_size),
                    )
                    for raw_index, (row, images) in zip(needed, stream, strict=True):
                        indices, ticks = plans[plan_index]
                        if set(images) != set(cameras):
                            raise ValueError(f"{ep.id} 第 {raw_index} 帧同步图像缺失")
                        frame = {
                            "observation.state": np.array([row["observation"][n] for n in names], np.float32),
                            "action": np.array([row["action"][n] for n in names], np.float32),
                            "task": prompt,
                            **{f"observation.images.{key}": images[key] for key in cameras},
                        }
                        while position < len(indices) and indices[position] == raw_index:
                            dataset.add_frame(frame.copy())
                            position += 1
                        if position == len(indices):
                            segments.append(
                                {
                                    "episode_index": dataset.num_episodes,
                                    "source_id": ep.id,
                                    "origin_step_ids": [step_ids[i] for i in indices],
                                    "sample_monotonic_ns": ticks,
                                }
                            )
                            dataset.save_episode()
                            plan_index, position = plan_index + 1, 0
                            if plan_index < len(plans):
                                writer.begin_episode(dataset.num_episodes, len(plans[plan_index][0]))
                    if plan_index != len(plans):
                        raise ValueError(f"{ep.id} 控制流提前结束")
                    check_source()
                dataset.finalize()
            finally:
                if dataset is not None:
                    dataset.stop_image_writer()
                elif writer is not None:
                    writer.close()
            progress.phase("verify", None, "统计与训练数据校验")
            _quantiles(stage)
            result = {
                "schema": "linker_bc_training_v1",
                "finalized": True,
                "created_at": utcnow(),
                "task_id": task.id,
                "sources": sources,
                "segments": segments,
                "frames": sum(len(s["origin_step_ids"]) for s in segments),
                "excluded_frames": counts,
                "skipped_episodes": skipped,
                "excluded_episodes": [e.id for e in episodes if e not in selected],
                "state": "joint_positions",
                "action": "absolute_joint_targets_rad",
                "alignment": "latest_before_monotonic",
                "image_size": image_size,
                "camera_names": cameras,
                "source_images": source_images,
                "source_geometries": source_geometries,
                "mixed_source_images": mixed_source_images,
                "rl_compatible": False,
            }
            atomic_write_json(stage / TRAINING_VIEW, result)
            from linker_lerobot.hardware_contract import write_dataset_contract

            write_dataset_contract(
                stage,
                prepared[0][0].robot_descriptor,
                preprocessing={
                    "image_resize_mode": "letterbox",
                    "image_size": image_size,
                    "source_images": source_images,
                },
            )
            atomic_write_json(
                stage / "meta/linker/collection_summary.json",
                {
                    "created_at": result["created_at"],
                    "frames": result["frames"],
                    "episodes": len(segments),
                    "source_episodes": len(selected) - len(skipped),
                    "skipped": len(skipped),
                    "camera_names": result["camera_names"],
                    "mixed_source_images": mixed_source_images,
                },
            )
            verified = verify_dataset(
                stage, max_episodes=max(32, len(segments)), strict_video=True, progress=progress
            )
            if not verified["ok"]:
                raise ValueError("训练集验证失败：" + "; ".join(verified["errors"]))
            progress.phase("publish", None, "校验通过，发布训练集")
        return {
            "root": str(out),
            "source_episodes": len(selected) - len(skipped),
            "episodes": len(segments),
            "frames": result["frames"],
            "skipped": skipped,
            "excluded_episodes": result["excluded_episodes"],
            "verify": verified,
            "camera_names": result["camera_names"],
            "segments": segments,
            "source_images": source_images,
            "source_geometries": source_geometries,
            "mixed_source_images": mixed_source_images,
        }
    finally:
        lock.release()
