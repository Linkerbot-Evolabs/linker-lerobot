"""Stream LeRobot episodes into ACT/ALOHA-style HDF5 without retaining decoded frames.

Images retain their native size and RGB uint8 layout (or JPEG bytes with compress=True).
Outputs are published atomically after all episodes finish; existing outputs are refused.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from linker_lerobot.data.readiness import checked_export, require_ready
from linker_lerobot.data.transactions import staged_output
from linker_lerobot.runtime_resources import offline_operation

logger = logging.getLogger(__name__)


def _episode_range(ds, ep_idx: int) -> tuple[int, int]:
    ep = ds.meta.episodes[ep_idx]
    return int(ep["dataset_from_index"]), int(ep["dataset_to_index"])


def _array(value, dtype=None):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _write_row(group, name, value, index, length, *, image=False):
    value = _array(value)
    if name not in group:
        options = {"chunks": (1, *value.shape), "compression": "gzip", "compression_opts": 1} if image else {}
        group.create_dataset(name, shape=(length, *value.shape), dtype=value.dtype, **options)
    target = group[name]
    if target.shape != (length, *value.shape):
        raise ValueError(f"Feature shape changed during HDF5 export: {target.name}")
    target[index] = value
    return target


def _rgb_uint8(value):
    import torch

    if isinstance(value, torch.Tensor):
        if value.ndim != 3 or value.shape[0] != 3:
            raise ValueError("Expected a CHW RGB image from the dataset reader")
        return (value.detach().cpu().permute(1, 2, 0) * 255).clamp(0, 255).to(torch.uint8).numpy()
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected a CHW RGB image from the dataset reader")
    return np.clip(np.moveaxis(image, 0, -1) * 255, 0, 255).astype(np.uint8)


def _clear_video_cache(ds):
    cache = getattr(ds, "_video_cache", None)
    if cache is not None:
        cache.clear()


def _dump_episode(
    group, ds, root, manifest, ep_index, begin, end, compress, on_frame, *, source_contract=None
):
    import h5py

    length = end - begin
    if length <= 0:
        raise ValueError(f"Cannot export empty episode {ep_index}")
    state_names = ds.meta.features["observation.state"].get("names")
    action_names = ds.meta.features["action"].get("names")
    names = state_names if isinstance(state_names, list) else (state_names or {}).get("motors", [])
    position_indices = [i for i, name in enumerate(names) if name.endswith(".pos")]
    fields = {
        "effort": [i for i, name in enumerate(names) if name.endswith((".effort", ".eff"))],
        "touch_force": [i for i, name in enumerate(names) if name.endswith(".force")],
        "ee_pose": [i for i, name in enumerate(names) if "_ee_pos_" in name or "_ee_ori_" in name],
    }
    obs = group.create_group("observations")
    images = obs.create_group("images")
    extra = group.create_group("linker") if manifest or source_contract else None
    camera_keys = list(ds.meta.camera_keys)
    expected_extras = None
    for offset in range(length):
        # A reader result owns all decoded camera tensors for this single step.
        # Release it before fetching the next step; never collect episode images.
        frame = ds[begin + offset]
        if offset == 0:
            group.attrs["task"] = str(frame.get("task", ""))
            expected_extras = {
                key
                for key in frame
                if key.startswith("observation.depth.") or (manifest and key.startswith("linker."))
            }
        if expected_extras != {
            key
            for key in frame
            if key.startswith("observation.depth.") or (manifest and key.startswith("linker."))
        }:
            raise ValueError("Depth/capture features changed during HDF5 export")
        state = _array(frame["observation.state"], np.float32)
        if state.ndim != 1:
            raise ValueError("observation.state must be a flat feature vector")
        masks = (
            _array(frame["linker.state_valid"], bool)
            if "linker.state_valid" in frame
            else np.ones_like(state, dtype=bool)
        )
        if masks.shape != state.shape:
            raise ValueError("State validity mask does not match observation.state")
        if offset == 0 and not position_indices and not manifest:
            position_indices = list(range(len(state)))
        qpos = state[position_indices]
        _write_row(obs, "state", state, offset, length)
        _write_row(obs, "state_valid", masks, offset, length)
        _write_row(obs, "qpos", qpos, offset, length)
        if position_indices and names:
            velocity_indices = [
                names.index(key) if key in names else None
                for key in (names[i].removesuffix(".pos") + ".vel" for i in position_indices)
            ]
            velocity = np.array([state[i] if i is not None else 0.0 for i in velocity_indices], np.float32)
            valid = np.array([masks[i] if i is not None else False for i in velocity_indices], bool)
            _write_row(obs, "qvel", velocity, offset, length)
            _write_row(obs, "qvel_valid", valid, offset, length)
            if offset == 0:
                obs.attrs["joint_names"] = [names[i].removesuffix(".pos") for i in position_indices]
        elif "observation.velocity" in frame:
            _write_row(obs, "qvel", _array(frame["observation.velocity"], np.float32), offset, length)
        else:
            _write_row(obs, "qvel", np.zeros_like(qpos), offset, length)
            _write_row(obs, "qvel_valid", np.zeros_like(qpos, dtype=bool), offset, length)
        for label, indices in fields.items():
            if indices:
                target = _write_row(obs, label, state[indices], offset, length)
                _write_row(obs, label + "_valid", masks[indices], offset, length)
                if offset == 0:
                    target.attrs["names"] = [names[i] for i in indices]
        _write_row(group, "action", _array(frame["action"], np.float32), offset, length)
        _write_row(group, "timestamp", np.asarray(float(frame["timestamp"]), np.float32), offset, length)
        for camera in camera_keys:
            image = _rgb_uint8(frame[camera])
            name = camera.split(".")[-1]
            if compress:
                import cv2

                if name not in images:
                    target = images.create_dataset(name, (length,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                    target.attrs["image_shape"] = image.shape
                if tuple(images[name].attrs["image_shape"]) != image.shape:
                    raise ValueError(f"Camera shape changed during HDF5 export: {camera}")
                ok, encoded = cv2.imencode(".jpg", image[:, :, ::-1])
                if not ok:
                    raise ValueError(f"JPEG encoding failed for {camera} frame {offset}")
                images[name][offset] = encoded.reshape(-1)
                del encoded
            else:
                _write_row(images, name, image, offset, length, image=True)
            del image
        for key in expected_extras:
            if key.startswith("observation.depth."):
                target = _write_row(
                    obs.require_group("depth"),
                    key.removeprefix("observation.depth."),
                    _array(frame[key], np.float32),
                    offset,
                    length,
                    image=True,
                )
                target.attrs["unit"] = "m"
            else:
                _write_row(extra, key.removeprefix("linker."), frame[key], offset, length)
        del frame
        on_frame(offset + 1, length)
    if manifest:
        extra.create_dataset(
            "episode_json", data=json.dumps(manifest["episodes"][str(ep_index)]), dtype=h5py.string_dtype()
        )
        extra.attrs["protocol_version"] = manifest["protocol_version"]
        artifacts = root / "meta/linker/artifacts"
        if artifacts.exists():
            group_artifacts = extra.create_group("artifacts")
            for artifact in artifacts.iterdir():
                if artifact.is_file():
                    group_artifacts.create_dataset(
                        artifact.name, data=np.frombuffer(artifact.read_bytes(), dtype=np.uint8)
                    )
    if source_contract is not None:
        extra.create_dataset(
            "hardware_contract_json", data=json.dumps(source_contract), dtype=h5py.string_dtype()
        )
        extra.attrs["hardware_contract_scope"] = "source_dataset"
    group.attrs["fps"] = ds.meta.fps
    group.attrs["sim"] = False
    group.attrs["compress"] = compress
    group.attrs["frames"] = length
    group.attrs["export_complete"] = True
    if state_names:
        group.attrs["state_names"] = [str(name) for name in names]
    if action_names:
        group.attrs["action_names"] = [
            str(name)
            for name in (action_names if isinstance(action_names, list) else action_names.get("motors", []))
        ]


@checked_export
@offline_operation
def lerobot_to_h5(
    root: Path,
    out: Path,
    *,
    per_episode: bool = True,
    compress: bool = False,
    episodes: list[int] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> list[Path]:
    import h5py

    from linker_lerobot.data.capture import load_manifest
    from linker_lerobot.data.dataset_reader import DatasetReader

    root, out = Path(root), Path(out)
    manifest = load_manifest(root)
    from linker_lerobot.hardware_contract import load_dataset_contract

    source_contract = load_dataset_contract(root)
    outputs = []
    # The stage is a sibling file/directory. Failed/interrupting exports never
    # replace an existing output or leave a normal-looking partial .h5 file.
    with staged_output(out, sources=[root]) as stage:
        ds = DatasetReader(repo_id=root.name, root=root)
        try:
            indices = list(range(ds.meta.total_episodes)) if episodes is None else list(episodes)
            if (
                not indices
                or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < ds.meta.total_episodes for i in indices)
            ):
                raise ValueError("Select distinct existing episode indices")
            ranges = [(i, *_episode_range(ds, i)) for i in indices]
            total = sum(end - begin for _, begin, end in ranges)
            if total <= 0:
                raise ValueError("No frames to export")
            completed, last_report = 0, 0.0
            with ExitStack() as stack:
                if per_episode:
                    stage.mkdir()
                    single = None
                else:
                    single = stack.enter_context(h5py.File(stage, "w"))
                    single.attrs["export_complete"] = False
                for ep_idx, begin, end in ranges:

                    def on_frame(done, length, *, episode=ep_idx, previous=completed):
                        nonlocal last_report
                        now = time.monotonic()
                        if done == 1 or done == length or now - last_report >= 2:
                            last_report = now
                            message = f"HDF5 episode {episode}: {done}/{length} frames; total {previous + done}/{total}"
                            logger.info(message)
                            if progress:
                                progress(0.95 * (previous + done) / total, message)

                    logger.info(
                        "Streaming HDF5 episode %d (%d frames); decoded images are released each step",
                        ep_idx,
                        end - begin,
                    )
                    if per_episode:
                        name = f"episode_{ep_idx:04d}.hdf5"
                        with h5py.File(stage / name, "w") as handle:
                            _dump_episode(
                                handle,
                                ds,
                                root,
                                manifest,
                                ep_idx,
                                begin,
                                end,
                                compress,
                                on_frame,
                                source_contract=source_contract,
                            )
                        outputs.append(out / name)
                    else:
                        _dump_episode(
                            single.create_group(f"episode_{ep_idx:04d}"),
                            ds,
                            root,
                            manifest,
                            ep_idx,
                            begin,
                            end,
                            compress,
                            on_frame,
                            source_contract=source_contract,
                        )
                    completed += end - begin
                    _clear_video_cache(ds)
                if single is not None:
                    single.attrs["export_complete"] = True
                    outputs.append(out)
            if require_ready(root) != manifest or load_dataset_contract(root) != source_contract:
                raise ValueError("Dataset changed during export")
        finally:
            _clear_video_cache(ds)
    logger.info("HDF5 export complete: %s", out)
    if progress:
        progress(1.0, f"HDF5 export complete: {out}")
    return outputs
