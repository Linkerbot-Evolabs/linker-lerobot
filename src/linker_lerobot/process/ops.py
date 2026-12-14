"""Dataset preprocessing operations producing new LeRobot v3.0 datasets.

Copy-based ops (resample / crop_resize / trim) rebuild the dataset frame by frame through
``LeRobotDataset.create`` + ``add_frame`` + ``save_episode`` (the pattern of
``lerobot.rl.preprocess_dataset``), so they work for any feature set. Structural ops delegate to
``lerobot.datasets.dataset_tools`` (delete / merge / remove features).
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import torch

from linker_lerobot.runtime_resources import offline_operation

logger = logging.getLogger(__name__)


def _load(root: Path):
    from linker_lerobot.data.dataset_reader import DatasetReader

    root = Path(root)
    repo_id = root.name
    with contextlib.suppress(Exception):
        repo_id = json.loads((root / "meta" / "info.json").read_text()).get("repo_id") or repo_id
    from linker_lerobot.data.capture import load_manifest
    from linker_lerobot.hardware_contract import load_dataset_contract

    load_dataset_contract(root)
    reader = DatasetReader(repo_id=repo_id, root=root)
    reader._linker_manifest = load_manifest(root)
    return reader


def _fresh(out: Path) -> Path:
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose a new output directory")
    return out


def _features_without_defaults(src, image_shape: dict[str, tuple[int, int]] | None = None) -> dict:
    from lerobot.datasets.utils import DEFAULT_FEATURES

    feats = {}
    for k, ft in src.meta.features.items():
        if k in DEFAULT_FEATURES:
            continue
        shape = tuple(ft["shape"])
        if image_shape and k in image_shape:  # LeRobot declares images as (H, W, C)
            h, w = image_shape[k]
            shape = (h, w, shape[-1])
        feats[k] = {"dtype": ft["dtype"], "shape": shape, "names": ft.get("names")}
    return feats


def _task_lookup(src) -> Callable[[int], str]:
    tasks = src.meta.tasks  # v3.0: DataFrame indexed by task string with a task_index column
    try:
        by_index = {int(v): str(k) for k, v in tasks["task_index"].items()}
    except Exception:  # noqa: BLE001
        by_index = {}
    return lambda i: by_index.get(int(i), "")


def _copy_frames(
    src, dst, indices: Iterable[int], image_fn: Callable[[str, torch.Tensor], torch.Tensor] | None = None
) -> int:
    from lerobot.datasets.utils import DEFAULT_FEATURES
    from linker_lerobot.data.capture import frame_extras, load_manifest
    from linker_lerobot.data.lineage import derive_episode

    indices = list(indices)
    protocol_episode = None
    manifest = getattr(src, "_linker_manifest", load_manifest(src.root))
    if manifest is not None and indices:
        source_ep = next((i, a, b) for i, a, b in _episodes(src) if a <= indices[0] < b)
        source_entry = manifest["episodes"][str(source_ep[0])]
        if "records" in source_entry:
            protocol_episode = derive_episode(
                source_entry, [i - source_ep[1] for i in indices], dst.num_episodes
            )
        else:
            # Export datasets may drop per-frame records to bound manifest size.
            # The frame columns already carry every linker field, so copy the
            # episode metadata without re-deriving rows.
            import copy

            protocol_episode = copy.deepcopy(source_entry)
            protocol_episode.update(
                lerobot_episode_index=dst.num_episodes,
                lerobot_root=None,
                lerobot_repo_id=None,
                derived_views=[],
                derived_stale=False,
            )
        if not hasattr(dst, "_linker_episodes"):
            dst._linker_episodes = {}
        dst._linker_episodes[str(dst.num_episodes)] = protocol_episode

    task_of = _task_lookup(src)
    n = 0
    image_keys = set(src.meta.camera_keys)
    copy_keys = [k for k in dst.meta.features if k not in DEFAULT_FEATURES and k not in image_keys]
    for gi in indices:
        item = src[int(gi)]
        frame: dict = {}
        for k in image_keys:
            if k not in dst.meta.features:
                continue
            img = item[k]  # CHW float in [0, 1] from the dataset loader
            if image_fn is not None:
                img = image_fn(k, img)
            # add_frame expects HWC uint8 (the declared image feature shape)
            frame[k] = (img.clamp(0.0, 1.0).permute(1, 2, 0) * 255.0).round().to(torch.uint8).numpy()
        for k in copy_keys:
            v = item[k]
            v = v.numpy() if torch.is_tensor(v) else np.asarray(v)
            exp = dst.meta.features[k]["dtype"]
            if exp not in ("image", "video", "string"):
                v = v.astype(exp).reshape(dst.meta.features[k]["shape"])
            frame[k] = v
        ti = item.get("task_index")
        frame["task"] = (
            task_of(ti.item() if torch.is_tensor(ti) else ti) if ti is not None else str(item.get("task", ""))
        )
        if protocol_episode and "records" in protocol_episode:
            task = protocol_episode.get("task_snapshot") or {}
            frame["task"] = task.get("description") or task.get("name") or "teleop"
            row = protocol_episode["records"][n]
            frame.update(frame_extras(row, dst.features["observation.state"]["names"]))
            frame["sub_task_index"] = np.array([row["subtask_index"]], np.int64)
        dst.add_frame(frame)
        n += 1
    return n


def _episodes(src) -> list[tuple[int, int, int]]:
    return [
        (i, int(src.meta.episodes[i]["dataset_from_index"]), int(src.meta.episodes[i]["dataset_to_index"]))
        for i in range(src.meta.total_episodes)
    ]


def _create_like(
    src, out: Path, fps: int | None = None, image_shape: dict[str, tuple[int, int]] | None = None
):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = _fresh(out)
    return LeRobotDataset.create(
        repo_id=f"{src.repo_id}_{out.name}",
        fps=int(fps or src.meta.fps),
        root=out,
        robot_type=src.meta.robot_type,
        features=_features_without_defaults(src, image_shape),
        use_videos=len(src.meta.video_keys) > 0,
        image_writer_threads=4 * max(1, len(src.meta.camera_keys)),
    )


def _log(ctx, p: float, msg: str) -> None:
    if ctx is not None:
        ctx.progress(p, msg)
    else:
        logger.info(msg)


# ------------------------------------------------------------------------------------ ops
@offline_operation
def refresh_annotations(root: Path, out: Path, ctx=None) -> Path:
    from linker_lerobot.data.capture import load_manifest

    src = _load(root)
    manifest = getattr(src, "_linker_manifest", load_manifest(root))
    dst = _create_like(src, out)
    for index, a, b in _episodes(src):
        stop = b
        episode = (manifest or {}).get("episodes", {}).get(str(index))
        if episode and episode.get("outcome") == "failure" and episode.get("outcome_frame") is not None:
            # Refresh follows the same terminal rule as conversion: keep the
            # failure action and its successor observation, drop the tail.
            stop = min(b, a + int(episode["outcome_frame"]) + 2)
        _copy_frames(src, dst, range(a, stop))
        dst.save_episode()
    dst.finalize()
    from linker_lerobot.data.lineage import finish_lineage

    finish_lineage(src, dst, out, "refresh_annotations")
    return Path(out)


@offline_operation
def resample(root: Path, out: Path, fps: int, ctx=None) -> Path:
    src = _load(root)
    stride = int(round(src.meta.fps / fps))
    if stride < 1 or abs(src.meta.fps / stride - fps) > 1e-6:
        raise ValueError(f"target fps {fps} must divide source fps {src.meta.fps}")
    dst = _create_like(src, out, fps=fps)
    eps = _episodes(src)
    for k, (i, a, b) in enumerate(eps):
        indices = list(range(a, b, stride))
        if src._linker_manifest and indices[-1] != b - 1:
            indices.append(b - 1)
        _copy_frames(src, dst, indices)
        dst.save_episode()
        _log(ctx, (k + 1) / len(eps), f"resampled episode {i}")
    dst.finalize()
    from linker_lerobot.data.lineage import finish_lineage

    finish_lineage(src, dst, out, "resample", {"fps": fps})
    return Path(out)


@offline_operation
def crop_resize(
    root: Path,
    out: Path,
    crop: tuple[int, int, int, int] | None,
    resize: tuple[int, int] | dict[str, tuple[int, int]] | None,
    cameras: list[str] | None = None,
    ctx=None,
) -> Path:
    """Resize selected cameras; ``resize`` may map each camera to its own (w, h)."""
    from linker_lerobot.cameras.preprocessing import crop_resize_tensor

    src = _load(root)
    per_camera = isinstance(resize, dict)
    selected: dict[str, tuple[int, int]] = {}
    if per_camera:
        if crop is not None:
            raise ValueError("crop cannot be combined with per-camera resize")
        if cameras is not None:
            raise ValueError("cameras cannot be combined with per-camera resize")
        selected = {
            key: tuple(int(value) for value in size)
            for key, size in resize.items()
            if key in src.meta.camera_keys
        }
        if not selected or any(len(size) != 2 for size in selected.values()):
            raise ValueError("per-camera resize requires existing camera keys and (w, h) sizes")
        keys = list(selected)
        shapes = {key: (size[1], size[0]) for key, size in selected.items()}
    else:
        keys = [
            k
            for k in src.meta.camera_keys
            if cameras is None or k in cameras or k.replace("observation.images.", "") in cameras
        ]
        if not keys:
            raise ValueError("no camera keys selected")
        if resize is not None:
            rw, rh = resize
        elif crop is not None:
            rw, rh = crop[2], crop[3]
        else:
            raise ValueError("crop or resize required")
        shapes = dict.fromkeys(keys, (rh, rw))
    dst = _create_like(src, out, image_shape=shapes)

    def fn(k: str, img: torch.Tensor) -> torch.Tensor:
        if k not in keys:
            return img
        return crop_resize_tensor(img, crop, selected[k] if per_camera else resize)

    eps = _episodes(src)
    for k, (i, a, b) in enumerate(eps):
        _copy_frames(src, dst, range(a, b), image_fn=fn)
        dst.save_episode()
        _log(ctx, (k + 1) / len(eps), f"crop/resize episode {i}")
    dst.finalize()
    from linker_lerobot.data.lineage import finish_lineage

    finish_lineage(
        src,
        dst,
        out,
        "crop_resize",
        {
            "crop": crop,
            "resize": {key: list(size) for key, size in selected.items()} if per_camera else resize,
            "cameras": keys,
            "interpolation": "bilinear",
            "antialias": True,
            "padding": "zero_outside_bounds",
            "version": 1,
        },
    )
    return Path(out)


@offline_operation
def trim_episode(root: Path, out: Path, episode_index: int, start_t: float, end_t: float, ctx=None) -> Path:
    """Keep only ``[start_t, end_t]`` seconds of ``episode_index``; other episodes copied unchanged."""
    src = _load(root)
    dst = _create_like(src, out)
    eps = _episodes(src)
    for k, (i, a, b) in enumerate(eps):
        if i == episode_index:
            fps = src.meta.fps
            a2 = a + max(0, int(round(start_t * fps)))
            b2 = a + min(b - a, int(round(end_t * fps)) + 1)
            if b2 - a2 < 2:
                raise ValueError("trim window too short")
            _copy_frames(src, dst, range(a2, b2))
        else:
            _copy_frames(src, dst, range(a, b))
        dst.save_episode()
        _log(ctx, (k + 1) / len(eps), f"trim: episode {i}")
    dst.finalize()
    from linker_lerobot.data.lineage import finish_lineage

    finish_lineage(src, dst, out, "trim", {"episode": episode_index, "start_s": start_t, "end_s": end_t})
    return Path(out)


@offline_operation
def delete_episodes(root: Path, out: Path, episodes: list[int], ctx=None) -> Path:
    from lerobot.datasets.dataset_tools import delete_episodes as _del

    src = _load(root)
    from linker_lerobot.data.capture import load_manifest

    if load_manifest(root):
        dst = _create_like(src, out)
        for index, a, b in _episodes(src):
            if index not in episodes:
                _copy_frames(src, dst, range(a, b))
                dst.save_episode()
        dst.finalize()
        from linker_lerobot.data.lineage import finish_lineage

        finish_lineage(src, dst, out, "delete", {"episodes": episodes})
        return Path(out)
    _log(ctx, 0.1, f"deleting episodes {episodes}")
    _del(src, episodes, output_dir=_fresh(out))
    return Path(out)


@offline_operation
def remove_features(root: Path, out: Path, features: list[str], ctx=None) -> Path:
    from lerobot.datasets.dataset_tools import remove_feature

    src = _load(root)
    from linker_lerobot.data.capture import load_manifest

    if load_manifest(root) and any(
        k.startswith("linker.") or k in {"action", "observation.state", "sub_task_index"} for k in features
    ):
        raise ValueError("Removing capture protocol fields would invalidate training semantics")
    _log(ctx, 0.1, f"removing {features}")
    remove_feature(src, features, output_dir=_fresh(out))
    from linker_lerobot.data.lineage import finish_lineage

    finish_lineage(src, src, out, "remove_features", {"features": features})
    return Path(out)


@offline_operation
def merge(roots: list[Path], out: Path, ctx=None, *, allow_mixed_configuration=False) -> Path:
    from lerobot.datasets.dataset_tools import merge_datasets
    from linker_lerobot.data.schema import validate_schema

    if len(roots) < 2:
        raise ValueError("merge needs at least two datasets")
    from linker_lerobot.data.capture import MANIFEST, load_manifest
    from linker_lerobot.data.store import atomic_write_json
    from linker_lerobot.hardware_contract import (
        assert_matching,
        load_dataset_contract,
        propagate_dataset_contract,
    )

    contracts = [load_dataset_contract(root) for root in roots]
    if any(contracts) and not all(contracts):
        raise ValueError("Cannot merge bound and unbound hardware datasets")
    if all(contracts):
        for contract in contracts[1:]:
            assert_matching(contracts[0], contract)
    manifests = [load_manifest(r) for r in roots]
    from linker_lerobot.hardware_contract import shared_hardware

    shared_hardware(
        [
            ep.get("robot_descriptor", {})
            for manifest in manifests
            if manifest
            for ep in manifest["episodes"].values()
        ]
    )
    from linker_lerobot.data.readiness import require_ready

    for root in roots:
        require_ready(root)
    if any(manifests) and not all(manifests):
        raise ValueError("Cannot merge legacy and versioned capture data")
    if all(manifests) and not allow_mixed_configuration:
        signatures = {
            (
                ep.get("calibration_snapshot", {}).get("sha256"),
                json.dumps(ep.get("preprocessing", {}), sort_keys=True),
            )
            for m in manifests
            for ep in m["episodes"].values()
        }
        if len(signatures) > 1:
            raise ValueError("Different calibration/ROI; explicitly allow mixed configurations to merge")
    infos = [json.loads((Path(r) / "meta" / "info.json").read_text()) for r in roots]
    for info in infos[1:]:
        validate_schema(info["features"], info["fps"], infos[0]["features"], infos[0]["fps"])
    datasets = [_load(r) for r in roots]
    _log(ctx, 0.1, f"merging {len(datasets)} datasets")
    merge_datasets(datasets, output_repo_id=f"linker/{Path(out).name}", output_dir=_fresh(out))
    if all(manifests):
        import copy
        import shutil

        result = copy.deepcopy(manifests[0])
        result["finalized"] = False
        result["episodes"] = {}
        result["rl_compatible"] = all(m.get("rl_compatible", True) for m in manifests)
        for r, m in zip(roots, manifests, strict=True):
            for key in sorted(m["episodes"], key=int):
                ep = copy.deepcopy(m["episodes"][key])
                ep["lerobot_episode_index"] = len(result["episodes"])
                result["episodes"][str(ep["lerobot_episode_index"])] = ep
            artifacts = Path(r) / "meta/linker/artifacts"
            if artifacts.exists():
                shutil.copytree(artifacts, Path(out) / "meta/linker/artifacts", dirs_exist_ok=True)
        result["lineage"].append(
            {
                "operation": "merge",
                "sources": [str(r) for r in roots],
                "allow_mixed_configuration": allow_mixed_configuration,
            }
        )
        atomic_write_json(Path(out) / MANIFEST, result)
        from linker_lerobot.data.training import recompute_masked_stats

        recompute_masked_stats(Path(out))
        if any(load_manifest(root) != initial for root, initial in zip(roots, manifests, strict=True)):
            raise ValueError("Annotations changed during merge")
        result["finalized"] = True
        atomic_write_json(Path(out) / MANIFEST, result)
        from linker_lerobot.data.lineage import register_derived_views

        register_derived_views(out, result)
    if all(contracts):
        propagate_dataset_contract(
            roots[0], out, "merge", {"source_contracts": [c["semantics_sha256"] for c in contracts]}
        )
    return Path(out)


@offline_operation
def recompute_stats(root: Path, ctx=None) -> Path:
    """Recompute ``meta/stats.json`` from the per-episode stats (after manual edits)."""
    import pyarrow.dataset as pds

    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import write_stats
    from linker_lerobot.data.capture import load_manifest
    from linker_lerobot.hardware_contract import (
        DATASET_FILE,
        assert_matching,
        build_contract,
        read_json,
        shared_execution,
        shared_hardware,
        validate_contract,
        write_dataset_contract,
    )

    root = Path(root)
    path = root / DATASET_FILE
    previous = validate_contract(read_json(path)) if path.exists() else None
    manifest = load_manifest(root)
    if manifest:
        descriptors = [ep.get("robot_descriptor", {}) for ep in manifest["episodes"].values()]
        hardware = shared_hardware(descriptors)
        if previous and shared_execution(descriptors) != previous["semantics"].get("execution"):
            raise ValueError("Capture execution differs from the hardware binding")
        if previous and hardware != previous["semantics"]["hardware"]:
            raise ValueError("Capture descriptors differ from the hardware binding")
    if previous:
        assert_matching(
            previous,
            build_contract(
                read_json(root / "meta/info.json"),
                previous["semantics"]["hardware"],
                preprocessing=previous["semantics"]["preprocessing"],
                execution=previous["semantics"].get("execution"),
            ),
        )
    stats_list = []
    # LeRobot's metadata loader intentionally drops stats columns; read the source parquet.
    episodes = pds.dataset(str(Path(root) / "meta" / "episodes"), format="parquet")
    for ep in episodes.to_table().to_pylist():
        ep_stats = {k[len("stats/") :]: v for k, v in ep.items() if k.startswith("stats/")}
        if ep_stats:
            stats_list.append(_unflatten_stats(ep_stats))
    if not stats_list:
        raise ValueError("no per-episode stats found in meta/episodes")
    write_stats(aggregate_stats(stats_list), Path(root))
    from linker_lerobot.data.training import recompute_masked_stats

    recompute_masked_stats(Path(root))
    if previous and not manifest:
        write_dataset_contract(
            root,
            {
                "hardware": previous["semantics"]["hardware"],
                "execution": previous["semantics"].get("execution"),
            },
            preprocessing=previous["semantics"]["preprocessing"],
        )
    _log(ctx, 1.0, "stats recomputed")
    return Path(root)


def _unflatten_stats(flat: dict) -> dict:
    out: dict = {}
    for k, v in flat.items():
        feat, _, stat = k.rpartition("/")
        out.setdefault(feat, {})[stat] = np.asarray(v)
    return out


@offline_operation
def split(root: Path, out: Path, splits: dict[str, float | list[int]], ctx=None) -> dict[str, Path]:
    """Split into named subsets (fractions summing to <= 1 or explicit episode lists) -> ``{name: root}``."""
    from lerobot.datasets.dataset_tools import split_dataset

    src = _load(root)
    from linker_lerobot.data.capture import load_manifest

    manifest = load_manifest(root)
    if manifest:
        groups = {}
        for key, ep in manifest["episodes"].items():
            groups.setdefault(ep.get("session_id") or ep["id"], []).append(int(key))
        assignments = {}
        if all(isinstance(value, list) for value in splits.values()):
            seen = set()
            for name, indices in splits.items():
                selected = set(indices)
                if seen & selected or not selected <= {int(k) for k in manifest["episodes"]}:
                    raise ValueError("Split episode lists overlap or reference missing episodes")
                if any(selected & set(g) and not set(g) <= selected for g in groups.values()):
                    raise ValueError("Episodes from one collection session must stay in the same split")
                assignments[name] = sorted(selected)
                seen |= selected
        elif all(isinstance(value, (float, int)) for value in splits.values()):
            if any(v < 0 for v in splits.values()) or sum(splits.values()) > 1.000001:
                raise ValueError("Split fractions must be nonnegative and sum to at most one")
            ordered, cursor, cumulative = sorted(groups), 0, 0.0
            for name, fraction in splits.items():
                cumulative += fraction
                end = min(len(ordered), round(cumulative * len(ordered)))
                assignments[name] = sorted(i for group in ordered[cursor:end] for i in groups[group])
                cursor = end
        else:
            raise ValueError("Use either fractions or explicit episode lists")
        for name, selected in assignments.items():
            if not selected:
                raise ValueError(f"Split {name!r} has no complete collection sessions")
            if Path(name).name != name or name in {".", ".."}:
                raise ValueError("Invalid split name")
        _fresh(out)
        results = {}
        for name, selected in assignments.items():
            target = Path(out) / name
            delete_episodes(root, target, [int(k) for k in manifest["episodes"] if int(k) not in selected])
            results[name] = target
        return results
    _log(ctx, 0.1, f"splitting {root} into {list(splits)}")
    result = split_dataset(src, splits, output_dir=_fresh(out))
    return {name: Path(ds.root) for name, ds in result.items()}


@offline_operation
def fk_augment(
    root: Path,
    out: Path,
    urdf_path: Path | str,
    ee_frame: str,
    side: str = "right",
    joint_names: list[str] | None = None,
    ctx=None,
) -> Path:
    """Add ``{side}_ee_pos_{x,y,z}`` / ``{side}_ee_ori_{x,y,z,w}`` computed by FK from ``observation.state``.

    ``joint_names`` are URDF joint names in state order; defaults to the ``{side}_arm.<joint>.pos`` entries of
    ``observation.state`` (stripped of prefix/suffix).
    """
    import pyarrow.dataset as pds

    from lerobot.datasets.dataset_tools import add_features
    from linker_lerobot.kinematics import RobotModel

    src = _load(root)
    names = list(src.meta.features["observation.state"]["names"])
    prefix = f"{side}_arm."
    if joint_names is None:
        joint_names = [
            n[len(prefix) : -len(".pos")] for n in names if n.startswith(prefix) and n.endswith(".pos")
        ]
    cols = [names.index(f"{prefix}{j}.pos") for j in joint_names]
    if not cols:
        raise ValueError(f"no {prefix}*.pos columns found in observation.state")
    model = RobotModel(urdf_path, ee_frame, joint_names)
    table = pds.dataset(str(Path(root) / "data"), format="parquet").to_table(
        columns=["index", "observation.state"]
    )
    order = np.argsort(table.column("index").to_numpy())
    state = np.stack(table.column("observation.state").to_numpy(zero_copy_only=False))[order].astype(
        np.float64
    )
    ee = np.zeros((len(state), 7), dtype=np.float32)
    for i, row in enumerate(state):
        pos, quat = model.fk(row[cols])
        ee[i, :3], ee[i, 3:] = pos, quat
        if ctx is not None and i % 500 == 0:
            ctx.progress(0.1 + 0.6 * i / max(1, len(state)), f"fk {i}/{len(state)}")
    feature_names = [f"{side}_ee_pos_{a}" for a in "xyz"] + [f"{side}_ee_ori_{a}" for a in "xyzw"]
    new = {
        n: (ee[:, k].copy(), {"dtype": "float32", "shape": (1,), "names": None})
        for k, n in enumerate(feature_names)
    }
    _log(ctx, 0.8, "writing augmented dataset")
    add_features(src, new, output_dir=_fresh(out))
    import hashlib

    from linker_lerobot.data.lineage import finish_lineage

    finish_lineage(
        src,
        src,
        out,
        "fk_augment",
        {
            "urdf_sha256": hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest(),
            "ee_frame": ee_frame,
            "side": side,
        },
    )
    return Path(out)
