# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Offline SLA targets, joined by absolute frame identity without modifying the dataset."""

import copy
import hashlib
import json
import tempfile
from pathlib import Path

import PIL
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.data import Dataset

from lerobot.configs.types import NormalizationMode
from lerobot.datasets.recap import IDENTITY_FIELDS, RecapDataset
from lerobot.utils.feature_utils import dataset_to_policy_features

from .configuration_sla_pi05 import SLAPI05Config
from .processor_sla_pi05 import SLAResizeImages
from .teacher import SLA_MASK, SLA_TARGETS, SLATeacher


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _contract(dataset, source, policy):
    cameras = dataset.meta.camera_keys
    if not cameras or dataset.meta.depth_keys or policy.empty_cameras:
        raise ValueError("SLA cache requires RGB cameras without depth or empty camera slots")
    if (
        not policy.training_initialization_path
        and policy.image_features
        and list(policy.image_features) != cameras
    ):
        raise ValueError("SLA cache camera order differs from the policy")
    if source.streaming or source.image_transforms.enable:
        raise ValueError("SLA cache requires local, non-streaming data without dataset image transforms")
    if policy.normalization_mapping.get("VISUAL") != NormalizationMode.IDENTITY:
        raise ValueError("SLA cache requires identity RGB normalization")
    return {
        "repo_id": dataset.repo_id,
        "revision": source.revision,
        "metadata": {
            name: _file_hash(Path(dataset.meta.root) / "meta" / name)
            for name in ("info.json", "stats.json", "tasks.parquet")
        },
        "cameras": cameras,
        "preprocessing": {
            "recipe": "sla-rgb-uint8-pil-bilinear-letterbox-siglip-v1",
            "pillow": PIL.__version__,
            "video_backend": source.video_backend,
            "image_resolution": list(policy.image_resolution),
            "ignore_img_padding_area": policy.ignore_img_padding_area,
            "use_vggt_pe": policy.use_vggt_pe,
        },
        "vggt_dim": policy.vggt_dim,
        "vggt_layers_align": policy.vggt_layers_align,
        "vggt_adapt_layers_align": policy.vggt_adapt_layers_align,
    }


def _identity(item):
    return tuple(int(item[key]) for key in IDENTITY_FIELDS)


def _row_hash(item, contract, targets, mask):
    # Verify decoded pixels as well as the tensors actually consumed, without reading a whole
    # multi-GB cache at startup or depending on the dataset's absolute location.
    digest = hashlib.sha256(json.dumps([contract, _identity(item)], sort_keys=True).encode())
    for value in (*(item[key] for key in contract["cameras"]), targets, mask):
        value = value.contiguous()
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.view(torch.uint8).numpy())
    return digest.hexdigest()


def _validate_tensors(targets, mask, contract):
    tokens = len(contract["cameras"]) * 256
    if (
        targets.dtype != torch.bfloat16
        or targets.ndim != (3 if contract["vggt_adapt_layers_align"] else 2)
        or targets.shape[-2:] != (tokens, 2 * contract["vggt_dim"])
        or targets.shape[0] == 0
        or mask.dtype != torch.bool
        or mask.shape != (tokens,)
    ):
        raise ValueError("Invalid SLA cache target or mask shape/dtype")


@torch.inference_mode()
def write_sla_cache(dataset, source, policy, output, *, shard_size=32):
    """Generate one frame at a time; only publish a complete cache, never overwrite a run."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not len(dataset) or shard_size <= 0:
        raise ValueError("SLA cache requires a nonempty dataset and positive shard_size")
    policy = copy.copy(policy)
    contract = _contract(dataset, source, policy)
    cameras = contract["cameras"]
    features = dataset_to_policy_features(dataset.meta.features)
    policy.input_features = {key: features[key] for key in cameras}
    teacher = SLATeacher(policy)
    model, weights = teacher.checkpoint()
    contract["teacher"] = {"model": model, "sha256": _file_hash(weights)}
    resize = SLAResizeImages(cameras, size=policy.image_resolution[0])
    frames, seen = [], set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sla-") as work:
        staging = Path(work) / "cache"
        staging.mkdir()
        shard = {}
        for row in range(len(dataset)):
            item = dataset[row]
            ids = _identity(item)
            if ids[0] in seen or min(ids) < 0:
                raise ValueError(f"Invalid or duplicate SLA frame identity: {ids}")
            seen.add(ids[0])
            batch = resize.observation({key: item[key].unsqueeze(0) for key in cameras})
            images = [batch[key].to(policy.device) * 2 - 1 for key in cameras]
            valid = [torch.ones(1, dtype=torch.bool, device=policy.device) for _ in images]
            targets, mask = teacher(batch, images, valid)
            targets, mask = targets[0].cpu().contiguous(), mask[0].cpu().contiguous()
            _validate_tensors(targets, mask, contract)
            if not torch.isfinite(targets).all():
                raise ValueError(f"Non-finite SLA targets at frame {ids[0]}")
            frames.append([*ids, _row_hash(item, contract, targets, mask)])
            shard[f"{row}.targets"] = targets
            shard[f"{row}.mask"] = mask
            if len(shard) == 2 * shard_size or row + 1 == len(dataset):
                save_file(shard, staging / f"{row // shard_size:06d}.safetensors")
                shard.clear()
        manifest = {"version": 1, "contract": contract, "shard_size": shard_size, "frames": frames}
        payload = json.dumps(manifest, separators=(",", ":")).encode()
        (staging / "manifest.json").write_bytes(payload)
        staging.rename(output)
    return hashlib.sha256(payload).hexdigest()


class SLACacheDataset(Dataset):
    """Overlay on a LeRobotDataset, optionally already annotated with RECAP."""

    def __init__(self, dataset, cfg):
        source, policy = cfg.dataset, cfg.policy
        if not isinstance(policy, SLAPI05Config) or not source.sla_cache or cfg.rename_map:
            raise ValueError("SLA cache requires policy.type=sla_pi05, dataset.sla_cache and no rename_map")
        self.root = Path(source.sla_cache).expanduser().resolve()
        payload = (self.root / "manifest.json").read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if source.sla_cache_sha256 is not None and source.sla_cache_sha256 != digest:
            raise ValueError("SLA cache manifest SHA-256 mismatch")
        metadata = json.loads(payload)
        self.shard_size = metadata["shard_size"]
        if metadata["version"] != 1 or type(self.shard_size) is not int or self.shard_size <= 0:
            raise ValueError("Unsupported SLA cache format or shard size")
        self.contract = metadata["contract"]
        for key, value in _contract(dataset, source, policy).items():
            if self.contract.get(key) != value:
                raise ValueError(f"SLA cache {key} mismatch")
        teacher = self.contract["teacher"]
        if teacher["model"] not in ("vggt", "omnivggt") or policy.align_target_model not in (
            "auto",
            teacher["model"],
        ):
            raise ValueError("SLA cache teacher model mismatch")
        if policy.vggt_weight_path:
            model, path = SLATeacher(policy).checkpoint()
            if teacher != {"model": model, "sha256": _file_hash(path)}:
                raise ValueError("SLA cache teacher weights mismatch")
        self.rows = {}
        for row, frame in enumerate(metadata["frames"]):
            *ids, fingerprint = frame
            if len(ids) != len(IDENTITY_FIELDS) or any(type(i) is not int or i < 0 for i in ids):
                raise ValueError("Invalid SLA frame identity")
            if ids[0] in self.rows:
                raise ValueError("Duplicate SLA cache index")
            self.rows[ids[0]] = (row, tuple(ids), fingerprint)
        self.dataset = dataset
        columns = dataset.hf_dataset.select_columns(list(IDENTITY_FIELDS)).with_format("numpy")
        if not len(columns):
            raise ValueError("SLA cache requires a nonempty dataset selection")
        for block in columns.iter(batch_size=65536):
            for ids in zip(*(block[key].reshape(-1) for key in IDENTITY_FIELDS), strict=True):
                self._lookup(ids)
        source.sla_cache, source.sla_cache_sha256 = str(self.root), digest

    def _lookup(self, ids):
        entry = self.rows.get(ids[0])
        if entry is None or entry[1] != ids:
            raise ValueError(f"SLA cache missing or mismatched frame identity: {ids}")
        return entry

    def for_episode_subset(self, dataset):
        subset = copy.copy(self)
        if isinstance(self.dataset, RecapDataset):
            dataset = self.dataset.for_episode_subset(dataset)
        subset.dataset = dataset
        return subset

    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = dict(self.dataset[index])
        row, ids, expected = self._lookup(_identity(item))
        with safe_open(self.root / f"{row // self.shard_size:06d}.safetensors", framework="pt") as shard:
            targets = shard.get_tensor(f"{row}.targets")
            mask = shard.get_tensor(f"{row}.mask")
        _validate_tensors(targets, mask, self.contract)
        if _row_hash(item, self.contract, targets, mask) != expected:
            raise ValueError(f"SLA cache pixels or tensors changed at frame {ids[0]}")
        item[SLA_TARGETS], item[SLA_MASK] = targets, mask
        return item
