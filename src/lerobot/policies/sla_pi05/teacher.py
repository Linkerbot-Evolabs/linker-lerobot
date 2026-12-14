"""Frozen Spatial-Forcing VGGT feature extraction for LeRobot training batches."""

from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from .configuration_sla_pi05 import SLAPI05Config
from .processor_sla_pi05 import PADDING_PREFIX

SLA_TARGETS = "complementary_info.sla_targets"
SLA_MASK = "complementary_info.sla_mask"


def _make_aggregator(target):
    if target == "vggt":
        from vggt.models.aggregator import Aggregator

        return Aggregator()

    from omnivggt.layers.vision_transformer import vit_large
    from omnivggt.models.omnivggt_aggregator import ZeroAggregator

    class CheckpointOmniAggregator(ZeroAggregator):
        def __build_patch_embed__(self, patch_embed, img_size, patch_size, num_register_tokens, **kwargs):
            # OmniVGGT's builder also downloads DINOv2. The published teacher already
            # supplies all 343 patch_embed weights, including the ViT register tokens.
            if patch_embed != "dinov2_vitl14_reg":
                raise ValueError(f"Unexpected OmniVGGT patch encoder {patch_embed}")
            self.patch_embed = vit_large(
                img_size=img_size,
                patch_size=patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=True,
                interpolate_offset=0.0,
                block_chunks=0,
                init_values=1.0,
            )

    return CheckpointOmniAggregator(pose_hidden_dim=9)


class SLATeacher:
    """Load the upstream aggregator only on the first online training batch.

    A plain object keeps these fixed external weights out of the student optimizer,
    DDP state synchronization, and deployable policy checkpoints.
    """

    def __init__(self, config: SLAPI05Config):
        self.config = config
        self.model = None

    def checkpoint(self) -> tuple[str, Path]:
        path = self.config.vggt_weight_path
        if not path:
            raise ValueError(f"SLA training requires vggt_weight_path or both {SLA_TARGETS} and {SLA_MASK}")
        path = Path(path).expanduser()
        target = self.config.align_target_model
        if target == "auto":
            if "omnivggt" in str(path).lower() or (path / "OmniVGGT.safetensors").is_file():
                target = "omnivggt"
            elif "vggt" in str(path).lower() or (path / "model.pt").is_file():
                target = "vggt"
            else:
                raise ValueError("Specify align_target_model for this VGGT checkpoint path")
        if path.is_dir():
            path /= "OmniVGGT.safetensors" if target == "omnivggt" else "model.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        return target, path

    def _load(self, device):
        target, path = self.checkpoint()
        try:
            # The checkpoint replaces every randomly initialized parameter. Lazy
            # construction on a resumed run must preserve the student's RNG.
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                model = _make_aggregator(target)
        except ImportError as exc:
            raise ImportError(
                "Online SLA training requires Spatial-Forcing/SLA/src on PYTHONPATH and its VGGT dependencies"
            ) from exc
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            weights = load_file(path)
        else:
            weights = torch.load(path, map_location="cpu", weights_only=True)
        # Full teacher checkpoints also contain task heads. Require every aggregator
        # parameter so a wrong or partial checkpoint cannot supervise with random weights.
        model.load_state_dict(
            {k.removeprefix("aggregator."): v for k, v in weights.items() if k.startswith("aggregator.")}
        )
        self.model = model.requires_grad_(False).eval().to(device)

    @torch.no_grad()
    def __call__(self, batch, images, img_masks):
        device = images[0].device
        if SLA_TARGETS in batch or SLA_MASK in batch:
            if SLA_TARGETS not in batch or SLA_MASK not in batch:
                raise ValueError(f"Provide both {SLA_TARGETS} and {SLA_MASK}")
            return batch[SLA_TARGETS].detach().to(device, torch.bfloat16), batch[SLA_MASK].to(
                device, torch.bool
            )
        if self.model is None:
            self._load(device)
        self.model.to(device)
        from vggt.heads.utils import custom_pooling
        from vggt.utils.load_fn import preprocess_images_from_openpi

        camera_keys = list(self.config.image_features)
        bs, _, h, w = images[0].shape
        gh, gw = h // 14, w // 14
        padding_masks, masks = [], []
        for key, valid in zip(camera_keys, img_masks, strict=True):
            padding = batch.get(PADDING_PREFIX + key)
            if padding is None:
                if key in batch and tuple(batch[key].shape[-2:]) != (h, w):
                    raise ValueError("Use the SLA image processor to provide letterbox masks")
                padding = torch.ones((bs, h, w), dtype=torch.bool, device=device)
            padding = padding.to(device, torch.bool)
            padding_masks.append(padding)
            valid = valid[:, None].expand(-1, gh * gw)
            if self.config.ignore_img_padding_area:
                token_mask = F.interpolate(padding[:, None].float(), size=(gh, gw), mode="nearest")
                valid = valid & token_mask.flatten(1).bool()
            masks.append(valid)
        mask = torch.cat(masks, dim=1)
        feature_layer = None if self.config.vggt_adapt_layers_align else self.config.vggt_layers_align
        targets = []
        chunk_count = ceil(bs / self.config.align_feature_batch_size)
        boundaries = np.linspace(0, bs, chunk_count + 1, dtype=int)
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
            teacher_images = []
            for image, padding in zip(images, padding_masks, strict=True):
                chunk = image[start:stop]
                rgb = (chunk * 0.5 + 0.5).clamp(0, 1)
                # The reference checks the entire camera view in each balanced teacher chunk.
                keep_rgb = chunk.any() & padding[start:stop].unsqueeze(1)
                teacher_images.append(torch.where(keep_rgb, rgb, 1.0))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                inputs = preprocess_images_from_openpi(teacher_images)
                # The upstream aggregator normalizes this stacked view tensor and then
                # calls .view(); keep it contiguous so batch > 1 does not hit a stride error.
                inputs = inputs.contiguous()
                hidden, patch_start = self.model(inputs, feature_layer=feature_layer)
            height, width = inputs.shape[-2:]
            patch = self.model.patch_size
            ref = hidden[0].new_empty((inputs.shape[0], mask.shape[1], 1))
            pooled = [
                custom_pooling(
                    layer[:, :, patch_start:],
                    (height // patch, width // patch),
                    (height, width),
                    ref,
                    "bilinear",
                    self.config.use_vggt_pe,
                )
                for layer in hidden
            ]
            features = torch.stack(pooled, 1) if self.config.vggt_adapt_layers_align else pooled[0]
            targets.append(features.to(torch.bfloat16))
        return torch.cat(targets), mask
