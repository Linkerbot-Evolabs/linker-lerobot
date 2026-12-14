"""Prepare matched PI0.5 prompts and spatially registered teacher/student images."""

from dataclasses import dataclass
from math import pi

import numpy as np
import torch
from PIL import Image

from lerobot.lerobot_types import TransitionKey
from lerobot.policies.pi05.processor_pi05 import (
    Pi05PrepareStateTokenizerProcessorStep,
    configure_pi05_recap_processor,
    make_pi05_pre_post_processors,
)
from lerobot.processor import (
    NormalizerProcessorStep,
    ObservationProcessorStep,
    ProcessorStep,
    ProcessorStepRegistry,
    TokenizerProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.tokenizer_processor import PromptWithTruncatableInstruction
from lerobot.utils.constants import OBS_STATE

from .configuration_sla_pi05 import SLAPI05Config, validate_state_indices

PADDING_PREFIX = "observation.sla_padding_mask."
RECAP_TAG = "_sla_recap_tag"


@ProcessorStepRegistry.register(name="sla_resize_images")
@dataclass
class SLAResizeImages(ObservationProcessorStep):
    image_keys: list[str]
    size: int = 224

    def observation(self, observation):
        result = observation.copy()
        for key in self.image_keys:
            if key not in observation:
                continue
            images = observation[key]
            if images.ndim != 4:
                raise ValueError(f"SLA expects batched RGB images at {key}, got {images.shape}")
            if images.shape[1] != 3:
                if images.shape[-1] != 3:
                    raise ValueError(f"SLA expects RGB at {key}, got {images.shape}")
                images = images.permute(0, 3, 1, 2)
            batch, _, h, w = images.shape
            ratio = max(w / self.size, h / self.size)
            rh, rw = int(h / ratio), int(w / ratio)
            top, left = (self.size - rh) // 2, (self.size - rw) // 2
            mask = torch.zeros((batch, self.size, self.size), device=images.device, dtype=torch.bool)
            mask[:, top : top + rh, left : left + rw] = True
            # OpenPI converts normalized LeRobot RGB to uint8 before PIL resizing.
            if images.dtype != torch.uint8:
                images = images.mul(255).clamp(0, 255).byte()
            if (h, w) != (self.size, self.size):
                arrays = images.permute(0, 2, 3, 1).cpu().numpy()
                output = np.zeros((batch, self.size, self.size, 3), dtype=np.uint8)
                for i, array in enumerate(arrays):
                    output[i, top : top + rh, left : left + rw] = Image.fromarray(array).resize(
                        (rw, rh), Image.Resampling.BILINEAR
                    )
                images = torch.from_numpy(output).permute(0, 3, 1, 2).to(images.device)
            result[key] = images.float() / 255
            result[PADDING_PREFIX + key] = mask
        return result

    def get_config(self):
        return {"image_keys": self.image_keys, "size": self.size}

    def transform_features(self, features):
        return features


@ProcessorStepRegistry.register(name="sla_prepare_prompt")
@dataclass
class SLAPreparePrompt(ProcessorStep):
    state_dropout_prob: float = 0.25
    recap_enabled: bool = False
    state_indices: list[int] | None = None

    def __call__(self, transition):
        state = transition[TransitionKey.OBSERVATION][OBS_STATE]
        data = transition[TransitionKey.COMPLEMENTARY_DATA].copy()
        tasks = data["task"]
        tags = data.pop(RECAP_TAG) if self.recap_enabled else [""] * len(tasks)
        if state.ndim != 2 or len(tasks) != len(state):
            raise ValueError("SLA expects one state vector and task per sample")
        if self.state_indices is not None:
            validate_state_indices(self.state_indices, state.shape[-1])
            state = state[:, self.state_indices]
        bins = np.digitize(state.detach().cpu().numpy(), np.linspace(-1, 1, 257)[:-1]) - 1
        keep = np.ones(len(state), dtype=bool)
        # LeRobot's offline validation also passes labeled actions under no_grad.
        if (
            transition.get(TransitionKey.ACTION) is not None
            and torch.is_grad_enabled()
            and self.state_dropout_prob
        ):
            keep = torch.rand(len(state), device="cpu").numpy() >= self.state_dropout_prob
        prompts = []
        for task, values, include_state, tag in zip(tasks, bins, keep, tags, strict=True):
            task = task.strip().replace("_", " ").replace("\n", " ")
            state_text = ", State: " + " ".join(map(str, values)) if include_state else ""
            suffix = f"{state_text};\nAction: "
            if self.recap_enabled:
                prompts.append(
                    PromptWithTruncatableInstruction("Task: ", task, tag + suffix, " " if tag else "")
                )
            else:
                prompts.append(f"Task: {task}{suffix}")
        data["task"] = prompts
        return {**transition, TransitionKey.COMPLEMENTARY_DATA: data}

    def get_config(self):
        return {
            "state_dropout_prob": self.state_dropout_prob,
            "recap_enabled": self.recap_enabled,
            "state_indices": self.state_indices,
        }

    def transform_features(self, features):
        return features


def reconcile_sla_processors(config: SLAPI05Config, preprocessor, postprocessor):
    """Apply SLA semantics when importing baseline PI05 or resuming with new dataset features."""
    steps = []
    for step in preprocessor.steps:
        if isinstance(step, SLAResizeImages):
            continue
        if isinstance(step, Pi05PrepareStateTokenizerProcessorStep | SLAPreparePrompt):
            steps.append(SLAResizeImages(list(config.image_features)))
            steps.append(
                SLAPreparePrompt(config.state_dropout_prob, config.recap_enabled, config.state_indices)
            )
        else:
            steps.append(step)
        if isinstance(step, TokenizerProcessorStep):
            step.max_length = config.tokenizer_max_length
            step.reject_overflow = False
            step.truncation = True
    preprocessor.steps = steps
    configure_pi05_recap_processor(preprocessor, config, prompt_type=SLAPreparePrompt, tag_key=RECAP_TAG)
    for step in [*steps, *postprocessor.steps]:
        if isinstance(step, NormalizerProcessorStep | UnnormalizerProcessorStep):
            step.openpi_quantiles = True
            step.to(dtype=torch.float64)


def make_sla_pi05_pre_post_processors(config: SLAPI05Config, dataset_stats=None):
    pre, post = make_pi05_pre_post_processors(config, dataset_stats)
    reconcile_sla_processors(config, pre, post)
    return pre, post


def restore_camera_order(config, batch, images, img_masks):
    """Keep each camera in its configured slot when PI05 appends missing views."""
    keys = list(config.image_features)
    if all(key in batch for key in keys):
        return images, img_masks
    ordered = [key for key in keys if key in batch] + [key for key in keys if key not in batch]
    by_key = dict(zip(ordered, zip(images, img_masks, strict=True), strict=True))
    return [by_key[key][0] for key in keys], [by_key[key][1] for key in keys]


def augment_student_images(images: list[torch.Tensor]) -> list[torch.Tensor]:
    """Augmax ColorJitter used by SLA, with one random transform per row shared by all views."""
    batch = images[0].shape[0]
    device = images[0].device
    # augmax 0.4.1 adjusts HSV value and hue. Its saturation call discards its return value.
    draws = torch.rand(4, batch, 1, 1, 1, device=device)
    brightness = draws[0] * 0.6 - 0.3
    contrast = draws[1] * 0.8 - 0.4
    hue_delta = draws[2] * 0.2 - 0.1
    apply = draws[3] < 0.5
    slant = torch.tan((contrast + 1) * (pi / 4))
    p1 = slant / (2 * (1 + slant))
    channel_offsets = torch.tensor([5, 3, 1], device=device).view(1, 3, 1, 1)

    result = []
    for image in images:
        rgb = image * 0.5 + 0.5
        value, index = rgb.max(dim=1, keepdim=True)
        span = value - rgb.amin(dim=1, keepdim=True)
        second = rgb.gather(1, (index + 1) % 3)
        third = rgb.gather(1, (index + 2) % 3)
        hue = torch.where(span == 0, 0.0, (2 * index + (second - third) / span) / 6) + hue_delta
        saturation = torch.where(value == 0, 0.0, span / value)
        value = torch.where(brightness < 0, value * (1 + brightness), value * (1 - brightness) + brightness)
        value = torch.where(
            value < p1,
            value / slant,
            torch.where(value > 1 - p1, value / slant + 1 - 1 / slant, slant * (value - 0.5) + 0.5),
        )
        k = (channel_offsets + hue * 6) % 6
        rgb = value - value * saturation * torch.minimum(k, 4 - k).clamp(0, 1)
        result.append(torch.where(apply, rgb * 2 - 1, image))
    return result
