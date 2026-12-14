"""PyTorch SLA policy with OpenPI-aligned PI0.5 action sampling."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from lerobot.policies.pi05.modeling_pi05 import PI05Policy, PI05Pytorch, make_att_2d_masks
from lerobot.policies.pi05.rtc import build_flow_matching_inputs, reduce_training_loss
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from .configuration_sla_pi05 import SLAPI05Config
from .projector import AlignProjector


class SLAPI05Pytorch(PI05Pytorch):
    def __init__(self, config: SLAPI05Config, rtc_processor=None):
        super().__init__(config, rtc_processor)
        language = self.paligemma_with_expert.paligemma.model.language_model
        self.align_projector = AlignProjector(language.config.hidden_size, config)
        self.align_projector.train(self.training)
        depth = len(language.layers)
        index = config.vla_layers_align
        if not config.vla_adapt_layers_align and not -depth <= index < depth:
            raise ValueError(f"vla_layers_align must identify one of the {depth} language blocks")
        self.capture_layer = index % depth

    def _configure_native_training(self):
        # Spatial supervision needs derivatives through PaliGemma's vision tokens.
        # The action expert's vocabulary projection is unused and untied.
        pg = self.paligemma_with_expert
        pg.gemma_expert.lm_head.requires_grad_(False)
        if pg.paligemma.lm_head.weight is not pg.paligemma.model.language_model.embed_tokens.weight:
            pg.paligemma.lm_head.requires_grad_(False)
        return {
            "scope": "PaliGemma, action expert, action/time heads and spatial projector",
            "vision_encoder_frozen": self.config.freeze_vision_encoder,
        }

    def _joint_hidden(self, prefix, suffix, mask, positions, condition, image_token_count):
        from lerobot.policies.pi05.native_alignment.runtime import joint_layer

        language = self.paligemma_with_expert.paligemma.model.language_model
        expert = self.paligemma_with_expert.gemma_expert.model
        dtype = self._native_alignment_state["dtype"]
        inputs = [prefix.to(dtype), suffix.to(dtype)]
        captured = []
        for index, layers in enumerate(zip(language.layers, expert.layers, strict=True)):
            run = partial(joint_layer, layers=layers, rotary_emb=language.rotary_emb)
            args = (inputs, mask, positions, [None, condition])
            if self.gradient_checkpointing_enabled and torch.is_grad_enabled():
                inputs = checkpoint(run, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                inputs = run(*args)
            if self.config.vla_adapt_layers_align or index == self.capture_layer:
                captured.append(inputs[0][:, :image_token_count])
        hidden = torch.stack(captured, dim=1) if self.config.vla_adapt_layers_align else captured[0]
        suffix, _ = expert.norm(inputs[1], cond=condition)
        return hidden, suffix

    def forward(
        self,
        images,
        img_masks,
        tokens,
        masks,
        actions,
        noise=None,
        time=None,
        prefix_mask=None,
        *,
        align_targets=None,
        align_mask=None,
    ):
        """Compute action MSE over predicted steps and spatial cosine loss in one joint pass."""
        if self.config.align_loss_coeff and (align_targets is None or align_mask is None):
            raise ValueError("SLA training requires spatial targets and their token mask")
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        noisy, time = build_flow_matching_inputs(actions, noise, time, prefix_mask)
        prefix, p_pad, p_ar = self.embed_prefix(images, img_masks, tokens, masks)
        suffix, s_pad, s_ar, condition = self.embed_suffix(noisy, time)
        pad = torch.cat([p_pad, s_pad], dim=1)
        ar = torch.cat([p_ar, s_ar], dim=1)
        mask = self._prepare_attention_masks_4d(make_att_2d_masks(pad, ar))
        image_tokens = prefix.shape[1] - tokens.shape[1]
        hidden, suffix_out = self._joint_hidden(
            prefix, suffix, mask, pad.cumsum(1) - 1, condition, image_tokens
        )
        velocity = self.action_out_proj(suffix_out[:, -self.config.chunk_size :].float())
        action_loss = reduce_training_loss((velocity - (noise - actions)).square(), prefix_mask)
        if align_targets is None:
            align_loss = action_loss.new_zeros(())
        else:
            align_loss = self.align_projector(hidden, align_targets, align_mask)
        return action_loss + self.config.align_loss_coeff * align_loss, action_loss, align_loss

    def compute_align_losses(
        self,
        images,
        img_masks,
        tokens,
        masks,
        actions,
        align_targets,
        align_mask,
        *,
        noise=None,
        time=None,
        prefix_mask=None,
    ):
        """Evaluate deterministic model parity by supplying the same noise and time as JAX."""
        return self(
            images,
            img_masks,
            tokens,
            masks,
            actions,
            noise=noise,
            time=time,
            prefix_mask=prefix_mask,
            align_targets=align_targets,
            align_mask=align_mask,
        )


class SLAPI05Policy(PI05Policy):
    config_class = SLAPI05Config
    model_class = SLAPI05Pytorch
    name = "sla_pi05"

    def __init__(self, config: SLAPI05Config, **kwargs):
        from .teacher import SLATeacher

        if not isinstance(config, SLAPI05Config):
            raise ValueError(
                "Use an SLA configuration; initialize a plain PI05 source via training_initialization_path"
            )
        super().__init__(config, **kwargs)
        self.teacher = SLATeacher(config)

    def _preprocess_images(self, batch):
        from .processor_sla_pi05 import restore_camera_order

        images, img_masks = super()._preprocess_images(batch)
        return restore_camera_order(self.config, batch, images, img_masks)

    def _prepare_training_state(self, state, expected, source) -> list[str]:
        if isinstance(source, SLAPI05Config) and source.vggt_dim != self.config.vggt_dim:
            raise ValueError(
                "SLA training initialization requires matching vggt_dim "
                f"(source={source.vggt_dim}, target={self.config.vggt_dim}) to reuse the spatial projector"
            )
        initialized = super()._prepare_training_state(state, expected, source)
        prefix = "model.align_projector."
        source_names = set()
        width = self.model.align_projector.fc1.in_features
        if isinstance(source, SLAPI05Config):
            with torch.device("meta"):
                source_names = {prefix + key for key in AlignProjector(width, source).state_dict()}
        present = {name for name in state if name.startswith(prefix)}
        if present != source_names:
            raise RuntimeError(
                f"Spatial projector checkpoint disagrees with its source config: {sorted(present ^ source_names)}"
            )
        target_names = {name for name in expected if name.startswith(prefix)}
        # A new training run can change which gates or normalization are used.
        for name in source_names - target_names:
            del state[name]
        new_names = sorted(target_names - source_names)
        if new_names:
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                torch.random.default_generator.manual_seed(self.config.training_initialization_seed)
                fresh = AlignProjector(width, self.config).state_dict()
            for name in new_names:
                state[name] = fresh[name.removeprefix(prefix)]
        return initialized + new_names

    def forward(
        self, batch: dict[str, Tensor], *, noise=None, time=None, prefix_lengths=None
    ) -> tuple[Tensor, dict]:
        from .processor_sla_pi05 import augment_student_images

        self.config.validate_rtc_training()
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        self._validate_language_batch(tokens, masks)
        actions = self.prepare_action(batch)
        targets, align_mask = (
            self.teacher(batch, images, img_masks) if self.config.align_loss_coeff else (None, None)
        )
        if self.training:
            images = augment_student_images(images)
        flow_inputs = self._training_flow_inputs(actions, noise, time, prefix_lengths)
        loss, action_loss, align_loss = self.model.compute_align_losses(
            images, img_masks, tokens, masks, actions, targets, align_mask, **flow_inputs
        )
        return loss, {"loss": loss.item(), "action_loss": action_loss.item(), "align_loss": align_loss.item()}
