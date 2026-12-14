"""Exercise a train/update/export/reload cycle through the public SLA policy."""

from unittest.mock import patch

import pytest
import torch
from transformers import SiglipVisionConfig

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.sla_pi05.configuration_sla_pi05 import SLAPI05Config
from lerobot.policies.sla_pi05.teacher import SLA_MASK, SLA_TARGETS
from tests.linker import test_pi05_native_alignment as tiny


def test_sla_requires_native_alignment_after_runtime_override():
    with pytest.raises(ValueError, match="native_alignment=True"):
        SLAPI05Config(native_alignment=False)

    config = SLAPI05Config(device="cpu")
    config.native_alignment = False
    with pytest.raises(ValueError, match="native_alignment=True"):
        get_policy_class(config.type)(config)


@pytest.mark.parametrize("max_delay", [0, 1])
def test_sla_checkpointed_update_and_teacher_free_rollout(tmp_path, max_delay):
    # Tiny Gemma/SigLIP widths keep the real SLA 224x224 patch grid and cache code.
    def vision_config(**kwargs):
        return SiglipVisionConfig(**{**kwargs, "image_size": 224, "patch_size": 14})

    batch, noise, time = tiny.batch_inputs(2)
    config = SLAPI05Config(
        device="cpu",
        vla_adapt_layers_align=True,
        vggt_adapt_layers_align=True,
        vggt_dim=4,
        max_action_dim=4,
        chunk_size=2,
        n_action_steps=2,
        num_inference_steps=2,
        gradient_checkpointing=True,
        rtc_training_max_delay=max_delay,
        input_features={"observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 224, 224))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    policy_class = get_policy_class(config.type)
    with (
        patch.object(tiny, "SiglipVisionConfig", vision_config),
        patch.object(tiny.pi05, "PaliGemmaWithExpertModel", tiny.TinyPaliGemmaWithExpert),
        patch.object(tiny.pi05, "get_gemma_config", tiny.tiny_variant),
    ):
        policy = policy_class(config)
        batch[SLA_TARGETS] = torch.randn(2, 2, 256, 8)
        batch[SLA_MASK] = torch.ones(2, 256, dtype=torch.bool)
        optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-4)
        velocities = []
        lengths = torch.tensor([0, max_delay])
        capture = policy.model.action_out_proj.register_forward_hook(
            lambda _layer, _inputs, output: velocities.append(output)
        )
        with capture, policy.precision_context():
            loss, metrics = policy(batch, noise=noise, time=time, prefix_lengths=lengths)
            (velocity,) = velocities
            velocity.retain_grad()
            predicted = torch.arange(2)[None, :] >= lengths[:, None]
            target = noise - policy.prepare_action(batch)
            expected = (velocity.detach()[predicted] - target[predicted]).square().mean()
            assert metrics["action_loss"] == pytest.approx(expected.item())
            loss.backward()
            assert torch.count_nonzero(velocity.grad[~predicted]) == 0
            for layer in (
                policy.model.align_projector.vla_gate,
                policy.model.align_projector.vggt_gate,
                policy.model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings.patch_embedding,
            ):
                assert torch.count_nonzero(layer.weight.grad)
            optimizer.step()
        assert abs(metrics["loss"] - (metrics["action_loss"] + 0.5 * metrics["align_loss"])) < 1e-6
        del batch[SLA_TARGETS], batch[SLA_MASK]
        actions = policy.predict_action_chunk(batch, noise=noise)
        policy.save_pretrained(tmp_path)
        restored = policy_class.from_pretrained(tmp_path, local_files_only=True)
        assert restored.config.rtc_training_max_delay == max_delay
        torch.testing.assert_close(restored.predict_action_chunk(batch, noise=noise), actions, rtol=0, atol=0)
        assert restored.teacher.model is None
        assert restored.select_action(batch).shape == (2, 2)
        if max_delay:
            restored.config.rtc_config = RTCConfig(enabled=True, mode="trained")
            restored.init_rtc_processor()
            committed = torch.randn_like(actions[:, :1])
            continued = restored.predict_action_chunk(
                batch, noise=noise, prev_chunk_left_over=committed, inference_delay=max_delay
            )
            torch.testing.assert_close(continued[:, :1], committed, rtol=0, atol=0)
            assert torch.isfinite(continued[:, 1:]).all()


def test_training_transfer_initializes_only_new_spatial_parameters(tmp_path):
    from lerobot.policies.sla_pi05.modeling_sla_pi05 import SLAPI05Policy

    def target(adaptive=False):
        return SLAPI05Config(
            device="cpu",
            vla_layers_align=0,
            vla_adapt_layers_align=adaptive,
            vggt_dim=3,
            training_initialization_seed=374,
            input_features={"observation.state": PolicyFeature(FeatureType.STATE, (2,))},
            output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        )

    base_dir = tmp_path / "pi05"
    sla_dir = tmp_path / "sla"
    with (
        patch.object(tiny.pi05, "PaliGemmaWithExpertModel", tiny.TinyPaliGemmaWithExpert),
        patch.object(tiny.pi05, "get_gemma_config", tiny.tiny_variant),
    ):
        base_config = tiny.tiny_config()
        base_config.max_action_dim = 32
        base = tiny.pi05.PI05Policy(base_config)
        base.save_pretrained(base_dir)
        with pytest.raises(RuntimeError, match="Missing key"):
            SLAPI05Policy.from_pretrained(base_dir, config=target())
        rng = torch.get_rng_state()
        first = SLAPI05Policy.initialize_for_training(base_dir, config=target())
        assert torch.equal(torch.get_rng_state(), rng)
        introduced = set(first.config.initialization_metadata["reinitialized_parameters"])
        assert introduced == {
            "model.align_projector." + key for key in first.model.align_projector.state_dict()
        }
        for name, tensor in base.state_dict().items():
            torch.testing.assert_close(first.state_dict()[name], tensor, rtol=0, atol=0)

        # Start a second new run from a saved SLA with a fixed VLA layer.
        first.mark_training_update()
        first.save_pretrained(sla_dir)
        different_width = target()
        different_width.vggt_dim = 4
        with pytest.raises(ValueError, match=r"vggt_dim \(source=3, target=4\)"):
            SLAPI05Policy.initialize_for_training(sla_dir, config=different_width)
        second = SLAPI05Policy.initialize_for_training(sla_dir, config=target(adaptive=True))
        assert set(second.config.initialization_metadata["reinitialized_parameters"]) == {
            "model.align_projector.vla_gate.weight",
            "model.align_projector.vla_gate.bias",
        }
        for name, tensor in first.state_dict().items():
            torch.testing.assert_close(second.state_dict()[name], tensor, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), rng)
