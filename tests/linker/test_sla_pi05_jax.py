"""Numerical regression against Spatial-Forcing's JIT-compiled Pi0Align on CPU.

The fixture is checked in at tests/linker/data/sla_pi05_jax.npz; its exporter is not distributed.
Forward uses unaugmented RGB and fixed flow-matching draws, with autograd enabled.
"""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05 import modeling_pi05 as pi05
from lerobot.policies.sla_pi05.configuration_sla_pi05 import SLAPI05Config
from lerobot.policies.sla_pi05.modeling_sla_pi05 import SLAPI05Policy
from lerobot.policies.sla_pi05.teacher import SLA_MASK, SLA_TARGETS
from scripts.convert_sla_pi05 import PALI, VISION, convert_parameters
from tests.linker import test_pi05_native_alignment as tiny


def tiny_sla(precision, adaptive, device):
    cfg = SLAPI05Config(
        device=device,
        dtype=precision,
        vla_adapt_layers_align=adaptive,
        vggt_adapt_layers_align=adaptive,
        vla_layers_align=-2,
        vggt_dim=3,
        iSF_zscore=adaptive,
        max_state_dim=4,
        max_action_dim=4,
        chunk_size=2,
        n_action_steps=2,
        tokenizer_max_length=5,
        num_inference_steps=2,
        input_features={
            "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 28, 28)),
            "observation.state": PolicyFeature(FeatureType.STATE, (4,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    # Production SigLIP uses 224x224 with stride 14. Keep stride 14 and four image tokens.
    cfg.image_resolution = (28, 28)
    vision_config = tiny.SiglipVisionConfig

    def tiny_vision(**kwargs):
        return vision_config(**(kwargs | {"image_size": 28, "patch_size": 14}))

    with (
        patch.object(pi05, "PaliGemmaWithExpertModel", tiny.TinyPaliGemmaWithExpert),
        patch.object(pi05, "get_gemma_config", tiny.tiny_variant),
        patch.object(tiny, "SiglipVisionConfig", tiny_vision),
    ):
        return SLAPI05Policy(cfg).eval()


def compare_to_jax(ref, precision, adaptive, device="cpu"):
    policy = tiny_sla(precision, adaptive, device)
    params = {k: ref[k] for k in ref.files if k.startswith("params/")}
    if not adaptive:
        for key in list(params):
            if key.startswith(("params/align_projector/vggt_gate/", "params/align_projector/vla_gate/")):
                del params[key]
    policy.load_state_dict({k: torch.tensor(v) for k, v in convert_parameters(params).items()}, strict=True)
    inputs = {
        "observation.images.front": (torch.tensor(ref["rgb"]).permute(0, 3, 1, 2) + 1) / 2,
        "observation.state": torch.zeros(2, 4),
        "observation.language.tokens": torch.tensor(ref["tokens"], dtype=torch.long),
        "observation.language.attention_mask": torch.tensor(ref["tokens"] > 0),
    }
    inputs = {key: value.to(device) for key, value in inputs.items()}
    noise = torch.tensor(ref["noise"], device=device)
    mode = precision + ("/adaptive" if adaptive else "/fixed")
    with policy.precision_context():
        sampled = policy.predict_action_chunk(inputs, noise=noise)
        batch = {
            **inputs,
            "action": torch.tensor(ref["action"][:, :, :2]),
            SLA_TARGETS: torch.tensor(ref["targets"] if adaptive else ref["targets"][:, -1]),
            SLA_MASK: torch.tensor(ref["mask"]),
        }
        loss, metrics = policy(
            {key: value.to(device) for key, value in batch.items()},
            noise=noise,
            time=torch.tensor(ref["time"], device=device),
        )
        loss.backward()
    yield "actions", sampled.cpu().numpy(), ref[precision + "/sampled_actions"][:, :, :2]
    losses = np.array([loss.item(), metrics["action_loss"], metrics["align_loss"]])
    yield "losses", losses, ref[mode + "/losses"]

    def grad(name):
        return policy.get_parameter(name).grad.detach().cpu().numpy()

    for name in (
        "action_out_proj",
        "align_projector.fc1",
        "align_projector.vla_gate",
        "align_projector.vggt_gate",
    ):
        if adaptive or not name.endswith("_gate"):
            yield (
                name,
                grad("model." + name + ".weight").T,
                ref[mode + "/grad/" + name.replace(".", "/") + "/kernel"],
            )
    queries = np.stack(
        [
            grad(f"{PALI}.model.language_model.layers.{i}.self_attn.q_proj.weight")
            .reshape(8, 2, 16)
            .transpose(0, 2, 1)
            for i in range(2)
        ]
    )
    yield "VLM query", queries, ref[mode + "/grad/PaliGemma/llm/layers/attn/q_einsum/w"]
    patch_grad = grad(VISION + ".embeddings.patch_embedding.weight").transpose(2, 3, 1, 0)
    yield "vision patch", patch_grad, ref[mode + "/grad/PaliGemma/img/embedding/kernel"]


class TestSLAJAX(unittest.TestCase):
    def test_cpu_against_upstream(self):
        self.check_against_upstream("cpu")

    @unittest.skipUnless(os.environ.get("LINKER_RUN_GPU_TESTS") == "1", "opt-in tiny CUDA parity")
    def test_cuda_against_upstream(self):
        self.check_against_upstream("cuda")

    def check_against_upstream(self, device):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        with np.load(Path(__file__).parent / "data/sla_pi05_jax.npz") as ref:
            for adaptive in (False, True):
                for precision in ("float32", "bfloat16"):
                    with self.subTest(precision=precision, adaptive=adaptive):
                        for name, actual, expected in compare_to_jax(ref, precision, adaptive, device):
                            if precision == "float32":
                                np.testing.assert_allclose(
                                    actual, expected, atol=1e-5, rtol=1e-4, err_msg=name
                                )
                            else:
                                # Bound tensor-relative error; BF16 rounding affects small gradients.
                                error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
                                self.assertLess(error, 0.04, name)

    def test_converter_folds_upstream_output_attention_lora(self):
        with np.load(Path(__file__).parent / "data/sla_pi05_jax.npz") as ref:
            params = {k: ref[k] for k in ref.files if k.startswith("params/")}
        stem = "params/PaliGemma/llm/layers/attn/attn_vec_einsum/"
        rng = np.random.default_rng(42)
        w = params[stem + "w"]
        layers, heads, head_dim, width = w.shape
        a = rng.normal(0, 0.08, (layers, heads, head_dim, 3)).astype(np.float32)
        b = rng.normal(0, 0.08, (layers, heads, 3, width)).astype(np.float32)
        converted = convert_parameters(params | {stem + "lora_a": a, stem + "lora_b": b})
        x = rng.normal(size=(2, 3, heads, head_dim)).astype(np.float32)
        for i in range(layers):
            # The two sequential equations in SLA lora.Einsum each reduce the head axis.
            base = np.einsum("btnh,nhd->btd", x, w[i])
            latent = np.einsum("btnh,nhl->btl", x, a[i])
            expected = base + np.einsum("btl,nld->btd", latent, b[i])
            weight = converted[f"{PALI}.model.language_model.layers.{i}.self_attn.o_proj.weight"]
            np.testing.assert_allclose(x.reshape(2, 3, -1) @ weight.T, expected, atol=2e-6, rtol=1e-5)
