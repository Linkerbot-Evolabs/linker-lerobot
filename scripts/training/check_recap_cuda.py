#!/usr/bin/env python3
"""Bounded full-weight RECAP CUDA smoke using local PI05 assets and synthetic inputs.

Writes metrics only. Existing model/tokenizer files remain read-only; no policy,
optimizer, image or activation checkpoint is exported. CUDA tests of checkpoint
resumption live separately in tests/gpu and use tiny models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace


def run(args):
    import torch
    from accelerate import Accelerator

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import NormalizationMode
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.scripts.lerobot_train import update_policy

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not 0 < args.memory_fraction <= 0.95 or not 0 <= args.steps <= 5:
        raise ValueError("Memory fraction must be in (0,.95] and smoke steps in [0,5]")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.manual_seed(20261106)
    torch.cuda.manual_seed_all(20261106)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    checkpoint = args.checkpoint.resolve()
    weights = checkpoint / "model.safetensors"
    original_stat = weights.stat()
    config_hash = hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest()
    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    if cfg.type != "pi05":
        raise ValueError("Expected PI05 checkpoint")
    cfg.device = "cuda"
    cfg.dtype = args.dtype
    cfg.native_alignment = True
    cfg.use_amp = False
    cfg.compile_model = False
    cfg.recap_enabled = True
    cfg.recap_indicator_dropout_prob = 0.0
    cfg.gradient_checkpointing = bool(args.steps)
    cfg.tokenizer_name = str(args.tokenizer.resolve())
    cfg.push_to_hub = False
    cfg.rtc_config = None
    cfg.rtc_training_enabled = False
    # This is deliberately a synthetic normalized-input smoke, not task training.
    cfg.normalization_mapping = dict.fromkeys(("VISUAL", "STATE", "ACTION"), NormalizationMode.IDENTITY)
    print(f"Loading local full PI05 on CUDA ({args.dtype})", flush=True)
    policy = PI05Policy.from_pretrained(checkpoint, config=cfg, local_files_only=True, strict=True)
    assert policy.model._native_alignment_state
    assert policy.model.native_alignment_report["original_fp32_source"]
    assert all(parameter.dtype == torch.float32 for parameter in policy.parameters())
    pre, _ = make_pre_post_processors(cfg)
    raw = {
        "observation.state": torch.linspace(-0.25, 0.25, cfg.input_features["observation.state"].shape[0])[
            None
        ],
        "task": ["pick up the object"],
    }
    for key, feature in cfg.image_features.items():
        raw[key] = torch.rand(1, *feature.shape)
    observation = pre(raw)
    assert "Advantage: positive" in observation["task"][0]
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device="cuda")
    print("Running full ten-step positive-conditioned sampling", flush=True)
    with torch.inference_mode():
        actions = policy.predict_action_chunk(observation, noise=noise)
    torch.cuda.synchronize()
    assert torch.isfinite(actions).all()
    initial_actions = actions.detach().cpu()
    trainable = list(policy.get_optim_params())
    trainable_count = sum(p.numel() for p in trainable)
    assert trainable_count == 430_098_464, "Expected the complete standard action expert"
    frozen = [(name, p) for name, p in policy.named_parameters() if not p.requires_grad]
    frozen_samples = {name: p.detach().flatten()[:16].cpu().clone() for name, p in frozen}
    original_head = policy.model.action_out_proj.weight.detach().cpu().clone()
    updates = []
    if args.steps:
        accelerator = Accelerator(mixed_precision="no")
        # foreach=False limits temporary memory on a 24GB card without changing scope.
        optimizer = torch.optim.AdamW(
            trainable,
            lr=1e-6,
            betas=cfg.optimizer_betas,
            eps=cfg.optimizer_eps,
            weight_decay=cfg.optimizer_weight_decay,
            foreach=False,
        )
        policy, optimizer = accelerator.prepare(policy, optimizer)
        raw["action"] = 0.1 * torch.randn(1, cfg.chunk_size, cfg.output_features["action"].shape[0])
        original_step = optimizer.step

        def checked_step(*positional, **keywords):
            assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in trainable)
            assert all(p.grad is None for _, p in frozen)
            return original_step(*positional, **keywords)

        optimizer.step = checked_step
        for step in range(args.steps):
            raw[cfg.recap_indicator_field] = torch.tensor([1 - step % 2])
            batch = pre(raw)
            tag = "positive" if step % 2 == 0 else "negative"
            assert f"Advantage: {tag}" in batch["task"][0]
            print(f"Full action-expert update {step + 1}/{args.steps} ({tag})", flush=True)
            metrics, details = update_policy(SimpleNamespace(), policy, batch, optimizer, 1.0, accelerator)
            torch.cuda.synchronize()
            assert math.isfinite(metrics.loss) and math.isfinite(metrics.grad_norm)
            updates.append(
                {
                    "loss": metrics.loss,
                    "grad_norm": metrics.grad_norm,
                    "tag": tag,
                    "loss_dimensions": len(details["loss_per_dim"]),
                }
            )
        policy = accelerator.unwrap_model(policy)
        assert not torch.equal(policy.model.action_out_proj.weight.detach().cpu(), original_head)
        for name, p in frozen:
            torch.testing.assert_close(p.detach().flatten()[:16].cpu(), frozen_samples[name], rtol=0, atol=0)
        assert all(int(state["step"].item()) == args.steps for state in optimizer.state.values())
        print("Checking post-update sampling", flush=True)
        with torch.inference_mode():
            after = policy.predict_action_chunk(observation, noise=noise)
        assert torch.isfinite(after).all()
        action_delta = float((after.cpu() - initial_actions).abs().max())
    else:
        with torch.inference_mode():
            repeated = policy.predict_action_chunk(observation, noise=noise)
        torch.testing.assert_close(repeated.cpu(), initial_actions, rtol=0, atol=0)
        action_delta = 0.0
    torch.cuda.synchronize()
    after_stat = weights.stat()
    assert (original_stat.st_size, original_stat.st_mtime_ns) == (after_stat.st_size, after_stat.st_mtime_ns)
    assert hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest() == config_hash
    return {
        "passed": True,
        "device": torch.cuda.get_device_name(),
        "dtype": args.dtype,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "native_alignment": True,
        "recap_enabled": True,
        "checkpoint": str(checkpoint),
        "config_sha256": config_hash,
        "source_weight_size": original_stat.st_size,
        "source_file_metadata_unchanged": True,
        "synthetic_inputs": True,
        "normalization": "IDENTITY",
        "batch_size": 1,
        "image_count": len(cfg.image_features),
        "token_budget": cfg.tokenizer_max_length,
        "action_shape": list(initial_actions.shape),
        "sampling_steps": cfg.num_inference_steps,
        "trainable_parameters": trainable_count,
        "updates": updates,
        "action_max_abs_change_after_updates": action_delta,
        "max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "max_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "elapsed_seconds": time.perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--memory-fraction", type=float, default=0.92)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Smoke checks require assertions")
    # Reserve a new small report before any model work; never overwrite an old run.
    with args.report.open("x") as stream:
        try:
            result = run(args)
        except Exception as exc:
            json.dump({"passed": False, "error": f"{type(exc).__name__}: {exc}"}, stream, indent=2)
            stream.write("\n")
            raise
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
