"""Exercise the short-run artifact checker using real tiny CPU AdamW exports.

This checks file contracts, not PI05/CUDA numerical training or GPU RNG restore.
"""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from lerobot.optim.optimizers import save_optimizer_state

HELPER = Path(__file__).resolve().parents[2] / "scripts/training/check_training_run.py"
spec = importlib.util.spec_from_file_location("pi05_training_acceptance_helper", HELPER)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def write_json(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def short_run(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    first_metrics = tmp_path / "first20.metrics.jsonl"
    layer = torch.nn.Linear(2, 1, device="cpu")
    with torch.no_grad():
        layer.weight.fill_(0.5)
        layer.bias.fill_(0.25)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    rows = []
    for step in range(1, 31):
        loss = layer(torch.ones(1, 2, device="cpu")).square().mean()
        loss.backward()
        grad_norm = sum(float(parameter.grad.square().sum()) for parameter in layer.parameters()) ** 0.5
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        rows.append(
            {
                "step": step,
                "loss": loss.item(),
                "grad_norm": grad_norm,
                "lr": optimizer.param_groups[0]["lr"],
                "update_s": 0.001,
                "dataloading_s": 0.001,
            }
        )
        if step % 10 == 0:
            checkpoint = output / "checkpoints" / f"{step:06d}"
            state, pretrained = checkpoint / "training_state", checkpoint / "pretrained_model"
            state.mkdir(parents=True)
            pretrained.mkdir()
            # Use the production serializer: this is what establishes the key format.
            save_optimizer_state(optimizer, state)
            write_json(state / "training_step.json", {"step": step})
            write_json(state / "scheduler_state.json", scheduler.state_dict())
            # The checker tests RNG key presence only. A tiny placeholder for
            # CUDA state avoids touching CUDA in this CPU file-format regression.
            save_file(
                {
                    key: torch.zeros(1, dtype=torch.uint8, device="cpu")
                    for key in (
                        "torch_rng_state",
                        "torch_cuda_rng_state",
                        "py_rng_state",
                        "np_rng_state_values",
                    )
                },
                state / "rng_state.safetensors",
            )
            config = {
                "rtc_training_max_delay": 20,
                "native_alignment": True,
                "compile_model": False,
                "use_amp": False,
                "gradient_checkpointing": True,
                "chunk_size": 50,
                "n_action_steps": 50,
            }
            write_json(pretrained / "config.json", config)
            for filename in ("policy_preprocessor.json", "policy_postprocessor.json", "train_config.json"):
                write_json(pretrained / filename, {})
            save_file(
                {
                    f"model.action_out_proj.{key}": value.detach().clone()
                    for key, value in layer.state_dict().items()
                },
                pretrained / "model.safetensors",
            )
        if step == 20:
            first_metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (output / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    best_step, best_loss = min(
        ((end, sum(row["loss"] for row in rows[end - 10 : end]) / 10) for end in (10, 20, 30)),
        key=lambda value: value[1],
    )
    best = output / "checkpoints/best"
    shutil.copytree(output / "checkpoints" / f"{best_step:06d}", best)
    write_json(best / "loss.json", {"step": best_step, "loss": best_loss, "window_steps": 10})
    (output / "checkpoints/last").symlink_to("000030", target_is_directory=True)
    return output, first_metrics


def test_real_adamw_slash_keys_pass_complete_short_run_checker(short_run):
    output, first = short_run
    state = load_file(output / "checkpoints/000020/training_state/optimizer_state.safetensors", device="cpu")
    assert {key for key in state if key.endswith("/step")} == {"state/0/step", "state/1/step"}
    result = helper.check_run(output, first, delay=20, checkpointing=True)
    assert result["passed"] and result["steps"] == 30
    assert result["optimizer_scheduler_rng_present"]
    assert result["output_head_updated_after_resume"]


@pytest.mark.parametrize("wrong_step", [19.0, 20.5])
def test_one_parameter_with_wrong_or_fractional_step_is_rejected(short_run, wrong_step):
    output, first = short_run
    path = output / "checkpoints/000020/training_state/optimizer_state.safetensors"
    state = load_file(path, device="cpu")
    state["state/1/step"] = torch.tensor(wrong_step, device="cpu")
    save_file(state, path)
    with pytest.raises(AssertionError, match="Optimizer step mismatch.*state/1/step"):
        helper.check_run(output, first, delay=20, checkpointing=True)


def test_missing_step_for_one_parameter_cannot_pass_partial_inventory(short_run):
    output, first = short_run
    path = output / "checkpoints/000020/training_state/optimizer_state.safetensors"
    state = load_file(path, device="cpu")
    del state["state/1/step"]
    save_file(state, path)
    with pytest.raises(AssertionError, match="Optimizer step inventory differs.*state/1/step"):
        helper.check_run(output, first, delay=20, checkpointing=True)


def test_unrelated_scheduler_or_dot_key_cannot_replace_optimizer_step(short_run):
    output, first = short_run
    path = output / "checkpoints/000020/training_state/optimizer_state.safetensors"
    state = load_file(path, device="cpu")
    value = state.pop("state/1/step")
    state["state.1.step"] = value.clone()
    state["scheduler/step"] = value.clone()
    save_file(state, path)
    with pytest.raises(AssertionError, match="Optimizer step inventory differs"):
        helper.check_run(output, first, delay=20, checkpointing=True)
