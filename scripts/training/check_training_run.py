#!/usr/bin/env python3
"""Check one real 20+10-step PI05 acceptance run without loading a GPU model."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def check_run(output: Path, first_metrics: Path, delay: int, checkpointing: bool) -> dict:
    import torch
    from safetensors import safe_open

    output = output.resolve()
    content = (output / "metrics.jsonl").read_bytes()
    first = first_metrics.read_bytes()
    first_rows = [json.loads(line) for line in first.splitlines()]
    assert [row["step"] for row in first_rows] == list(range(1, 21)), (
        "First-stage snapshot is not steps 1..20"
    )
    assert content.startswith(first), "Resume overwrote or changed the original metrics"
    rows = [json.loads(line) for line in content.splitlines()]
    assert [row["step"] for row in rows] == list(range(1, 31)), "Expected exactly steps 1..30"
    for row in rows:
        for key in ("loss", "grad_norm", "lr", "update_s", "dataloading_s"):
            value = row[key]
            assert type(value) in (int, float) and math.isfinite(value), (row["step"], key, value)
        assert row["grad_norm"] > 0 and row["lr"] > 0, "No finite nonzero gradient/update rate"
    windows = [(end, sum(row["loss"] for row in rows[end - 10 : end]) / 10) for end in (10, 20, 30)]
    expected_step, expected_loss = min(windows, key=lambda item: item[1])
    best = json.loads((output / "checkpoints/best/loss.json").read_text())
    assert best["step"] == expected_step and best["window_steps"] == 10
    assert math.isclose(best["loss"], expected_loss, rel_tol=1e-10, abs_tol=1e-12)
    assert (output / "checkpoints/last").resolve() == (output / "checkpoints/000030").resolve()
    for name, step in (("000010", 10), ("000020", 20), ("000030", 30), ("best", expected_step)):
        checkpoint = output / "checkpoints" / name
        state = checkpoint / "training_state"
        config = json.loads((checkpoint / "pretrained_model/config.json").read_text())
        assert config["rtc_training_max_delay"] == delay
        assert config["native_alignment"] and not config["compile_model"] and not config["use_amp"]
        assert config["gradient_checkpointing"] is checkpointing
        assert config["chunk_size"] == config["n_action_steps"] == 50
        assert json.loads((state / "training_step.json").read_text())["step"] == step
        assert json.loads((state / "scheduler_state.json").read_text())["last_epoch"] == step
        groups = json.loads((state / "optimizer_param_groups.json").read_text())
        assert isinstance(groups, list) and groups, "Optimizer parameter groups are missing"
        parameter_ids = [parameter for group in groups for parameter in group["params"]]
        assert parameter_ids and all(
            type(parameter) is int and parameter >= 0 for parameter in parameter_ids
        ), "Optimizer parameter IDs must be nonnegative integers"
        assert len(set(parameter_ids)) == len(parameter_ids), "Duplicate optimizer parameter IDs"
        expected_steps = {f"state/{parameter}/step" for parameter in parameter_ids}
        with safe_open(str(state / "optimizer_state.safetensors"), framework="pt", device="cpu") as tensors:
            # save_optimizer_state uses flatten_dict's '/' separator. Check the
            # full group inventory so a missing parameter state cannot pass.
            step_keys = {key for key in tensors.keys() if key.startswith("state/") and key.endswith("/step")}  # noqa: SIM118 - safe_open is not iterable
            assert step_keys == expected_steps, (
                f"Optimizer step inventory differs: missing={sorted(expected_steps - step_keys)}, "
                f"unexpected={sorted(step_keys - expected_steps)}"
            )
            for key in sorted(expected_steps):
                value = tensors.get_tensor(key)
                assert value.numel() == 1 and value.item() == step, (
                    f"Optimizer step mismatch: {name}/{key}, expected {step}"
                )
        with safe_open(str(state / "rng_state.safetensors"), framework="pt", device="cpu") as tensors:
            assert {"torch_rng_state", "torch_cuda_rng_state", "py_rng_state", "np_rng_state_values"} <= set(
                tensors.keys()
            )
        for filename in (
            "model.safetensors",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
            "train_config.json",
        ):
            assert (checkpoint / "pretrained_model" / filename).is_file(), (name, filename)
    with (
        safe_open(
            str(output / "checkpoints/000020/pretrained_model/model.safetensors"),
            framework="pt",
            device="cpu",
        ) as before,
        safe_open(
            str(output / "checkpoints/000030/pretrained_model/model.safetensors"),
            framework="pt",
            device="cpu",
        ) as after,
    ):
        names = [key for key in before.keys() if key.endswith("action_out_proj.weight")]  # noqa: SIM118
        assert len(names) == 1
        old, new = before.get_tensor(names[0]), after.get_tensor(names[0])
        assert torch.isfinite(old).all() and torch.isfinite(new).all() and not torch.equal(old, new)
    return {
        "passed": True,
        "run": str(output),
        "steps": 30,
        "rtc_training_max_delay": delay,
        "best_step": expected_step,
        "best_loss": expected_loss,
        "metrics_appended": True,
        "optimizer_scheduler_rng_present": True,
        "output_head_updated_after_resume": True,
    }


def main() -> None:
    if not __debug__:
        raise RuntimeError("Acceptance checks require assertions: unset PYTHONOPTIMIZE and omit -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--first-metrics", type=Path, required=True)
    parser.add_argument("--delay", type=int, choices=(0, 20), required=True)
    parser.add_argument("--checkpointing", choices=("on", "off"), default="on")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = check_run(args.run, args.first_metrics, args.delay, args.checkpointing == "on")
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        with args.report.open("x") as stream:
            stream.write(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
