"""Checkpoint aliases survive transitions between compiled and ordinary policies."""

import pytest
import torch
from safetensors.torch import save_file, save_model

from lerobot.policies.pretrained import PreTrainedPolicy


def shared_module(*, compiled=False, value=0.0):
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.full((2,), value))
    model.alias = model.weight
    model.other = torch.nn.Parameter(torch.full((2,), value + 1))
    if compiled:
        wrapper = torch.nn.Module()
        wrapper._orig_mod = model
        return wrapper
    return model


@pytest.mark.parametrize("source_compiled", [False, True])
def test_compiled_transition_restores_real_aliases(tmp_path, source_compiled):
    source = shared_module(compiled=source_compiled, value=3.0)
    target = shared_module(compiled=not source_compiled)
    path = tmp_path / "model.safetensors"
    save_model(source, str(path))

    PreTrainedPolicy._load_as_safetensor(target, str(path), "cpu", strict=True)

    body = target._orig_mod if not source_compiled else target
    assert body.weight is body.alias
    torch.testing.assert_close(body.weight, torch.full((2,), 3.0), rtol=0, atol=0)
    torch.testing.assert_close(body.other, torch.full((2,), 4.0), rtol=0, atol=0)


@pytest.mark.parametrize("source_compiled", [False, True])
def test_compiled_transition_rejects_partial_and_conflicting_weights(tmp_path, source_compiled):
    source = shared_module(compiled=source_compiled, value=3.0)
    target = shared_module(compiled=not source_compiled)
    prefix = "_orig_mod." if source_compiled else ""
    path = tmp_path / "model.safetensors"
    state = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    state.pop(prefix + "other")
    save_file(state, str(path))
    with pytest.raises(RuntimeError, match="Missing key"):
        PreTrainedPolicy._load_as_safetensor(target, str(path), "cpu", strict=True)

    state = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    state[prefix + "alias"].add_(1)
    save_file(state, str(path))
    with pytest.raises(ValueError, match="Conflicting tied checkpoint"):
        PreTrainedPolicy._load_as_safetensor(target, str(path), "cpu", strict=True)
