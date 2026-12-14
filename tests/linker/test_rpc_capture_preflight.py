"""RPC capture checks saved assets without loading the server's model dependencies."""

import copy
import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from linker_lerobot.policy_preflight import checkpoint_preflight
from linker_lerobot.recording.policy import PolicyConfig, PolicyContract


@pytest.fixture
def saved_checkpoint(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    config = PI05Config(
        device="cpu",
        dtype="float32",
        chunk_size=2,
        n_action_steps=2,
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (2,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    config.save_pretrained(model)
    (model / "model.safetensors").write_bytes(b"not loaded by preflight")
    for filename, registry, key in (
        ("policy_preprocessor.json", "normalizer_processor", "observation.state"),
        ("policy_postprocessor.json", "unnormalizer_processor", "action"),
    ):
        kind = "STATE" if key.startswith("observation") else "ACTION"
        stats = registry + ".safetensors"
        save_file({key + ".q01": torch.zeros(2), key + ".q99": torch.ones(2)}, model / stats)
        steps = [
            {
                "registry_name": registry,
                "config": {
                    "features": {key: {"type": kind, "shape": [2]}},
                    "norm_map": {kind: "QUANTILES"},
                },
                "state_file": stats,
            }
        ]
        if registry == "normalizer_processor":
            steps.append(
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"tokenizer_name": "server-owned/tokenizer"},
                }
            )
        (model / filename).write_text(json.dumps({"steps": steps}))
    cfg = PolicyConfig(backend="rpc", checkpoint=str(model), chunk_steps=2)
    contract = PolicyContract(["j1", "j2"], ["j1", "j2"], {}, 30)
    return model, cfg, contract


def test_rpc_preflight_and_prediction_do_not_import_transformers(saved_checkpoint):
    model, _, _ = saved_checkpoint
    program = r"""
import importlib.abc, importlib.util, sys
# The test environment has optional model packages; emulate the clean capture
# environment for availability probes while rejecting any actual import.
original_find_spec = importlib.util.find_spec
def without_transformers(name, *args, **kwargs):
    return None if name == 'transformers' else original_find_spec(name, *args, **kwargs)
importlib.util.find_spec = without_transformers
class NoModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'transformers' or fullname.startswith('transformers.'):
            raise ModuleNotFoundError('Transformers is absent from capture', name=fullname)
sys.meta_path.insert(0, NoModelImports())
import pickle, time, numpy as np, torch
from types import SimpleNamespace
from unittest.mock import patch
from linker_lerobot.recording.policy import PolicyConfig, PolicyContract, RpcPredictor
from linker_lerobot.policy_preflight import checkpoint_preflight
from lerobot.async_inference.helpers import TimedAction
# Configuration registration imports policy classes, but no model may be loaded.
def forbidden_model_load(*args, **kwargs):
    raise AssertionError('RPC capture attempted to load model weights or initialize CUDA')
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
PI05Policy.from_pretrained = forbidden_model_load
torch.cuda._lazy_init = forbidden_model_load
cfg = PolicyConfig(backend='rpc', checkpoint=sys.argv[1], chunk_steps=2, device='cpu')
contract = PolicyContract(['j1','j2'], ['j1','j2'], {}, 30)
checkpoint_preflight(cfg, contract)
class Stub:
    def Ready(self, *args, **kwargs): pass
    def SendPolicyInstructions(self, request, **kwargs):
        self.setup = pickle.loads(request.data)
    def SendObservations(self, chunks, **kwargs):
        self.observed = pickle.loads(b''.join(chunk.data for chunk in chunks))
    def GetActions(self, *args, **kwargs):
        return SimpleNamespace(data=pickle.dumps([
            TimedAction(self.observed.timestamp + i / 30, self.observed.timestep + i, torch.tensor([0.1,0.2]))
            for i in range(2)]))
stub = Stub()
with patch('grpc.insecure_channel'), patch('lerobot.transport.services_pb2_grpc.AsyncInferenceStub', return_value=stub):
    predictor = RpcPredictor(cfg, contract, SimpleNamespace(observation_features={}))
    try:
        result = predictor({'observation_id':7, 'raw':{'j1':0.0,'j2':0.0,'task':'fixture'}})
        np.testing.assert_allclose(result, [[0.1,0.2],[0.1,0.2]])
    finally: predictor.close()
assert 'transformers' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(model)],
        text=True,
        capture_output=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("filename", ["policy_preprocessor.json", "policy_postprocessor.json"])
@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "traversal",
        "duplicate",
        "mode",
        "shape",
        "feature_type",
        "missing_tensor",
        "tensor_shape",
        "nan",
        "inf",
    ],
)
def test_rpc_static_preflight_rejects_broken_statistics(saved_checkpoint, filename, damage):
    model, cfg, contract = saved_checkpoint
    path = model / filename
    content = json.loads(path.read_text())
    step = content["steps"][0]
    key = next(iter(step["config"]["features"]))
    kind = step["config"]["features"][key]["type"]
    if damage == "missing":
        (model / step["state_file"]).unlink()
    elif damage == "traversal":
        step["state_file"] = "../outside.safetensors"
    elif damage == "duplicate":
        content["steps"].append(copy.deepcopy(step))
    elif damage == "mode":
        step["config"]["norm_map"][kind] = "MEAN_STD"
    elif damage == "shape":
        step["config"]["features"][key]["shape"] = [3]
    elif damage == "feature_type":
        step["config"]["features"][key]["type"] = "VISUAL"
    else:
        tensors = {key + ".q01": torch.zeros(2), key + ".q99": torch.ones(2)}
        if damage == "missing_tensor":
            del tensors[key + ".q99"]
        elif damage == "tensor_shape":
            tensors[key + ".q99"] = torch.ones(3)
        else:
            tensors[key + ".q99"][0] = float(damage)
        save_file(tensors, model / step["state_file"])
    path.write_text(json.dumps(content))
    with pytest.raises((ValueError, FileNotFoundError)):
        checkpoint_preflight(cfg, contract)
