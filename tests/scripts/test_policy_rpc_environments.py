"""Explicit cross-environment RPC acceptance; no GPU, weights or hardware are used."""

import importlib.util
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import grpc
import numpy as np
import torch

from lerobot.async_inference.helpers import RemotePolicyConfig, TimedObservation
from lerobot.transport import services_pb2 as pb, services_pb2_grpc as rpc
from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks
from linker_lerobot.scripts.pi05_service import raw_observation, recorded_features

ROOT = Path(__file__).resolve().parents[2]


def test_two_conda_environments_preserve_numpy_images_and_cpu_actions(tmp_path):
    model_python = os.environ.get("LINKER_POLICY_TEST_PYTHON")
    if not model_python:
        # Kept outside automatic suites: the acceptance command selects this test explicitly.
        import pytest

        pytest.skip("Set LINKER_POLICY_TEST_PYTHON to run cross-Conda RPC acceptance")
    assert Path(model_python).is_file(), model_python
    spec = importlib.util.spec_from_file_location("policy_env", ROOT / "scripts/policy_environment.py")
    environment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(environment)
    env = environment.clean_environment()
    env.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    ready = tmp_path / "ready.json"
    with (tmp_path / "server.log").open("w+") as log:
        process = subprocess.Popen(
            [model_python, str(ROOT / "tests/scripts/policy_rpc_worker.py"), "--ready-file", str(ready)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 30
            while not ready.exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    log.seek(0)
                    raise AssertionError(log.read())
                time.sleep(0.05)
            info = json.loads(ready.read_text())
            # Separate venvs may symlink to the same base Python executable.
            assert Path(info["prefix"]).resolve() != Path(sys.prefix).resolve()
            assert info["numpy"].startswith("2.")
            assert np.__version__ == "1.26.4"
            samples = {
                "observation.state": np.asarray([[0.25, -0.5]], dtype=np.float32),
                "observation.images.camera": np.full((1, 3, 4, 4), 0.5, dtype=np.float32),
                "task": np.asarray(["software RPC check"]),
            }
            with grpc.insecure_channel(
                f"127.0.0.1:{info['port']}", options=grpc_channel_options()
            ) as channel:
                grpc.channel_ready_future(channel).result(timeout=10)
                stub = rpc.AsyncInferenceStub(channel)
                stub.Ready(pb.Empty(), timeout=10)
                setup = RemotePolicyConfig("pi05", "software-fixture", recorded_features(samples), 2, "cpu")
                stub.SendPolicyInstructions(pb.PolicySetup(data=pickle.dumps(setup)), timeout=10)
                observed = TimedObservation(time.time(), 17, raw_observation(samples, 0), must_go=True)
                stub.SendObservations(
                    send_bytes_in_chunks(pickle.dumps(observed), pb.Observation), timeout=10
                )
                result = pickle.loads(stub.GetActions(pb.Empty(), timeout=10).data)
                assert len(result) == 2
                for i, action in enumerate(result):
                    assert action.timestep == 17 + i
                    assert abs(action.timestamp - observed.timestamp - i / 30) < 1e-5
                    assert action.action.device.type == "cpu" and torch.isfinite(action.action).all()
                    np.testing.assert_allclose(action.action.numpy(), [0.25, -0.5])
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
