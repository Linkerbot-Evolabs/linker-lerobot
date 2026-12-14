"""Standard LeRobot RPC and MockArm boundaries, without GPU or real hardware."""

import json
import logging
import pickle
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import grpc
import numpy as np
import torch

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.helpers import RemotePolicyConfig, TimedAction, TimedObservation
from lerobot.async_inference.policy_server import PolicyServer
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.transport import services_pb2 as pb, services_pb2_grpc as rpc
from lerobot.transport.utils import send_bytes_in_chunks
from linker_lerobot.scripts.pi05_service import (
    export_checkpoint,
    raw_observation,
    recorded_features,
    start_server,
)


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            chunk_size=2,
            image_features={
                "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 4, 4))
            },
        )
        self.reset_calls = 0
        self.fail = False
        self.nonfinite = False

    def reset(self):
        self.reset_calls += 1

    def predict_action_chunk(self, batch):
        if self.fail:
            raise RuntimeError("injected model failure")
        value = batch["observation.state"][:, None, :].repeat(1, 2, 1)
        return value.fill_(float("nan")) if self.nonfinite else value


class ServiceTests(unittest.TestCase):
    policy_type = "pi05"

    def setUp(self):
        self.policy = TinyPolicy()
        self.service = PolicyServer(
            PolicyServerConfig(port=9999, inference_latency=0, obs_queue_timeout=0.01)
        )
        self.service.enable_model_worker()
        self.server, port = start_server(self.service, "127.0.0.1:0")
        self.address = f"127.0.0.1:{port}"
        self.channel = grpc.insecure_channel(self.address)
        grpc.channel_ready_future(self.channel).result(timeout=3)
        self.stub = rpc.AsyncInferenceStub(self.channel)
        self.samples = {
            "observation.state": np.asarray([[0.2, 0.3]], dtype=np.float32),
            "observation.images.image": np.zeros((1, 3, 4, 4), dtype=np.float32),
            "task": np.asarray(["test"]),
        }
        self.setup = RemotePolicyConfig(
            self.policy_type, "fixture", recorded_features(self.samples), 2, "cpu"
        )
        self.model_class = SimpleNamespace(from_pretrained=lambda *args, **kw: self.policy)
        self.factory_patch = patch(
            "lerobot.async_inference.policy_server.get_policy_class", return_value=self.model_class
        )
        self.config_patch = patch(
            "lerobot.async_inference.policy_server.PreTrainedConfig.from_pretrained",
            return_value=SimpleNamespace(),
        )
        self.processors_patch = patch(
            "lerobot.async_inference.policy_server.make_pre_post_processors",
            return_value=(lambda batch: batch, lambda action: action.cpu()),
        )
        self.factory_patch.start()
        self.config_patch.start()
        self.processors = self.processors_patch.start()
        self.handshake()

    def tearDown(self):
        self.channel.close()
        self.server.stop(0).wait()
        self.service.stop()
        self.processors_patch.stop()
        self.config_patch.stop()
        self.factory_patch.stop()

    def handshake(self):
        self.stub.Ready(pb.Empty(), timeout=3)
        self.stub.SendPolicyInstructions(pb.PolicySetup(data=pickle.dumps(self.setup)), timeout=3)

    def predict(self, timestep=0, must_go=True):
        obs = TimedObservation(time.time(), timestep, raw_observation(self.samples, 0), must_go=must_go)
        self.stub.SendObservations(send_bytes_in_chunks(pickle.dumps(obs), pb.Observation), timeout=3)
        response = self.stub.GetActions(pb.Empty(), timeout=3)
        return obs, pickle.loads(response.data) if response.data else []

    def test_standard_protocol_and_reconnect_reuse(self):
        obs, chunk = self.predict()
        self.assertTrue(all(isinstance(action, TimedAction) for action in chunk))
        torch.testing.assert_close(
            chunk[0].get_action(), torch.from_numpy(self.samples["observation.state"][0])
        )
        self.assertEqual(chunk[0].get_action().device.type, "cpu")
        self.assertEqual(chunk[1].timestep, obs.timestep + 1)
        self.assertEqual(chunk[1].timestamp, obs.timestamp + 1 / 30)
        self.handshake()
        _, again = self.predict(must_go=False)
        self.assertEqual(len(again), 2)
        self.assertEqual(self.service.model_load_count, 1)
        self.assertEqual(self.service.completed_requests, 2)
        self.assertEqual(self.policy.reset_calls, 1)
        self.assertEqual(
            self.processors.call_args.kwargs["postprocessor_overrides"],
            {"device_processor": {"device": "cpu"}},
        )

    def test_resident_model_reconnect_changes_returned_steps_without_reload(self):
        from dataclasses import replace

        self.service.fixed_policy_setup = True
        for steps in (1, 2, 1):
            setup = replace(self.setup, actions_per_chunk=steps)
            self.stub.Ready(pb.Empty(), timeout=3)
            self.stub.SendPolicyInstructions(pb.PolicySetup(data=pickle.dumps(setup)), timeout=3)
            _, chunk = self.predict()
            self.assertEqual(len(chunk), steps)
            self.assertIs(self.service.policy, self.policy)
            self.assertEqual(self.service.model_load_count, 1)

    def test_resident_model_rejects_replacement_and_bad_lengths_without_unloading(self):
        from dataclasses import replace

        self.service.fixed_policy_setup = True
        for setup in (
            replace(self.setup, pretrained_name_or_path="other"),
            replace(self.setup, actions_per_chunk=0),
            replace(self.setup, actions_per_chunk=3),
        ):
            with self.assertRaises(grpc.RpcError):
                self.stub.SendPolicyInstructions(pb.PolicySetup(data=pickle.dumps(setup)), timeout=3)
            self.assertIs(self.service.policy, self.policy)
            self.assertEqual(self.service.model_load_count, 1)
        self.handshake()
        _, chunk = self.predict()
        self.assertEqual(len(chunk), 2)

    def test_actual_robot_client_handshake_uses_the_same_protocol(self):
        from lerobot.async_inference.robot_client import RobotClient

        client = RobotClient.__new__(RobotClient)
        client.stub = self.stub
        client.policy_config = self.setup
        client.shutdown_event = threading.Event()
        client.logger = logging.getLogger("test.robot_client")
        self.assertTrue(client.start())
        self.assertEqual(self.service.model_load_count, 1)
        self.assertEqual(len(self.predict()[1]), 2)

    def test_empty_queue_is_normal_but_model_failure_is_an_rpc_error(self):
        self.assertFalse(self.stub.GetActions(pb.Empty(), timeout=3).data)
        for name in ("fail", "nonfinite"):
            setattr(self.policy, name, True)
            with self.assertRaises(grpc.RpcError) as caught:
                self.predict()
            self.assertEqual(caught.exception.code(), grpc.StatusCode.INTERNAL)
            setattr(self.policy, name, False)
        self.assertEqual(len(self.predict()[1]), 2)

    def test_changed_setup_reloads_and_failed_setup_cannot_use_old_model(self):
        self.setup.pretrained_name_or_path = "other-fixture"
        self.handshake()
        self.assertEqual(self.service.model_load_count, 2)
        self.setup.pretrained_name_or_path = "broken-fixture"
        with (
            patch.object(self.model_class, "from_pretrained", side_effect=RuntimeError("bad weights")),
            self.assertRaises(grpc.RpcError),
        ):
            self.handshake()
        self.assertIsNone(self.service.policy)
        self.assertIsNone(self.service._policy_specs)
        self.assertEqual(self.service.model_load_count, 2)


class ExportTests(unittest.TestCase):
    def test_native_alignment_is_saved_and_separates_service_checkpoints(self):
        from lerobot.policies.pi05.configuration_pi05 import PI05Config

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "source-model"
            model.mkdir()
            (model / "model.safetensors").write_bytes(b"weights are linked, never loaded")
            settings = SimpleNamespace(
                device="cpu", dtype="float32", compile_model=False, native_alignment=False
            )

            def save_processor(destination, config_filename):
                (destination / config_filename).write_text('{"steps": []}')

            processor = SimpleNamespace(save_pretrained=save_processor)
            with (
                patch("linker_lerobot.scripts.pi05_service.ROOT", root),
                patch(
                    "lerobot.configs.policies.PreTrainedConfig.from_pretrained",
                    side_effect=lambda *args, **kwargs: PI05Config(device="cpu"),
                ),
                patch(
                    "lerobot.policies.factory.make_pre_post_processors",
                    return_value=(processor, processor),
                ),
                patch("linker_lerobot.policy_checkpoint.validate_normalizers"),
                patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA must remain unused")),
            ):
                standard, standard_config = export_checkpoint(settings, model, root / "tokenizer", {})
                settings.native_alignment = True
                aligned, aligned_config = export_checkpoint(settings, model, root / "tokenizer", {})
                repeated, _ = export_checkpoint(settings, model, root / "tokenizer", {})
                del settings.native_alignment
                default, default_config = export_checkpoint(settings, model, root / "tokenizer", {})
            self.assertNotEqual(standard, aligned)
            self.assertEqual(aligned, repeated)
            self.assertEqual(aligned, default)
            self.assertTrue(default_config.native_alignment)
            self.assertFalse(standard_config.native_alignment)
            self.assertTrue(aligned_config.native_alignment)
            for destination, enabled in ((standard, False), (aligned, True)):
                saved = json.loads((destination / "config.json").read_text())
                self.assertIs(saved["native_alignment"], enabled)
                self.assertTrue((destination / "model.safetensors").is_symlink())
                self.assertEqual((destination / "model.safetensors").resolve(), model / "model.safetensors")


class MockSessionTests(unittest.TestCase):
    def setUp(self):
        from linker_lerobot.recording import Session, SessionConfig
        from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig

        self.directory = tempfile.TemporaryDirectory()
        self.session = Session(
            SessionConfig(
                robot=LinkerArmHandRobotConfig(
                    arm=MockArmConfig(n_joints=2),
                    publish_descriptor=False,
                    publish_unified_joint_topics=False,
                ),
                teleop=None,
                teleop_is_joint_space=True,
                mode="direct",
                data_root=Path(self.directory.name),
                use_videos=False,
                policy_id="mock-policy",
                policy_groups=["right_arm"],
            )
        )
        self.session._connect()
        self.session.status.state = "teleop"
        self.session._tick()
        self.keys = set(self.session.robot.action_features)

    def tearDown(self):
        self.session._disconnect()
        self.directory.cleanup()

    def submit(self, sequence=0, action=None, **kw):
        obs = self.session.policy_observation()
        self.session.submit_policy_action(
            session_id=obs["session_id"],
            policy_id="mock-policy",
            sequence=sequence,
            observation_id=obs["observation_id"],
            action=action or dict.fromkeys(self.keys, 0.01),
            **kw,
        )
        return obs

    def test_session_policy_human_takeover_release_and_hand_back(self):
        # Slow CI ticks can exceed the production 200 ms freshness window; this
        # test exercises sequencing, not latency.
        self.session._arbiter.timeout_ns = 2_000_000_000
        self.submit()
        self.session._tick()
        self.assertEqual(self.session._tick_groups["right_arm"]["action_source"], "policy")
        self.assertEqual(self.session.status.last_action, dict.fromkeys(self.keys, 0.01))
        human = {**dict.fromkeys(self.keys, 0.02), "engaged": 1.0}
        self.session.teleop = SimpleNamespace(get_action=lambda: dict(human), disconnect=lambda: None)
        self.session._tick()
        self.assertEqual(self.session._tick_groups["right_arm"]["action_source"], "human")
        human["engaged"] = 0
        self.session._tick()
        self.assertEqual(self.session._tick_groups["right_arm"]["action_source"], "hold")
        # Releasing the clutch keeps the takeover latched; only an explicit
        # hand-back returns control, so a new proposal cannot resume by itself.
        self.session._hand_back()
        self.submit(sequence=1)
        self.session._tick()
        self.assertEqual(self.session._tick_groups["right_arm"]["action_source"], "policy")

    def test_session_rejects_libero_vector_and_old_observation_then_holds(self):
        with self.assertRaisesRegex(ValueError, "joint targets"):
            self.submit(action={"action": np.zeros(7)})
        obs = self.submit()
        expired = obs["monotonic_ns"] + 300_000_000
        with self.assertRaisesRegex(ValueError, "expired"):
            self.submit(sequence=1, now_ns=expired)
        with patch("linker_lerobot.recording.arbitration.time.monotonic_ns", return_value=expired):
            self.session._tick()
        self.assertEqual(self.session._tick_groups["right_arm"]["action_source"], "hold")


if __name__ == "__main__":
    unittest.main()


def test_sampling_override_is_exported_without_modifying_training_checkpoint(tmp_path, monkeypatch):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from linker_lerobot.scripts import pi05_service

    model = tmp_path / "trained"
    model.mkdir()
    PI05Config(num_inference_steps=10).save_pretrained(model)
    (model / "model.safetensors").write_bytes(b"not loaded by this test")
    original = (model / "config.json").read_bytes()
    calls = []

    class Processor:
        def save_pretrained(self, path, config_filename):
            (path / config_filename).write_text("{}")

    def factory(config, **kwargs):
        calls.append(config.num_inference_steps)
        return Processor(), Processor()

    monkeypatch.setattr(pi05_service, "ROOT", tmp_path)
    monkeypatch.setattr("lerobot.policies.factory.make_pre_post_processors", factory)
    monkeypatch.setattr("linker_lerobot.policy_checkpoint.validate_normalizers", lambda *a: None)
    cfg = SimpleNamespace(device="cuda", dtype="bfloat16", compile_model=False, native_alignment=True)
    base, _ = export_checkpoint(cfg, model, tmp_path / "tokenizer", {})
    cfg.num_inference_steps = None
    unchanged, _ = export_checkpoint(cfg, model, tmp_path / "tokenizer", {})
    cfg.num_inference_steps = 5
    changed, config = export_checkpoint(cfg, model, tmp_path / "tokenizer", {})
    assert base == unchanged and changed != base
    assert calls == [10, 10, 5] and config.num_inference_steps == 5
    assert json.loads((changed / "config.json").read_text())["num_inference_steps"] == 5
    assert (changed / "model.safetensors").resolve() == model / "model.safetensors"
    assert (model / "config.json").read_bytes() == original
