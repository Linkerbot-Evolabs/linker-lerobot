"""Policy/Session boundary checks use actual software backends; no hardware access."""

import json
import threading
import time
from dataclasses import asdict

import numpy as np
import pytest

from linker_lerobot.cameras.synthetic import SyntheticCameraConfig
from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.recording.policy import (
    PolicyConfig,
    PolicyContract,
    PolicyRuntime,
    TestPredictor as Predictor,
)
from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig
from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot


def robot_config():
    return LinkerArmHandRobotConfig(
        arm=MockArmConfig(n_joints=2),
        cameras={"head": SyntheticCameraConfig()},
        publish_descriptor=False,
        publish_unified_joint_topics=False,
    )


def policy_config(**kwargs):
    return PolicyConfig(task="test task", **kwargs)


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for worker"
        time.sleep(0.005)


def make_snapshot(robot, contract, cfg, observation_id=1):
    obs = robot.get_observation()
    return contract.snapshot(
        "s",
        observation_id,
        time.monotonic_ns(),
        obs,
        robot.last_capture["samples"],
        robot.last_capture["validity"],
        cfg,
    )


def test_snapshot_is_owned_and_rejects_stale_skew_invalid_state():
    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    try:
        cfg = policy_config()
        contract = PolicyContract.build(cfg, robot, 30)
        obs = robot.get_observation()
        now = time.monotonic_ns()
        samples = robot.last_capture["samples"]
        valid = robot.last_capture["validity"]
        snap = contract.snapshot("s", 1, now, obs, samples, valid, cfg)
        original = snap["raw"]["head"].copy()
        obs["head"][:] = 255
        np.testing.assert_equal(snap["raw"]["head"], original)
        samples["head"]["receive_monotonic_ns"] = now - 150_000_000
        with pytest.raises(ValueError, match="skew"):
            contract.snapshot("s", 2, now, obs, samples, valid, cfg)
        samples["head"]["receive_monotonic_ns"] = now - 300_000_000
        with pytest.raises(ValueError, match="Stale"):
            contract.snapshot("s", 2, now, obs, samples, valid, cfg)
        valid[contract.state_names[0]] = False
        with pytest.raises(ValueError, match="unavailable"):
            contract.snapshot("s", 2, now, obs, samples, valid, cfg)
    finally:
        robot.disconnect()


def test_contract_uses_training_order_and_rejects_wrong_fps_or_embodiment(tmp_path):
    robot = LinkerArmHandRobot(robot_config())
    names = list(reversed(robot.action_features))
    info = {
        "fps": 30,
        "features": {
            "observation.state": {"names": names, "shape": [2]},
            "action": {"names": list(names), "shape": [2]},
            "observation.images.main": {"shape": [48, 64, 3]},
        },
    }
    path = tmp_path / "info.json"
    path.write_text(json.dumps(info))
    cfg = policy_config(dataset_info=str(path), image_map={"observation.images.main": "head"})
    contract = PolicyContract.build(cfg, robot, 30)
    assert contract.action_names == names
    assert contract.images == {"observation.images.main": "head"}
    with pytest.raises(ValueError, match="FPS"):
        PolicyContract.build(cfg, robot, 20)
    info["features"]["action"]["names"][0] = "libero.delta_x"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="absolute joint"):
        PolicyContract.build(cfg, robot, 30)


def test_scheduler_preserves_observation_and_drops_late_steps():
    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    cfg = policy_config()
    contract = PolicyContract.build(cfg, robot, 30)
    runtime = PolicyRuntime(cfg, contract, Predictor(cfg, contract, robot), 0.2)
    try:
        snap = make_snapshot(robot, contract, cfg)
        runtime.step(snap, now_ns=snap["monotonic_ns"])
        wait_for(lambda: runtime.stats["completed"] == 1)
        proposal = runtime.step(None, now_ns=snap["monotonic_ns"] + 75_000_000)
        assert proposal["observation_id"] == 1 and proposal["session_id"] == "s"
        assert set(proposal["action"]) == set(robot.action_features)
        np.testing.assert_allclose(list(proposal["action"].values()), 0.008)
        assert runtime.stats["skipped_steps"] == 3
        assert runtime.step(None, now_ns=snap["monotonic_ns"] + 76_000_000) is None
        assert runtime.step(None, now_ns=snap["monotonic_ns"] + 210_000_000) is None
    finally:
        runtime.close()
        robot.disconnect()


def test_inflight_chunk_cannot_survive_takeover_release():
    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    cfg = policy_config()
    contract = PolicyContract.build(cfg, robot, 30)
    started, finish = threading.Event(), threading.Event()

    class Slow(Predictor):
        def __call__(self, snapshot):
            started.set()
            assert finish.wait(3)
            return super().__call__(snapshot)

    runtime = PolicyRuntime(cfg, contract, Slow(cfg, contract, robot), 0.2)
    try:
        snap = make_snapshot(robot, contract, cfg)
        runtime.step(snap)
        assert started.wait(3)
        assert runtime.step(None, paused=True) is None
        assert runtime.step(None, paused=False) is None
        finish.set()
        wait_for(lambda: runtime.stats["completed"] == 1)
        assert runtime.step(None) is None
        assert runtime.stats["superseded"] == 1
    finally:
        finish.set()
        runtime.close()
        robot.disconnect()


@pytest.mark.parametrize("bad", [np.full((5, 2), np.nan), np.zeros((5, 7)), np.zeros((1, 2))])
def test_bad_model_outputs_never_reach_session(bad):
    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    cfg = policy_config()
    contract = PolicyContract.build(cfg, robot, 30)

    class Bad(Predictor):
        def __call__(self, snapshot):
            return bad

    runtime = PolicyRuntime(cfg, contract, Bad(cfg, contract, robot), 0.2)
    try:
        runtime.step(make_snapshot(robot, contract, cfg))
        wait_for(lambda: runtime.stats["failures"] == 1)
        assert runtime.step(None) is None
        assert runtime.stats["submitted"] == 0
    finally:
        runtime.close()
        robot.disconnect()


def test_managed_session_runs_real_control_loop_and_stops_worker(tmp_path):
    session = Session(
        SessionConfig(
            robot=robot_config(),
            teleop=None,
            mode="direct",
            teleop_is_joint_space=True,
            use_videos=False,
            data_root=tmp_path,
            policy=asdict(policy_config()),
        )
    )
    try:
        session.start()
        wait_for(
            lambda: (
                session.failure is not None
                or (
                    session._policy_runtime
                    and session._policy_runtime.stats["submitted"] >= 2
                    and session._policy_runtime.stats["installed"] >= 1
                    and any(v > 0 for v in session.status.last_action.values())
                )
            )
        )
        assert session.failure is None
        assert session._policy_proposal["observation_id"] < session._observation_id
        assert all(v["action_source"] == "policy" for v in session._tick_groups.values())
        assert any(v > 0 for v in session.status.last_action.values())
        assert "images" not in session.policy_observation()
    finally:
        session.stop()
    assert not session._policy_runtime._thread.is_alive()
    assert not session.robot.is_connected
    assert session.failure is None


def test_disabled_policy_keeps_existing_session_path(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("Disabled policy instantiated inference")

    monkeypatch.setattr("linker_lerobot.recording.policy.PolicyRuntime", forbidden)
    session = Session(
        SessionConfig(
            robot=robot_config(),
            teleop=None,
            mode="direct",
            teleop_is_joint_space=True,
            use_videos=False,
            data_root=tmp_path,
        )
    )
    try:
        session.start()
        wait_for(lambda: session.failure is not None or session.status.tick >= 3)
        assert session.failure is None
        assert session._policy_runtime is None
        assert session.config.policy_id is None
    finally:
        session.stop()


def test_stop_during_model_loading_does_not_connect_devices(tmp_path, monkeypatch):
    started, finish = threading.Event(), threading.Event()

    class Loading(Predictor):
        def __init__(self, *args):
            started.set()
            assert finish.wait(3)
            super().__init__(*args)

    def forbidden(*args, **kwargs):
        raise AssertionError("Cancelled startup connected a device")

    monkeypatch.setattr("linker_lerobot.recording.policy.TestPredictor", Loading)
    monkeypatch.setattr(LinkerArmHandRobot, "connect", forbidden)
    session = Session(
        SessionConfig(robot=robot_config(), teleop=None, data_root=tmp_path, policy=asdict(policy_config()))
    )
    try:
        session.start()
        assert started.wait(3)
        with pytest.raises(TimeoutError):
            session.stop(timeout=0.01)
    finally:
        finish.set()
        session.stop()
    assert session.failure is None
    assert session.status.state == "idle"
    assert not session.robot.is_connected
    assert not session._policy_runtime._thread.is_alive()


def test_mock_replaces_all_devices_without_touching_capture_preset():
    from linker_lerobot.scripts.policy_session import robot_config as decode
    from linker_lerobot.web.presets import BUILTIN_PRESETS

    preset = BUILTIN_PRESETS[1].model_copy(deep=True)
    before = preset.model_dump()
    cfg = decode(preset, mock=True)
    assert cfg.arm_for("right").type == "mock"
    assert cfg.hand_for("right").type == "mock"
    assert cfg.arm_for("right").joint_names == preset.robot["arm"]["joint_names"]
    assert not cfg.publish_unified_joint_topics and not cfg.publish_descriptor
    assert preset.model_dump() == before


def test_test_policy_rejects_hardware_before_connection():
    from linker_lerobot.scripts.policy_session import robot_config as decode
    from linker_lerobot.web.presets import BUILTIN_PRESETS

    robot = LinkerArmHandRobot(decode(BUILTIN_PRESETS[1]))
    contract = PolicyContract([], list(robot.action_features), {}, 30)
    with pytest.raises(ValueError, match="real hardware"):
        Predictor(policy_config(), contract, robot)
    assert not robot.is_connected


def test_sensor_check_cannot_change_training_order_or_refresh_stale_frame():
    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    try:
        cfg = policy_config()
        contract = PolicyContract.build(cfg, robot, 30)
        obs = robot.get_observation()
        samples = robot.last_capture["samples"]
        samples["head"]["timestamp_regressed"] = True
        with pytest.raises(ValueError, match="regressed"):
            contract.snapshot("s", 1, time.monotonic_ns(), obs, samples, robot.last_capture["validity"], cfg)
    finally:
        robot.disconnect()


def test_inference_failure_and_shutdown_do_not_dispatch_in_worker():
    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    cfg = policy_config()
    contract = PolicyContract.build(cfg, robot, 30)
    started, finish = threading.Event(), threading.Event()

    class Blocking(Predictor):
        def __call__(self, snapshot):
            started.set()
            finish.wait(3)
            return super().__call__(snapshot)

        def close(self):
            finish.set()

    runtime = PolicyRuntime(cfg, contract, Blocking(cfg, contract, robot), 0.2)
    try:
        runtime.step(make_snapshot(robot, contract, cfg))
        assert started.wait(3)
        runtime.close()
        assert not runtime._thread.is_alive()
        assert runtime.step(None) is None
        assert robot.last_dispatch == {}
    finally:
        finish.set()
        robot.disconnect()


@pytest.mark.parametrize("rtc", [False, True])
def test_rpc_client_to_session_uses_original_observation(
    tmp_path, monkeypatch, rtc, prefix_mode="strict", jerk=False
):
    from types import SimpleNamespace

    import torch

    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.policy_server import PolicyServer
    from lerobot.configs.types import FeatureType, PolicyFeature
    from linker_lerobot import diagnostics
    from linker_lerobot.scripts.pi05_service import start_server

    robot = LinkerArmHandRobot(robot_config())
    shaped = prefix_mode == "model_plan"
    prefixes = []
    names = list(robot.action_features)
    info = tmp_path / "info.json"
    info.write_text(
        json.dumps(
            {
                "fps": 30,
                "features": {
                    "observation.state": {"names": names, "shape": [2]},
                    "action": {"names": names, "shape": [2]},
                    "observation.images.head": {"shape": [48, 64, 3]},
                },
            }
        )
    )
    model_config = SimpleNamespace(
        type="pi05",
        chunk_size=50 if rtc else 5,
        rtc_config=None,
        input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        image_features={"observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64))},
    )

    class Model(torch.nn.Module):
        config = model_config

        def reset(self):
            pass

        def init_rtc_processor(self):
            self.rtc_processor = self.config.rtc_config

        def predict_action_chunk(self, batch, **kwargs):
            assert batch["observation.images.head"].shape == (1, 3, 48, 64)
            if shaped:
                time.sleep(0.55)  # exercise the incident's budget, with real loopback RPC
                prefixes.append(kwargs.get("prev_chunk_left_over"))
            return batch["observation.state"][:, None, :].repeat(1, self.config.chunk_size, 1) + (
                0.2 if shaped else 0.01
            )

    model = Model()
    monkeypatch.setattr(
        "lerobot.configs.policies.PreTrainedConfig.from_pretrained", lambda *a, **kw: model_config
    )
    monkeypatch.setattr(
        "lerobot.async_inference.policy_server.get_policy_class",
        lambda _: SimpleNamespace(from_pretrained=lambda *a, **kw: model),
    )
    monkeypatch.setattr(
        "lerobot.async_inference.policy_server.make_pre_post_processors",
        lambda *a, **kw: (lambda x: x, lambda x: x.cpu()),
    )
    service = PolicyServer(
        PolicyServerConfig(inference_latency=0, obs_queue_timeout=0.01), telemetry=diagnostics
    )
    service.rtc_ready = True  # Tiny stand-in; the full model has a separate GPU replay.
    service.rtc_warmup_ms = 550 if shaped else 0
    service.fixed_policy_setup = True
    server, port = start_server(service, "127.0.0.1:0")
    cfg = policy_config(
        backend="rpc",
        rtc=rtc,
        chunk_steps=50 if rtc else 5,
        max_observation_age_s=2.0 if shaped else 1.0 if rtc else 0.2,
        rtc_horizon=30 if shaped else 20,
        rtc_prefix_mode=prefix_mode,
        execution={"smoothing_enabled": shaped, "jerk_enabled": jerk},
        checkpoint="fixture",
        dataset_info=str(info),
        device="cpu",
        server_address=f"127.0.0.1:{port}",
    )
    session = Session(
        SessionConfig(
            robot=robot_config(),
            teleop=None,
            mode="direct",
            use_videos=False,
            teleop_is_joint_space=True,
            data_root=tmp_path / "capture",
            policy=asdict(cfg),
        )
    )
    try:
        session.start()
        wait_for(
            lambda: (
                session.failure is not None
                or (
                    session._policy_runtime
                    and session._policy_runtime.stats["submitted"] > 2
                    and any(v > 0 for v in session.status.last_action.values())
                    and (
                        not rtc
                        or session._policy_runtime.report()["rtc"].get(
                            "max_consecutive_model_guided_installed" if shaped else "guided_installed", 0
                        )
                        >= (10 if shaped else 2)
                    )
                )
            ),
            timeout=20 if shaped else 8,
        )
        assert session.failure is None
        assert session._policy_runtime.stats["failures"] == 0
        assert session._policy_proposal["observation_id"] < session._observation_id
        assert service.model_load_count == 1
        assert any(v > 0 for v in session.status.last_action.values())
        if rtc:
            assert session._policy_runtime.report()["rtc"]["effective"]
            assert session._policy_runtime.report()["rtc"].get("simulated_receipts", 0) == 0
            assert all(entry["policy_trace"]["block_id"] for entry in session.robot.last_dispatch.values())
        if shaped:
            stats = session._policy_runtime.report()["rtc"]
            assert stats["model_guided_installed"] >= 10
            assert stats["normal_shaping_receipts"] > 10
            assert stats["steady_guided_install_fraction"] >= 0.9
            assert len([p for p in prefixes if p is not None]) >= 10
            assert all(p.ndim == 3 and 20 <= p.shape[1] <= 30 for p in prefixes if p is not None)
            assert session._policy_runtime._active[1].shape == (50, 2)
    finally:
        session.stop()
        server.stop(0).wait()
    assert session.failure is None


def test_model_plan_installs_ten_consecutive_guided_chunks_with_smoothing_and_rpc(tmp_path, monkeypatch):
    test_rpc_client_to_session_uses_original_observation(
        tmp_path, monkeypatch, True, prefix_mode="model_plan"
    )


def test_oldest_sensor_deadline_survives_model_and_arbiter():
    from linker_lerobot.recording.arbitration import ControlArbiter

    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    cfg = policy_config()
    contract = PolicyContract.build(cfg, robot, 30)
    runtime = PolicyRuntime(cfg, contract, Predictor(cfg, contract, robot), 0.2)
    try:
        obs = robot.get_observation()
        now = time.monotonic_ns()
        samples = robot.last_capture["samples"]
        samples["head"]["receive_monotonic_ns"] = now - 90_000_000
        snap = contract.snapshot("s", 1, now, obs, samples, robot.last_capture["validity"], cfg)
        assert snap["valid_until_ns"] == now + 110_000_000
        runtime.step(snap, now_ns=now)
        wait_for(lambda: runtime.stats["completed"] == 1)
        proposal = runtime.step(None, now_ns=now + 75_000_000)
        arbiter = ControlArbiter(robot.action_features, "s", policy_id="p")
        arbiter.observe(1, now)
        arbiter.submit(policy_id="p", now_ns=now + 75_000_000, **proposal)
        _, groups, _, _ = arbiter.resolve(obs, {}, set(), now_ns=now + 120_000_000)
        assert all(group["action_source"] == "hold" for group in groups.values())
    finally:
        runtime.close()
        robot.disconnect()


def test_backend_read_stamp_precedes_slow_camera_read():
    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    original = robot.cameras["head"].read_frame

    def slow_frame():
        time.sleep(0.03)
        return original()

    robot.cameras["head"].read_frame = slow_frame
    try:
        robot.get_observation()
        samples = robot.last_capture["samples"]
        assert (
            samples["head"]["receive_monotonic_ns"] - samples["right_arm"]["receive_monotonic_ns"]
            >= 25_000_000
        )
    finally:
        robot.disconnect()


def test_native_client_uses_lerobot_pre_and_post_processors(monkeypatch):
    from types import SimpleNamespace

    import torch

    from lerobot.configs.types import FeatureType, PolicyFeature
    from linker_lerobot.recording.policy import NativePredictor

    robot = LinkerArmHandRobot(robot_config())
    robot.connect()
    cfg = policy_config()
    contract = PolicyContract.build(cfg, robot, 30)
    model_config = SimpleNamespace(
        type="pi05",
        chunk_size=5,
        dtype="float32",
        input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        image_features={
            "observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
            "observation.images.empty_camera_0": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
        },
    )
    pre_calls, post_calls = [], []

    def pre(batch):
        pre_calls.append(batch)
        batch["observation.state"] += 0.25
        return batch

    def post(actions):
        post_calls.append(actions)
        return actions * 2

    class Model(torch.nn.Module):
        def reset(self):
            pass

        def predict_action_chunk(self, batch):
            assert batch["task"] == "test task"
            assert batch["observation.images.head"].dtype == torch.float32
            assert batch["observation.images.head"].shape == (1, 3, 48, 64)
            return batch["observation.state"][:, None, :].repeat(1, 5, 1)

    monkeypatch.setattr(
        "lerobot.configs.policies.PreTrainedConfig.from_pretrained", lambda *a, **kw: model_config
    )
    monkeypatch.setattr(
        "lerobot.policies.factory.get_policy_class",
        lambda _: SimpleNamespace(from_pretrained=lambda *a, **kw: Model()),
    )
    monkeypatch.setattr("lerobot.policies.factory.make_pre_post_processors", lambda *a, **kw: (pre, post))
    monkeypatch.setattr("linker_lerobot.policy_checkpoint.validate_normalizers", lambda *a: None)
    try:
        predictor = NativePredictor(cfg, contract, robot)
        actual = predictor(make_snapshot(robot, contract, cfg))
        np.testing.assert_allclose(actual, np.full((5, 2), 0.5))
        assert len(pre_calls) == len(post_calls) == 1
    finally:
        robot.disconnect()


def test_saved_neural_checkpoint_runs_native_session_without_model_mocks(tmp_path):
    """Random ACT weights verify actual loading/inference plumbing, not trained task performance."""
    import torch

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    robot = LinkerArmHandRobot(robot_config())
    names = list(robot.action_features)
    checkpoint = tmp_path / "checkpoint"
    config = ACTConfig(
        device="cpu",
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            "observation.images.head": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 48, 64)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        chunk_size=5,
        n_action_steps=5,
        dim_model=32,
        dim_feedforward=64,
        n_heads=4,
        n_encoder_layers=1,
        use_vae=False,
        pretrained_backbone_weights=None,
    )
    ACTPolicy(config).save_pretrained(checkpoint)
    stats = {
        "observation.state": {"mean": torch.zeros(2), "std": torch.ones(2)},
        "observation.images.head": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
        "action": {"mean": torch.full((2,), 0.02), "std": torch.full((2,), 0.001)},
    }
    pre, post = make_pre_post_processors(config, dataset_stats=stats)
    pre.save_pretrained(checkpoint)
    post.save_pretrained(checkpoint)
    info = tmp_path / "info.json"
    info.write_text(
        json.dumps(
            {
                "fps": 30,
                "features": {
                    "observation.state": {"names": names, "shape": [2]},
                    "action": {"names": names, "shape": [2]},
                    "observation.images.head": {"shape": [48, 64, 3]},
                },
            }
        )
    )
    cfg = policy_config(
        backend="native", checkpoint=str(checkpoint), dataset_info=str(info), device="cpu", dtype="float32"
    )
    session = Session(
        SessionConfig(
            robot=robot_config(),
            teleop=None,
            mode="direct",
            teleop_is_joint_space=True,
            use_videos=False,
            data_root=tmp_path / "capture",
            policy=asdict(cfg),
        )
    )
    try:
        session.start()
        wait_for(
            lambda: (
                session.failure is not None
                or (
                    session._policy_runtime
                    and session._policy_runtime.stats["submitted"] >= 3
                    and session._policy_runtime.stats["installed"] >= 1
                    and any(v != 0 for v in session.status.last_action.values())
                )
            ),
            timeout=15,
        )
        assert session.failure is None
        assert session._policy_runtime.stats["failures"] == 0
        assert session._policy_proposal["observation_id"] < session._observation_id
        assert all(0.01 < value < 0.03 for value in session.status.last_action.values())
    finally:
        session.stop()
        torch.set_num_threads(threads)
    assert session.failure is None


@pytest.mark.parametrize("rtc", [False, True])
def test_exhausted_short_chunk_holds_and_resumes_without_validation_fault(tmp_path, monkeypatch, rtc):
    """Real Session/arbiter/target queues, slow CPU stand-in, synthetic devices."""
    from lerobot.policies.rtc.protocol import RTCResult
    from linker_lerobot.recording.rtc import Prediction

    names = list(LinkerArmHandRobot(robot_config()).action_features)
    info = tmp_path / "info.json"
    info.write_text(
        json.dumps(
            {
                "fps": 30,
                "features": {
                    "observation.state": {"shape": [2], "names": names},
                    "action": {"shape": [2], "names": names},
                    "observation.images.head": {"shape": [48, 64, 3]},
                },
            }
        )
    )

    class SlowPredictor:
        rtc_warmup_ms = 0.0

        def __init__(self, cfg, contract, robot):
            self.closed = threading.Event()

        def reset(self):
            pass

        def close(self):
            self.closed.set()

        def __call__(self, snap):
            self.closed.wait(0.42)
            actions = np.full((20, 2), 0.03)
            if rtc:
                req = snap["_rtc_context"]
                assert req.parent_id is None  # 12-step horizon cannot cover this latency.
                return Prediction(actions, RTCResult(req, False, req.reason, 0))
            return actions

    monkeypatch.setattr("linker_lerobot.recording.policy.RpcPredictor", SlowPredictor)
    original_send = LinkerArmHandRobot.send_action
    hold_calls = []

    def observe_hold(robot, action, **kwargs):
        if kwargs.get("policy_trace") is None:
            assert action == {}  # Robot reads a fresh measured hold, not an old numeric target.
            hold_calls.append(True)
        return original_send(robot, action, **kwargs)

    monkeypatch.setattr(LinkerArmHandRobot, "send_action", observe_hold)
    cfg = policy_config(
        backend="rpc",
        checkpoint="offline",
        dataset_info=str(info),
        rtc=rtc,
        chunk_steps=20,
        rtc_horizon=12,
        max_observation_age_s=1.0,
    )
    session = Session(
        SessionConfig(
            robot=robot_config(),
            teleop=None,
            mode="direct",
            use_videos=False,
            teleop_is_joint_space=True,
            data_root=tmp_path / "capture",
            policy=asdict(cfg),
        )
    )
    sources = []

    def capture(phase, **kwargs):
        if phase == "dispatch":
            sources.append(session._tick_groups["right_arm"]["action_source"])

    monkeypatch.setattr(session, "_diagnostic_tick", capture)
    try:
        session.start()
        wait_for(
            lambda: (
                session.failure is not None
                or (session._policy_runtime and session._policy_runtime.stats["installed"] >= 2)
            ),
            timeout=5,
        )
        assert session.failure is None
        assert session._policy_runtime.stats["installed"] >= 2
        first, last = sources.index("policy"), len(sources) - 1 - sources[::-1].index("policy")
        assert "hold" in sources[first:last] and hold_calls
    finally:
        session.stop()
