"""Deployment regressions: geometry, cold CLI startup, controller ownership and shadow IO."""

import importlib.util
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from linker_lerobot.cameras.preprocessing import letterbox_square
from linker_lerobot.policy_preflight import validate_controllers
from linker_lerobot.recording.policy import PolicyConfig, PolicyContract
from linker_lerobot.robots.linker_arm_hand import LinkerArmHandRobot
from linker_lerobot.scripts.policy_session import execute
from tests.linker.test_policy_session import make_snapshot, robot_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "shape,rows",
    [((1600, 2592, 3), 138), ((1200, 1920, 3), 140), ((394, 640, 3), 138), ((400, 640, 3), 140)],
)
def test_letterbox_matches_training_geometry_and_rgb(shape, rows):
    image = np.zeros(shape, np.uint8)
    image[:] = (25, 100, 240)
    actual = letterbox_square(image, 224)
    expected = np.zeros((224, 224, 3), np.uint8)
    start = (224 - rows) // 2
    expected[start : start + rows] = (25, 100, 240)
    np.testing.assert_array_equal(actual, expected)


def dataset_info(tmp_path, robot, size=32):
    names = list(robot.action_features)
    info = {
        "fps": 30,
        "features": {
            "observation.state": {"names": names, "shape": [len(names)]},
            "action": {"names": names, "shape": [len(names)]},
            "observation.images.head": {"shape": [size, size, 3]},
        },
    }
    path = tmp_path / "info.json"
    path.write_text(json.dumps(info))
    return path


def test_letterboxed_snapshot_and_rpc_features_agree(tmp_path):
    from lerobot.async_inference.helpers import raw_observation_to_observation
    from lerobot.configs.types import FeatureType, PolicyFeature
    from linker_lerobot.convert.task_collection import _image
    from linker_lerobot.scripts.pi05_service import raw_observation, recorded_features

    robot = LinkerArmHandRobot(robot_config())
    cfg = PolicyConfig(
        task="test", dataset_info=str(dataset_info(tmp_path, robot)), image_resize_mode="letterbox"
    )
    contract = PolicyContract.build(cfg, robot, 30)
    robot.connect()
    try:
        snapshot = make_snapshot(robot, contract, cfg)
        original = robot.last_capture  # robot remains connected; snapshot must own the image
        assert original
        pixels = snapshot["raw"]["head"]
        samples = {
            "observation.state": np.zeros((1, 2), np.float32),
            "observation.images.head": pixels.transpose(2, 0, 1)[None].astype(np.float32) / 255,
            "task": np.asarray(["test"]),
        }
        features = contract.features(robot)
        assert features == recorded_features(samples, contract.state_names)
        images = {"observation.images.head": PolicyFeature(FeatureType.VISUAL, (3, 32, 32))}
        native = raw_observation_to_observation(snapshot["raw"], features, images)
        rpc = raw_observation_to_observation(
            raw_observation(samples, 0, contract.state_names), features, images
        )
        torch.testing.assert_close(native["observation.images.head"], rpc["observation.images.head"])
        assert _image is letterbox_square
    finally:
        robot.disconnect()


def test_training_view_rejects_wrong_geometry_and_checkpoint_shape(tmp_path):
    robot = LinkerArmHandRobot(robot_config())
    path = dataset_info(tmp_path, robot)
    (tmp_path / "linker").mkdir()
    (tmp_path / "linker/training_view.json").write_text(
        json.dumps(
            {
                "schema": "linker_bc_training_v1",
                "state": "joint_positions",
                "action": "absolute_joint_targets_rad",
                "image_size": 32,
            }
        )
    )
    with pytest.raises(ValueError, match="letterbox"):
        PolicyContract.build(PolicyConfig(task="test", dataset_info=str(path)), robot, 30)
    cfg = PolicyConfig(task="test", dataset_info=str(path), image_resize_mode="letterbox")
    contract = PolicyContract.build(cfg, robot, 30)
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    model = PI05Config(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
            "observation.images.head": PolicyFeature(FeatureType.VISUAL, (3, 224, 224)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    with pytest.raises(ValueError, match="image size"):
        contract.validate_checkpoint(model, cfg)


def test_pi05_config_loads_in_fresh_process(tmp_path):
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    PI05Config().save_pretrained(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from linker_lerobot.policy_checkpoint import load_config; import sys; print(load_config(sys.argv[1]).type)",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "pi05"


def test_preflight_rejects_wrong_controller_even_at_same_topic():
    from linker_lerobot.robots.config import LinkerArmHandRobotConfig, Ros2JointTrajectoryArmConfig

    cfg = LinkerArmHandRobotConfig(arm=Ros2JointTrajectoryArmConfig(joint_names=["j1"]))
    controller = SimpleNamespace(
        name="right_arm_controller", type="linker_pico_servo/PicoServoController", state="active"
    )
    with pytest.raises(ValueError, match="PicoServoController"):
        validate_controllers(cfg, [controller])
    controller.type = "joint_trajectory_controller/JointTrajectoryController"
    validate_controllers(cfg, [controller])
    controller.state = "inactive"
    with pytest.raises(ValueError, match="inactive"):
        validate_controllers(cfg, [controller])


def shadow_config(tmp_path):
    preset = {
        "name": "shadow",
        "robot": {
            "type": "linker_arm_hand",
            "arm": {"type": "mock", "n_joints": 2},
            "cameras": {"head": {"type": "synthetic", "width": 64, "height": 48, "fps": 30}},
            "publish_descriptor": False,
            "publish_unified_joint_topics": False,
        },
        "teleop": None,
        "fps": 30,
    }
    path = tmp_path / "preset.json"
    path.write_text(json.dumps(preset))
    return {
        "capture_config": str(path),
        "duration_s": 0.4,
        "output_dir": str(tmp_path / "runs"),
        "policy": asdict(PolicyConfig(task="shadow test")),
    }


@pytest.mark.parametrize("command", ["check", "mock", "sensors", "shadow", "run"])
@pytest.mark.parametrize(
    "teleop",
    [
        {"type": "linker_pico", "arm_control_backend": "pico_servo", "autostart_bridge": True},
        {"type": "unavailable_capture_teleoperator", "legacy_setting": True},
    ],
)
def test_policy_commands_ignore_capture_teleoperator(tmp_path, monkeypatch, command, teleop):
    from linker_lerobot.recording import Session
    from linker_lerobot.recording.policy import TestPredictor

    cfg = shadow_config(tmp_path)
    preset_path = Path(cfg["capture_config"])
    preset = json.loads(preset_path.read_text())
    preset["teleop"] = teleop
    preset_path.write_text(json.dumps(preset))
    original_preset = preset_path.read_bytes()
    cfg["policy"].update(max_observation_age_s=1.0)
    if command == "run":
        # The real entry point requires a trained backend. Use a CPU stand-in
        # with the same contract on MockArm; never connect a real device.
        cfg["policy"].update(
            backend="native",
            checkpoint="fixture",
            device="cpu",
            dataset_info=str(dataset_info(tmp_path, LinkerArmHandRobot(robot_config()))),
        )
        monkeypatch.setattr("linker_lerobot.recording.policy.NativePredictor", TestPredictor)
        monkeypatch.setattr("linker_lerobot.policy_preflight.checkpoint_preflight", lambda *a: None)

    def forbidden(*args, **kwargs):
        raise AssertionError("Policy entry point accessed a teleoperator")

    monkeypatch.setattr("lerobot.teleoperators.utils.make_teleoperator_from_config", forbidden)
    monkeypatch.setattr(Session, "_guard_pico_input", forbidden)
    sessions = []
    original_init = Session.__init__

    def remember(self, config):
        original_init(self, config)
        sessions.append(self)

    monkeypatch.setattr(Session, "__init__", remember)
    out = execute(command, cfg)
    report = json.loads((out / "report.json").read_text())
    assert report["success"]
    assert preset_path.read_bytes() == original_preset
    if command == "check":
        assert not sessions
    else:
        (session,) = sessions
        assert session.config.teleop is None and session.teleop is None
        assert session.config.teleop_is_joint_space and not session._pico_paused
        if command in {"run", "mock"}:
            assert report["policy_runtime"]["submitted"] > 0
            assert all(group["action_source"] == "policy" for group in session._tick_groups.values())
        elif command == "shadow":
            assert report["shadow_scheduled"] > 0 and report["last_action"] == {}
        else:
            assert report["sensor_samples"] > 0 and report["last_action"] == {}


def test_shadow_predicts_and_schedules_without_any_command(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("shadow sent a hardware command")

    from linker_lerobot.recording import Session

    monkeypatch.setattr(LinkerArmHandRobot, "send_action", forbidden)
    monkeypatch.setattr(Session, "submit_policy_action", forbidden)
    out = execute("shadow", shadow_config(tmp_path))
    report = json.loads((out / "report.json").read_text())
    assert report["success"] and report["shadow_scheduled"] > 0
    assert report["policy_runtime"]["submitted"] == 0
    assert report["last_action"] == {}
    assert (out / "predictions.jsonl").read_text().strip()
    assert report["policy_runtime"]["latency_ms"]["observation_to_result_ms"]["count"] > 0


def test_shadow_model_failure_is_reported_and_worker_stopped(tmp_path, monkeypatch):
    import threading

    from linker_lerobot.recording.policy import TestPredictor

    def broken(*args):
        raise RuntimeError("injected inference failure")

    monkeypatch.setattr(TestPredictor, "__call__", broken)
    cfg = shadow_config(tmp_path)
    with pytest.raises(RuntimeError, match="Acceptance failed"):
        execute("shadow", cfg)
    report = json.loads(next((tmp_path / "runs").glob("*/report.json")).read_text())
    assert not report["success"] and report["policy_runtime"]["failures"] > 0
    assert not any(t.name == "linker-policy" for t in threading.enumerate())


def test_check_failure_has_report_without_connecting(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("check connected hardware")

    monkeypatch.setattr(LinkerArmHandRobot, "connect", forbidden)
    cfg = shadow_config(tmp_path)
    cfg["policy"].update(backend="native", checkpoint=str(tmp_path / "missing"), dataset_info="missing")
    with pytest.raises(FileNotFoundError):
        execute("check", cfg)
    report = json.loads(next((tmp_path / "runs").glob("*/report.json")).read_text())
    assert not report["success"] and "FileNotFoundError" in report["error"]


def test_station_conversion_selects_trajectory_driver_without_mutating_source(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "prepare_policy_station", ROOT / "scripts/prepare_policy_station.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = {
        "name": "pico",
        "robot": {
            "side": "right",
            "arm": {
                "type": "ros2_pico_servo",
                "controller_name": "right_arm_controller",
                "joint_names": ["j1"],
            },
            "cameras": {"head": {}, "unused": {}},
        },
        "teleop": {"type": "linker_pico", "arm_control_backend": "pico_servo"},
    }
    converted = module.trajectory_preset(source, {"fps": 30, "features": {"observation.images.head": {}}})
    assert source["robot"]["arm"]["type"] == "ros2_pico_servo"
    assert converted["robot"]["arm"]["type"] == "ros2_joint_trajectory"
    assert converted["robot"]["arm"]["driver_kind"] == "rokae"
    assert "controller_name" not in converted["robot"]["arm"]
    assert converted["teleop"] is None
    assert source["teleop"] == {"type": "linker_pico", "arm_control_backend": "pico_servo"}
    assert list(converted["robot"]["cameras"]) == ["head"]


def test_prepared_session_reuses_warmed_rpc_model(tmp_path, monkeypatch):
    import pickle

    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.policy_server import PolicyServer
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.transport import services_pb2 as pb
    from linker_lerobot.recording.policy import RpcPredictor
    from linker_lerobot.scripts import pi05_service as service_module
    from linker_lerobot.scripts.pi05_inference import read_settings
    from linker_lerobot.scripts.policy_session import (
        capture_preset,
        read_config,
        robot_config as decode_robot,
    )

    template = shadow_config(tmp_path)
    robot = LinkerArmHandRobot(decode_robot(capture_preset(template)))
    info = dataset_info(tmp_path, robot)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    template["policy"].update(
        backend="rpc",
        checkpoint=str(checkpoint),
        dataset_info=str(info),
        device="cpu",
        image_resize_mode="letterbox",
    )
    template_path = tmp_path / "session.json"
    template_path.write_text(json.dumps(template))
    model_config = PI05Config(
        device="cpu",
        dtype="bfloat16",
        chunk_size=5,
        n_action_steps=5,
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
            "observation.images.head": PolicyFeature(FeatureType.VISUAL, (3, 32, 32)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    monkeypatch.setattr(service_module, "export_checkpoint", lambda *args: (checkpoint, model_config))
    cfg = read_settings(ROOT / "configs/policies/pi05/inference.json")
    cfg.device, cfg.session_config = "cpu", str(template_path)
    samples = {
        "observation.state": np.zeros((1, 2), np.float32),
        "observation.images.head": np.zeros((1, 3, 32, 32), np.float32),
        "task": np.asarray(["test"]),
    }
    resolved, service_path = service_module.prepare_session_config(cfg, checkpoint, tmp_path, samples, {})
    assert json.loads(service_path.read_text())["session_config"] == str(resolved)
    setup = service_module.policy_setup(cfg, checkpoint, model_config, samples)

    class Model(torch.nn.Module):
        config = model_config

        def reset(self):
            pass

        def predict_action_chunk(self, batch):
            assert batch["observation.images.head"].shape == (1, 3, 32, 32)
            return batch["observation.state"][:, None, :].repeat(1, 5, 1) + 0.01

    monkeypatch.setattr(
        "lerobot.configs.policies.PreTrainedConfig.from_pretrained", lambda *a, **kw: model_config
    )
    monkeypatch.setattr(
        "lerobot.async_inference.policy_server.get_policy_class",
        lambda _: SimpleNamespace(from_pretrained=lambda *a, **kw: Model()),
    )
    monkeypatch.setattr(
        "lerobot.async_inference.policy_server.make_pre_post_processors",
        lambda *a, **kw: (lambda x: x, lambda x: x.cpu()),
    )
    service = PolicyServer(PolicyServerConfig(inference_latency=0, obs_queue_timeout=0.01))
    service.SendPolicyInstructions(
        pb.PolicySetup(data=pickle.dumps(setup)), SimpleNamespace(peer=lambda: "warmup")
    )
    server, port = service_module.start_server(service, "127.0.0.1:0")
    predictor = None
    robot.connect()
    try:
        policy = PolicyConfig(**read_config(resolved)["policy"])
        policy.server_address = f"127.0.0.1:{port}"
        contract = PolicyContract.build(policy, robot, 30)
        predictor = RpcPredictor(policy, contract, robot)
        predictor.reset()
        actions = predictor(make_snapshot(robot, contract, policy))
        assert actions.shape == (5, 2) and np.isfinite(actions).all()
        assert service.model_load_count == 1
    finally:
        if predictor:
            predictor.close()
        robot.disconnect()
        server.stop(0).wait()


def test_local_samples_use_dataset_camera_keys_and_task(tmp_path):
    import av
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from linker_lerobot.scripts.policy_samples import read_local_observations

    for name in ("data", "meta/episodes", "videos"):
        (tmp_path / name).mkdir(parents=True)
    key = "observation.images.head_left"
    (tmp_path / "meta/info.json").write_text(
        json.dumps(
            {
                "fps": 30,
                "features": {"observation.state": {}, key: {}},
                "video_path": "videos/{video_key}.mp4",
            }
        )
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame({"task_index": [0]}, index=["real recorded task"])),
        tmp_path / "meta/tasks.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "episode_index": 0,
                    "frame_index": i,
                    "timestamp": i / 30,
                    "task_index": 0,
                    "observation.state": [i, 2],
                }
                for i in range(3)
            ]
        ),
        tmp_path / "data/frames.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "episode_index": 0,
                    f"videos/{key}/chunk_index": 0,
                    f"videos/{key}/file_index": 0,
                    f"videos/{key}/from_timestamp": 0.0,
                }
            ]
        ),
        tmp_path / "meta/episodes/meta.parquet",
    )
    with av.open(str(tmp_path / f"videos/{key}.mp4"), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(3):
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(np.full((32, 32, 3), 40 + i * 40, np.uint8), format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    samples = read_local_observations(SimpleNamespace(service_fps=30, sample_frames=[0, 2]), tmp_path)
    np.testing.assert_array_equal(samples["observation.state"], [[0, 2], [2, 2]])
    assert samples["task"].tolist() == ["real recorded task", "real recorded task"]
    assert samples[key].shape == (2, 3, 32, 32)
    assert samples[key][0].mean() < samples[key][1].mean()
    with pytest.raises(ValueError, match="sample_frames"):
        read_local_observations(SimpleNamespace(service_fps=30, sample_frames=[99]), tmp_path)


def test_cached_scalars_keep_rounding_and_support_training_after_inference():
    import math

    from lerobot.policies.pi05.native_alignment.constants import scalar

    scalar.cache_clear()
    for dtype in (torch.float32, torch.bfloat16):
        with torch.inference_mode():
            value = scalar(math.sqrt(72), dtype, torch.device("cpu"))
        expected = torch.tensor(math.sqrt(72), dtype=dtype)
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
        assert not value.is_inference()
        x = torch.ones(2, dtype=dtype, requires_grad=True)
        (x * scalar(math.sqrt(72), dtype, x.device)).sum().backward()
        torch.testing.assert_close(x.grad, expected.expand(2), rtol=0, atol=0)
    scalar.cache_clear()


def test_shadow_expired_results_never_schedule_commands(tmp_path, monkeypatch):
    import time

    from linker_lerobot.recording.policy import TestPredictor

    original = TestPredictor.__call__

    def delayed(self, snapshot):
        time.sleep(0.22)
        return original(self, snapshot)

    monkeypatch.setattr(TestPredictor, "__call__", delayed)
    cfg = shadow_config(tmp_path)
    cfg["duration_s"] = 0.6
    with pytest.raises(RuntimeError, match="Acceptance failed"):
        execute("shadow", cfg)
    report = json.loads(next((tmp_path / "runs").glob("*/report.json")).read_text())
    assert not report["success"] and not report["ready_for_control"]
    assert report["shadow_scheduled"] == 0
    assert report["policy_runtime"]["submitted"] == 0
    assert report["policy_runtime"]["expired"] > 0


def test_inference_weight_cache_expires_between_chunks_and_never_caches_training():
    from lerobot.policies.pi05.native_alignment.base import linear_dot_in_dtype
    from lerobot.policies.pi05.native_alignment.inference_cache import active, inference_cache

    module = torch.nn.Linear(4, 3, bias=False)
    x = torch.arange(8).reshape(2, 4).float()
    with torch.no_grad():
        with inference_cache(enabled=True):
            assert active()
            before = linear_dot_in_dtype(module, x, torch.bfloat16)
            torch.testing.assert_close(before, linear_dot_in_dtype(module, x, torch.bfloat16), rtol=0, atol=0)
        assert not active()
        module.weight.add_(1)
        expected = linear_dot_in_dtype(module, x, torch.bfloat16)
        with inference_cache(enabled=True):
            actual = linear_dot_in_dtype(module, x, torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not torch.equal(actual, before)
    with inference_cache(enabled=True):
        assert not active()
        linear_dot_in_dtype(module, x, torch.bfloat16).float().sum().backward()
        assert module.weight.grad is not None
    with pytest.raises(RuntimeError, match="cancelled"), torch.no_grad(), inference_cache(enabled=True):
        assert active()
        raise RuntimeError("cancelled")
    assert not active()


def test_camera_snapshot_preserves_actual_serials_and_raw_rgb_mode(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "prepare_policy_station", ROOT / "scripts/prepare_policy_station.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from linker_lerobot.cameras.decxin import load_profile
    from linker_lerobot.decxin_profile import bind_profile
    from tests.fixtures.decxin import site_profile

    (tmp_path / "station.json").write_text(json.dumps({"format": 1, "ros_domain": 37}))
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration/C0.00.OLD.yaml").write_text("historical station calibration")
    snapshot = {
        "profile": bind_profile(site_profile()),
        "driver_parameters": {role: {"stereo_calibration_file": ""} for role in ("head", "left", "right")},
    }
    preset = {"robot": {"cameras": {"head_left": {}, "right_left": {}}}}
    module.apply_camera_snapshot(tmp_path, preset, snapshot)
    profile = load_profile(tmp_path / "camera_profile.json")
    assert [c["serial"] for c in profile["cameras"]] == ["C0.00.TESTHEAD", "60.00.TESTRIGHT"]
    station_config = json.loads((tmp_path / "station.json").read_text())
    assert station_config["camera_calibration_dir"] is None
    assert len(snapshot["profile"]["cameras"]) == 3


def test_policy_station_selects_training_camera_from_legacy_site(tmp_path):
    from scripts.prepare_policy_station import prepare_station
    from tests.fixtures.decxin import site_profile

    source = tmp_path / "capture"
    source.mkdir()
    (source / "station.json").write_text(json.dumps({"format": 1, "camera_calibration_dir": None}))
    (source / "arm.json").write_text("{}")
    (source / "camera_profile.json").write_text(json.dumps(site_profile()))
    output = tmp_path / "policy"
    preset = {"name": "capture", "robot": {"cameras": {"head_left": {}, "right_left": {}}}}
    prepare_station(source, output, preset, {"fps": 30, "features": {"observation.images.right_left": {}}})
    camera = json.loads((output / "camera_profile.json").read_text())["cameras"]
    assert [c["serial"] for c in camera] == ["60.00.TESTRIGHT"]
    assert json.loads((source / "camera_profile.json").read_text()) == site_profile()


def test_snapshot_rejects_calibration_changed_since_capture(tmp_path):
    from scripts.prepare_policy_station import apply_camera_snapshot
    from tests.fixtures.decxin import site_profile

    path = tmp_path / "C0.00.TESTHEAD.yaml"
    path.write_text("changed")
    snapshot = {
        "profile": site_profile(),
        "driver_parameters": {"head": {"stereo_calibration_file": str(path)}},
        "calibration_sha256": {"head": "0" * 64},
    }
    with pytest.raises(ValueError, match="calibration changed"):
        apply_camera_snapshot(tmp_path, {"robot": {"cameras": {"head_left": {}}}}, snapshot)
    assert not (tmp_path / "camera_profile.json").exists()


def test_operator_interrupt_preserves_partial_latency_report(tmp_path, monkeypatch):
    import threading
    import time

    from linker_lerobot.recording.policy import PolicyRuntime

    original_init, original_sleep = PolicyRuntime.__init__, time.sleep
    workers = []

    def remember(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        workers.append(self)

    def interrupt_after_first_result(seconds):
        if (
            threading.current_thread() is threading.main_thread()
            and workers
            and workers[0].stats["completed"]
        ):
            raise KeyboardInterrupt
        original_sleep(seconds)

    monkeypatch.setattr(PolicyRuntime, "__init__", remember)
    monkeypatch.setattr(time, "sleep", interrupt_after_first_result)
    with pytest.raises(KeyboardInterrupt):
        execute("shadow", shadow_config(tmp_path))
    report = json.loads(next((tmp_path / "runs").glob("*/report.json")).read_text())
    assert report["error"].startswith("KeyboardInterrupt")
    assert report["policy_runtime"]["completed"] >= 1
    assert report["policy_runtime"]["latency_ms"]["inference_ms"]["count"] >= 1
    assert not workers[0]._thread.is_alive()


def rtc_shadow_config(tmp_path, monkeypatch, *, conditioned=True):
    from lerobot.policies.rtc.protocol import RTCResult
    from linker_lerobot.recording import Session
    from linker_lerobot.recording.rtc import Prediction
    from linker_lerobot.scripts import policy_session

    def forbidden(*args, **kwargs):
        raise AssertionError("RTC shadow attempted a command")

    cfg = shadow_config(tmp_path)
    preset = policy_session.capture_preset(cfg)
    robot = LinkerArmHandRobot(policy_session.robot_config(preset))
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
    cfg["duration_s"] = 0.7
    cfg["policy"].update(
        backend="rpc",
        rtc=True,
        rtc_mode="trained",
        rtc_prefix_mode="model_plan",
        checkpoint="stand-in",
        dataset_info=str(info),
        chunk_steps=50,
        max_observation_age_s=1,
    )

    class Predictor:
        rtc_training_max_delay = 20

        def __init__(self, cfg, contract, robot):
            self.dim = len(contract.action_names)
            self.mode = cfg.rtc_mode

        def reset(self):
            pass

        def __call__(self, snap):
            req = snap["_rtc_context"]
            applied = conditioned and req.parent_id is not None
            reason = self.mode if applied else req.reason if conditioned else "unconditioned_fixture"
            return Prediction(
                np.zeros((50, self.dim)),
                RTCResult(req, applied, reason, 20 if applied else 0, mode=self.mode),
            )

        def close(self):
            pass

    monkeypatch.setattr("linker_lerobot.recording.policy.RpcPredictor", Predictor)
    monkeypatch.setattr("linker_lerobot.policy_preflight.checkpoint_preflight", lambda *a: None)
    monkeypatch.setattr(LinkerArmHandRobot, "send_action", forbidden)
    monkeypatch.setattr(Session, "submit_policy_action", forbidden)
    return cfg


def test_rtc_shadow_uses_control_cadence_receipts_without_submitting_or_sending(tmp_path, monkeypatch):
    out = execute("shadow", rtc_shadow_config(tmp_path, monkeypatch))
    report = json.loads((out / "report.json").read_text())
    assert report["success"] and report["ready_for_control"] and report["last_action"] == {}
    runtime = report["policy_runtime"]
    assert runtime["submitted"] == 0 and runtime["rtc"]["effective"]
    assert runtime["rtc"]["simulated_receipts"] == report["sensor_samples"]
    assert runtime["rtc"]["observation_to_first_dispatch_ms"]["count"] >= 2


def test_shadow_without_installed_rtc_fails_readiness_and_keeps_evidence(tmp_path, monkeypatch):
    cfg = rtc_shadow_config(tmp_path, monkeypatch, conditioned=False)
    with pytest.raises(RuntimeError):
        execute("shadow", cfg)
    report = json.loads(next((tmp_path / "runs").glob("*/report.json")).read_text())
    assert not report["success"] and not report["ready_for_control"]
    assert any("RTC is not effective" in reason for reason in report["readiness_errors"])
    assert report["error"].startswith("RuntimeError:")
    assert report["shadow_scheduled"] > 0 and report["sensor_samples"] > 0
    assert report["sensor_failures"] == 0 and report["last_action"] == {}
    runtime = report["policy_runtime"]
    assert runtime["completed"] > 0 and runtime["submitted"] == 0
    assert runtime["failures"] == 0 and runtime["invalid_observations"] == 0
    assert runtime["rtc"]["sampling_mode"] == "trained"
    assert not runtime["rtc"]["effective"]
    assert runtime["rtc"]["model_guided_installed"] == 0
    assert runtime["rtc"]["unguided_installed"] > 0


@pytest.mark.parametrize("metric", ["sensor_to_result_ms", "observation_to_result_ms"])
def test_shadow_latency_readiness_gate_rejects_boundary_without_commanding(tmp_path, monkeypatch, metric):
    from linker_lerobot.recording import Session
    from linker_lerobot.recording.policy import PolicyRuntime

    def forbidden(*args, **kwargs):
        raise AssertionError("Latency-gated shadow attempted a command")

    cfg = shadow_config(tmp_path)
    bound_ms = (
        cfg["policy"]["max_observation_age_s"] * 1000
        if metric == "sensor_to_result_ms"
        else cfg["policy"]["chunk_steps"] / 30 * 1000
    )
    original_report = PolicyRuntime.report

    def report_at_limit(self):
        report = original_report(self)
        # Isolate the acceptance comparison from scheduler timing. Predictions
        # still complete and schedule through the ordinary read-only runtime.
        report["latency_ms"].setdefault(metric, {})["p95"] = bound_ms
        return report

    monkeypatch.setattr(PolicyRuntime, "report", report_at_limit)
    monkeypatch.setattr(LinkerArmHandRobot, "send_action", forbidden)
    monkeypatch.setattr(Session, "submit_policy_action", forbidden)
    with pytest.raises(RuntimeError):
        execute("shadow", cfg)
    report = json.loads(next((tmp_path / "runs").glob("*/report.json")).read_text())
    assert not report["success"] and not report["ready_for_control"]
    label = "Sensor-to-result" if metric == "sensor_to_result_ms" else "Observation-to-result"
    assert any(label in reason for reason in report["readiness_errors"])
    assert report["error"].startswith("RuntimeError:")
    assert report["shadow_scheduled"] > 0 and report["sensor_failures"] == 0
    assert report["last_action"] == {}
    runtime = report["policy_runtime"]
    assert runtime["completed"] > 0 and runtime["submitted"] == 0
    assert runtime["failures"] == 0 and runtime["invalid_observations"] == 0
    assert runtime["latency_ms"][metric]["p95"] == bound_ms


def test_policy_station_can_keep_fixed_capture_data_separate(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "prepare_policy_station", ROOT / "scripts/prepare_policy_station.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "capture-station"
    source.mkdir()
    (source / "poses").mkdir()
    original = {"format": 1, "data_root": str(tmp_path / "capture-data"), "fixed_preset": True}
    (source / "station.json").write_text(json.dumps(original))
    (source / "arm.json").write_text(json.dumps({"arms": {}, "pico_servo": {"enabled": True}}))
    preset = {"name": "capture", "robot": {"side": "right", "cameras": {"head": {}}}}
    output = tmp_path / "policy-station"
    data_root = tmp_path / "policy-data"
    module.prepare_station(
        source,
        output,
        preset,
        {"fps": 30, "features": {"observation.images.head": {}}},
        data_root=data_root,
    )
    assert json.loads((source / "station.json").read_text()) == original
    actual = json.loads((output / "station.json").read_text())
    assert actual["data_root"] == str(data_root.resolve())
    assert actual["fixed_preset"] is True
    assert "pico_servo" not in json.loads((output / "arm.json").read_text())
    import hashlib

    manifest = json.loads((output / "assets.sha256.json").read_text())
    assert manifest["station.json"] == hashlib.sha256((output / "station.json").read_bytes()).hexdigest()
