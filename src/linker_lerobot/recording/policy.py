"""Optional policy input, inference and chunk scheduling for the Session command writer.

Only this module owns model inference. It never writes hardware. The control thread
consumes a due action using its ORIGINAL observation id and monotonic deadline.
"""

from __future__ import annotations

import copy
import ipaddress
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from linker_lerobot import diagnostics as diag
from linker_lerobot.recording.execution import ExecutionConfig


def _is_loopback_address(address: str) -> bool:
    parsed = urlsplit(address if "://" in address else f"//{address}")
    host = parsed.hostname
    if not host:
        return False
    if host in {"localhost", "::1"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass
class PolicyConfig:
    backend: str = "test"
    checkpoint: str | None = None
    dataset_info: str | None = None
    task: str = ""
    device: str = "cuda"
    dtype: str = "bfloat16"
    tokenizer: str | None = None
    server_address: str = "127.0.0.1:8081"
    request_timeout_s: float = 10.0
    max_observation_age_s: float = 0.2
    max_sensor_skew_s: float = 0.1
    chunk_steps: int = 5
    refresh_steps: int = 2
    image_map: dict[str, str] = field(default_factory=dict)
    image_resize_mode: str = "resize"
    rtc: bool = False
    rtc_mode: str = "guided"
    rtc_horizon: int = 20
    rtc_guidance_weight: float = 1.0
    rtc_prefix_schedule: str = "EXP"
    rtc_prefix_mode: str = "strict"
    rtc_delay_margin_steps: int = 1

    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    def __post_init__(self):
        if isinstance(self.execution, dict):
            self.execution = ExecutionConfig(**self.execution)

    def rtc_options(self):
        from lerobot.policies.rtc.protocol import RTCOptions

        return RTCOptions(
            self.rtc_horizon, self.rtc_guidance_weight, self.rtc_prefix_schedule, mode=self.rtc_mode
        )

    def validate(self):
        self.execution.validate()
        if type(self.rtc) is not bool:
            raise ValueError("rtc must be a boolean")
        if self.rtc_mode not in {"guided", "trained"}:
            raise ValueError("rtc_mode must be guided or trained")
        if self.rtc_prefix_mode not in {"strict", "model_plan"}:
            raise ValueError("rtc_prefix_mode must be strict or model_plan")
        if self.rtc:
            if self.execution.mode != "legacy" and self.rtc_prefix_mode != "model_plan":
                raise ValueError("time-aligned/cubic RTC requires model_plan prefix mode")
            if self.backend != "rpc":
                raise ValueError("RTC is supported only by the pi05 RPC deployment backend")
            self.rtc_options().validate(self.chunk_steps)
            if type(self.rtc_delay_margin_steps) is not int or self.rtc_delay_margin_steps < 0:
                raise ValueError("RTC delay margin must be a nonnegative integer")
        if self.image_resize_mode not in {"resize", "letterbox"}:
            raise ValueError("image_resize_mode must be resize or letterbox")
        if self.image_resize_mode == "letterbox" and not self.dataset_info:
            raise ValueError("letterbox requires the training dataset_info")
        if self.backend not in {"test", "native", "rpc"}:
            raise ValueError("policy.backend must be test, native or rpc")
        if (
            self.backend == "rpc"
            and not _is_loopback_address(self.server_address)
            and os.environ.get("LINKER_ALLOW_REMOTE_POLICY") != "1"
        ):
            raise ValueError(
                "policy.server_address must be loopback; set LINKER_ALLOW_REMOTE_POLICY=1 "
                "to allow a remote policy server"
            )
        for key in ("request_timeout_s", "max_observation_age_s", "max_sensor_skew_s"):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be finite and positive")
        if any(type(v) is not int or v < 1 for v in (self.chunk_steps, self.refresh_steps)):
            raise ValueError("chunk_steps and refresh_steps must be positive integers")
        if self.refresh_steps > self.chunk_steps:
            raise ValueError("refresh_steps cannot exceed chunk_steps")
        if not self.task.strip():
            raise ValueError("policy.task must describe the task used during training")
        if self.backend != "test" and (not self.checkpoint or not self.dataset_info):
            raise ValueError("A trained checkpoint and its training dataset meta/info.json are required")
        if self.dtype not in {"float32", "bfloat16"}:
            raise ValueError("policy.dtype must be float32 or bfloat16")


@dataclass
class PolicyContract:
    state_names: list[str]
    action_names: list[str]
    images: dict[str, str]
    fps: float
    image_shapes: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    hardware_contract: dict | None = None

    def __post_init__(self):
        # Runtime buffers are not schema fields: asdict(contract) is persisted in
        # Session status and reports and must never copy/serialize camera frames.
        self._image_cache: dict = {}

    @classmethod
    def from_dataset(cls, cfg, fps):
        """Validate recorded schemas without constructing the capture hardware.

        The model validates training metadata/checkpoint compatibility. The capture
        client still calls build() to verify the actual robot before any execution.
        """
        if cfg.execution.mode != "legacy" and abs(fps - 30) > 1e-9:
            raise ValueError("time-aligned/cubic execution currently requires 30 Hz")
        if not isinstance(fps, (float, int)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Policy FPS must be finite and positive")
        from linker_lerobot.hardware_contract import load_dataset_contract

        contract = load_dataset_contract(Path(cfg.dataset_info).parent.parent) if cfg.dataset_info else None
        if contract is not None and contract["semantics"].get("execution") is not None:
            raise ValueError("Position policy inference cannot execute a joint impedance training contract")
        if cfg.dataset_info:
            info = json.loads(Path(cfg.dataset_info).read_text())
            features = info["features"]
            state = features["observation.state"]["names"]
            action = features["action"]["names"]
            if not isinstance(state, list) or not isinstance(action, list):
                raise ValueError("Training dataset must provide ordered state and action feature names")
            if features["observation.state"]["shape"] != [len(state)] or features["action"]["shape"] != [
                len(action)
            ]:
                raise ValueError("Dataset feature names and dimensions disagree")
            if info["fps"] != fps:
                raise ValueError("Session FPS must match the training dataset FPS")
            images = {
                key: cfg.image_map.get(key, key.removeprefix("observation.images."))
                for key in features
                if key.startswith("observation.images.")
            }
        else:
            raise ValueError("Model preparation requires the training dataset_info")
        for label, names in (("state", state), ("action", action)):
            if (
                not isinstance(names, list)
                or not names
                or any(not isinstance(n, str) for n in names)
                or len(names) != len(set(names))
            ):
                raise ValueError(f"Ordered, unique {label} feature names are required")
        if not images:
            raise ValueError("Training cameras are required")
        if set(cfg.image_map) - images.keys():
            raise ValueError("image_map contains keys absent from the training dataset")
        shapes = {}
        if cfg.image_resize_mode == "letterbox" or contract is not None:
            for key in images:
                shape = tuple(features[key]["shape"])
                if (
                    len(shape) != 3
                    or shape[2] != 3
                    or min(shape) <= 0
                    or (contract is None and shape[0] != shape[1])
                ):
                    raise ValueError(
                        "letterbox requires square HWC RGB training images, or an explicit bound transform chain"
                    )
                shapes[key] = shape
        view_path = Path(cfg.dataset_info).parent / "linker/training_view.json" if cfg.dataset_info else None
        if view_path and view_path.exists():
            view = json.loads(view_path.read_text())
            if view.get("schema") == "linker_bc_training_v1":
                if cfg.image_resize_mode != "letterbox":
                    raise ValueError("Collection training images require image_resize_mode=letterbox")
                if (
                    view.get("state") != "joint_positions"
                    or view.get("action") != "absolute_joint_targets_rad"
                ):
                    raise ValueError("Unsupported training state/action semantics")
                if any(shape[0] != view.get("image_size") for shape in shapes.values()):
                    raise ValueError("Training view image size differs from dataset metadata")
        if contract is not None:
            preprocessing = contract["semantics"].get("preprocessing", {})
            if preprocessing.get("image_resize_mode", cfg.image_resize_mode) != cfg.image_resize_mode:
                raise ValueError("Training image preprocessing differs from policy configuration")
            from linker_lerobot.cameras.preprocessing import image_pipeline

            image_pipeline(contract["semantics"])
        result = cls(list(state), list(action), images, fps, shapes, contract)
        if contract is not None:
            result._image_pipeline = image_pipeline(contract["semantics"])
        return result

    @classmethod
    def build(cls, cfg, robot, fps):
        if any(
            getattr(robot.config.arm_for(side), "control_mode", "position") != "position"
            for side in getattr(robot, "sides", ())
        ):
            raise ValueError(
                "Policy inference supports position control only; impedance requires a validated executor"
            )
        external = any(
            getattr(robot.config.arm_for(side), "driver_kind", None) == "external"
            and getattr(robot.config.arm_for(side), "type", None) == "ros2_joint_trajectory"
            for side in getattr(robot, "sides", ())
        )
        if external and (cfg.execution.mode != "legacy" or cfg.execution.smoothing_enabled):
            raise ValueError("External JTC requires legacy execution and its own validated rate envelope")
        if cfg.dataset_info:
            result = cls.from_dataset(cfg, fps)
        else:
            if not isinstance(fps, (float, int)) or not math.isfinite(fps) or fps <= 0:
                raise ValueError("Policy FPS must be finite and positive")
            if cfg.execution.mode != "legacy" and abs(fps - 30) > 1e-9:
                raise ValueError("time-aligned/cubic execution currently requires 30 Hz")
            names = list(robot.action_features)
            if not names or any(not isinstance(n, str) for n in names) or len(names) != len(set(names)):
                raise ValueError("Ordered, unique state and action feature names are required")
            if cfg.image_resize_mode == "letterbox":
                raise ValueError("letterbox requires training dataset_info")
            result = cls(names, list(names), {f"observation.images.{key}": key for key in robot.cameras}, fps)
            if set(cfg.image_map) - result.images.keys():
                raise ValueError("image_map contains keys absent from the training dataset")
        if set(result.state_names) - robot.observation_features.keys():
            raise ValueError("Training state fields do not exist on the capture robot")
        if set(result.action_names) != set(robot.action_features):
            raise ValueError(
                "Training actions must be the capture robot's complete absolute joint targets in radians"
            )
        if not result.images or set(result.images.values()) - robot.cameras.keys():
            raise ValueError("Training cameras must exist in the saved capture preset")
        from linker_lerobot.hardware_contract import assert_matching, build_contract, hardware_from_robot

        contract = result.hardware_contract
        if external and cfg.backend != "test" and contract is None:
            raise ValueError("External hardware deployment requires a verified training hardware contract")
        if contract is not None:
            if contract["semantics"].get("execution") is not None:
                raise ValueError(
                    "Position policy inference cannot execute a joint impedance training contract"
                )
            info = json.loads(Path(cfg.dataset_info).read_text())
            current = build_contract(
                info, hardware_from_robot(robot), preprocessing=contract["semantics"].get("preprocessing")
            )
            assert_matching(contract, current)
        return result

    def validate_checkpoint(self, config, cfg):
        from linker_lerobot.hardware_contract import assert_matching, load_checkpoint_contract

        checkpoint_contract = load_checkpoint_contract(cfg.checkpoint) if cfg.checkpoint else None
        if checkpoint_contract is not None and checkpoint_contract["semantics"].get("execution") is not None:
            raise ValueError("Position policy inference cannot execute a joint impedance checkpoint")
        if self.hardware_contract is not None or checkpoint_contract is not None:
            if self.hardware_contract is None or checkpoint_contract is None:
                raise ValueError("Hardware-bound deployment requires both dataset and checkpoint contracts")
            assert_matching(checkpoint_contract, self.hardware_contract, statistics=True)

        if config.input_features["observation.state"].shape != (len(self.state_names),):
            raise ValueError("Checkpoint state dimension differs from training schema")
        if config.output_features["action"].shape != (len(self.action_names),):
            raise ValueError("Checkpoint action dimension differs from capture joint schema")
        if {
            key for key in config.image_features if not key.startswith("observation.images.empty_camera_")
        } != set(self.images):
            raise ValueError("Checkpoint camera keys differ from training schema")
        for key, (height, width, channels) in self.image_shapes.items():
            if tuple(config.image_features[key].shape) != (channels, height, width):
                raise ValueError("Checkpoint image size differs from training geometry")
        if cfg.rtc and cfg.rtc_mode == "trained" and getattr(config, "rtc_training_max_delay", 0) <= 0:
            raise ValueError("Trained RTC requires a checkpoint with rtc_training_max_delay > 0")
        if cfg.chunk_steps > config.chunk_size:
            raise ValueError("chunk_steps exceeds checkpoint chunk_size")

    def features(self, robot):
        return {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(self.state_names),),
                "names": self.state_names,
            },
            **{
                key: {
                    "dtype": "image",
                    "shape": self.image_shapes.get(key, robot.observation_features[camera]),
                    "names": ["height", "width", "channels"],
                }
                for key, camera in self.images.items()
            },
        }

    def snapshot(
        self,
        session_id,
        observation_id,
        observed_ns,
        obs,
        samples,
        validity,
        cfg,
        *,
        prepare_images=True,
        control_tick_ns=None,
    ):
        """Freeze sensor data, keeping its read clock separate from the RTC action grid."""
        started = time.monotonic_ns()
        if control_tick_ns is not None and (
            type(control_tick_ns) is not int or not 0 <= control_tick_ns <= observed_ns
        ):
            raise ValueError("Policy control tick must precede the completed observation")
        origin_ns = observed_ns if control_tick_ns is None else control_tick_ns
        if any(not validity.get(name, False) for name in self.state_names):
            raise ValueError("Policy state contains unavailable sensor fields")
        state = np.asarray([obs[name] for name in self.state_names], dtype=np.float32)
        if not np.isfinite(state).all():
            raise ValueError("Policy state is not finite")
        groups = {name.split(".")[0] for name in self.state_names if "." in name}
        groups |= {name.split("_ee_")[0] + "_arm" for name in self.state_names if "_ee_" in name}
        stamps = {}
        for name in groups | set(self.images.values()):
            meta = samples.get(name, {})
            stamp = meta.get("receive_monotonic_ns")
            if stamp is None and "age_s" in meta:
                stamp = observed_ns - int(meta["age_s"] * 1e9)
            if stamp is None or meta.get("timestamp_regressed"):
                raise ValueError(f"Missing or regressed sample timestamp: {name}")
            age = (observed_ns - stamp) / 1e9
            if not 0 <= age <= cfg.max_observation_age_s:
                raise ValueError(f"Stale policy sensor: {name}")
            stamps[name] = stamp
        oldest, newest = min(stamps, key=stamps.get), max(stamps, key=stamps.get)
        if (stamps[newest] - stamps[oldest]) / 1e9 > cfg.max_sensor_skew_s:
            oldest_meta = samples.get(oldest, {})
            source_ns, receive_ns = oldest_meta.get("source_stamp_ns"), oldest_meta.get("receive_time_ns")
            # Header-to-receive latency separates a late publisher from late delivery.
            lag = (
                f", header->receive {(receive_ns - source_ns) / 1e6:.1f} ms"
                if source_ns and receive_ns
                else ""
            )
            raise ValueError(
                "Policy camera/state receive-time skew exceeds configured bound: "
                f"{oldest} is {(stamps[newest] - stamps[oldest]) / 1e6:.1f} ms older than {newest}"
                f"{lag}"
            )
        raw = {name: float(value) for name, value in zip(self.state_names, state, strict=True)}
        for key, camera in self.images.items():
            pixels = obs[camera]
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
                raise ValueError(f"{camera} must provide RGB HWC uint8")
            if prepare_images:
                pixels = self._prepare_image(key, pixels, samples.get(camera, {}), cfg)
            elif pixels.flags.writeable or not pixels.flags.owndata:
                # ROS decoded frames own immutable storage and can be borrowed. Other
                # backends (including read-only views of writable storage) need a copy.
                pixels = pixels.copy()
                pixels.setflags(write=False)
            raw[key.removeprefix("observation.images.")] = pixels
        raw["task"] = cfg.task
        return {
            "session_id": session_id,
            "observation_id": observation_id,
            "monotonic_ns": origin_ns,
            "sampled_monotonic_ns": observed_ns,
            "oldest_sensor_monotonic_ns": stamps[oldest],
            # Never extend a sensor's lifetime or the action grid's age budget.
            "valid_until_ns": min(min(stamps.values()), origin_ns) + int(cfg.max_observation_age_s * 1e9),
            "raw": raw,
            "samples": copy.deepcopy(samples),
            "_images_pending": not prepare_images,
            "snapshot_ms": (time.monotonic_ns() - started) / 1e6,
        }

    def _prepare_image(self, key, pixels, sample, cfg):
        if self.hardware_contract is not None:
            from linker_lerobot.cameras.preprocessing import image_pipeline, replay_image_pipeline

            plans = getattr(self, "_image_pipeline", None)
            if plans is None:
                plans = self._image_pipeline = image_pipeline(self.hardware_contract["semantics"])
            identity = (
                sample.get("sample_id"),
                sample.get("receive_monotonic_ns"),
                self.hardware_contract["semantics_sha256"],
            )
            cached = self._image_cache.get(key)
            cacheable = pixels.flags.owndata and not pixels.flags.writeable
            if cacheable and cached is not None and cached[0] is pixels and cached[1] == identity:
                return cached[2]
            result = replay_image_pipeline(pixels, plans[key])
            result.setflags(write=False)
            if cacheable:
                self._image_cache[key] = (pixels, identity, result)
            return result
        if cfg.image_resize_mode != "letterbox":
            # Defer model-size resizing to the existing native/RPC adapter.
            if pixels.flags.owndata and not pixels.flags.writeable:
                return pixels
            result = pixels.copy()
        else:
            from linker_lerobot.cameras.preprocessing import letterbox_square

            size = self.image_shapes[key][0]
            identity = (sample.get("sample_id"), sample.get("receive_monotonic_ns"), size)
            cacheable = pixels.flags.owndata and not pixels.flags.writeable
            cached = self._image_cache.get(key)
            if cacheable and cached is not None and cached[0] is pixels and cached[1] == identity:
                return cached[2]
            result = letterbox_square(pixels, size)
            # Keep at most one source frame and prepared image per camera. Holding
            # the source reference also prevents Python object-id reuse cache hits.
            if cacheable:
                self._image_cache[key] = (pixels, identity, result)
        result.setflags(write=False)
        return result

    def prepare_snapshot(self, snapshot, cfg):
        """Prepare only the selected snapshot, preserving its original deadlines."""
        if not snapshot.get("_images_pending", False):
            return snapshot
        raw = snapshot["raw"].copy()
        for key, camera in self.images.items():
            raw_key = key.removeprefix("observation.images.")
            raw[raw_key] = self._prepare_image(key, raw[raw_key], snapshot["samples"].get(camera, {}), cfg)
        return {**snapshot, "raw": raw, "_images_pending": False}


class NativePredictor:
    def __init__(self, cfg, contract, robot):
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from linker_lerobot.policy_checkpoint import load_config, validate_normalizers

        config = load_config(cfg.checkpoint)
        contract.validate_checkpoint(config, cfg)
        config.device = cfg.device
        if hasattr(config, "dtype"):
            config.dtype = cfg.dtype
        if hasattr(config, "compile_model"):
            config.compile_model = False
        overrides = {"device_processor": {"device": cfg.device}}
        if cfg.tokenizer:
            overrides["tokenizer_processor"] = {"tokenizer_name": cfg.tokenizer}
        self.pre, self.post = make_pre_post_processors(
            config,
            pretrained_path=cfg.checkpoint,
            preprocessor_overrides=overrides,
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        validate_normalizers(config, self.pre, self.post)
        self.policy = get_policy_class(config.type).from_pretrained(
            cfg.checkpoint, config=config, local_files_only=True
        )
        self.policy.eval()
        self.features, self.config = contract.features(robot), config

    def reset(self):
        self.policy.reset()

    def __call__(self, snapshot):
        import torch

        from lerobot.async_inference.helpers import raw_observation_to_observation

        batch = raw_observation_to_observation(snapshot["raw"], self.features, self.config.image_features)
        with torch.inference_mode():
            actions = self.policy.predict_action_chunk(self.pre(batch)).squeeze(0)
            return self.post(actions).detach().float().cpu().numpy()

    def close(self):
        pass


class FatalPolicyError(RuntimeError):
    """A model resource fault that requires an operator restart, not automatic retry."""


class RpcPredictor:
    def __init__(self, cfg, contract, robot):

        import grpc

        from lerobot.async_inference.helpers import RemotePolicyConfig
        from lerobot.transport import services_pb2_grpc as rpc
        from lerobot.transport.utils import grpc_channel_options
        from linker_lerobot.policy_checkpoint import load_config

        model = load_config(cfg.checkpoint)
        contract.validate_checkpoint(model, cfg)
        self.channel = grpc.insecure_channel(cfg.server_address, grpc_channel_options())
        self.stub = rpc.AsyncInferenceStub(self.channel)
        self.timeout, self.fps, self.steps = cfg.request_timeout_s, contract.fps, cfg.chunk_steps
        self.rtc = cfg.rtc
        self.rtc_warmup_ms = 0.0
        self.rtc_training_max_delay = None
        self._checkpoint_rtc_training_max_delay = getattr(model, "rtc_training_max_delay", 0)
        self.setup = RemotePolicyConfig(
            model.type,
            cfg.checkpoint,
            contract.features(robot),
            cfg.chunk_steps,
            cfg.device,
            rtc_options=cfg.rtc_options() if cfg.rtc else None,
        )
        self.reset()

    def _rpc(self, call, *args, **kwargs):
        import grpc

        try:
            return call(*args, **kwargs)
        except grpc.RpcError as exc:
            if exc.code() == grpc.StatusCode.RESOURCE_EXHAUSTED:
                raise FatalPolicyError(exc.details()) from exc
            raise

    def reset(self):
        import pickle

        from lerobot.transport import services_pb2 as pb

        self.rtc_training_max_delay = None
        self._rpc(self.stub.Ready, pb.Empty(), timeout=self.timeout)
        if self.rtc:
            import uuid

            from lerobot.policies.rtc.protocol import RTC_PROTOCOL_VERSION

            self.setup.client_epoch = uuid.uuid4().hex
            _, call = self._rpc(
                self.stub.SendPolicyInstructions.with_call,
                pb.PolicySetup(data=pickle.dumps(self.setup)),
                timeout=self.timeout,
            )
            metadata = dict(call.trailing_metadata())
            if (
                metadata.get("rtc-protocol") != str(RTC_PROTOCOL_VERSION)
                or metadata.get("rtc-mode") != "on"
                or metadata.get("rtc-sampling-mode") != self.setup.rtc_options.mode
                or metadata.get("rtc-epoch") != self.setup.client_epoch
            ):
                raise ValueError("The model service did not negotiate RTC; restart the updated model service")
            self.rtc_warmup_ms = float(metadata.get("rtc-warmup-ms", "nan"))
            if not math.isfinite(self.rtc_warmup_ms) or self.rtc_warmup_ms < 0:
                raise ValueError("Invalid RTC warmup latency")
            if self.setup.rtc_options.mode == "trained":
                try:
                    training_max_delay = int(metadata.get("rtc-training-max-delay", ""))
                except (TypeError, ValueError):
                    raise ValueError("Missing or invalid RTC training max delay in model handshake") from None
                if training_max_delay <= 0 or training_max_delay != self._checkpoint_rtc_training_max_delay:
                    raise ValueError("RTC training max delay differs from the checkpoint")
                self.rtc_training_max_delay = training_max_delay
        else:
            self._rpc(
                self.stub.SendPolicyInstructions,
                pb.PolicySetup(data=pickle.dumps(self.setup)),
                timeout=self.timeout,
            )

    def __call__(self, snapshot):
        import pickle

        from lerobot.async_inference.helpers import TimedObservation
        from lerobot.transport import services_pb2 as pb
        from lerobot.transport.utils import send_bytes_in_chunks

        rtc_request = (
            replace(snapshot["_rtc_context"], client_epoch=self.setup.client_epoch) if self.rtc else None
        )
        trace = diag.identity(snapshot) if diag.enabled() else None
        observed = TimedObservation(
            time.time(),
            snapshot["observation_id"],
            snapshot["raw"],
            must_go=True,
            rtc_context=rtc_request,
            trace_context=trace,
        )
        serialize_start = time.monotonic_ns()
        encoded = pickle.dumps(observed)
        serialize_end = time.monotonic_ns()
        self._rpc(
            self.stub.SendObservations, send_bytes_in_chunks(encoded, pb.Observation), timeout=self.timeout
        )
        send_end = time.monotonic_ns()
        result = self._rpc(self.stub.GetActions, pb.Empty(), timeout=self.timeout)
        get_end = time.monotonic_ns()
        if not result.data:
            raise RuntimeError("Policy server returned no actions")
        chunk = pickle.loads(result.data)  # nosec - trusted LeRobot server protocol
        if len(chunk) != self.steps:
            raise ValueError("RPC action chunk length mismatch")
        for offset, action in enumerate(chunk):
            if (
                action.timestep != observed.timestep + offset
                or abs(action.timestamp - observed.timestamp - offset / self.fps) > 1e-5
            ):
                raise ValueError("RPC action timing differs from the original observation or configured FPS")
        actions = np.stack([item.action.detach().float().cpu().numpy() for item in chunk])
        if trace is not None:
            diag.emit(
                "rpc_client",
                trace=trace,
                request_bytes=len(encoded),
                response_bytes=len(result.data),
                timing_ms={
                    "serialize_ms": (serialize_end - serialize_start) / 1e6,
                    "send_observations_rpc_ms": (send_end - serialize_end) / 1e6,
                    "get_actions_rpc_ms": (get_end - send_end) / 1e6,
                    "deserialize_validate_ms": (time.monotonic_ns() - get_end) / 1e6,
                },
                serialize_start_ns=serialize_start,
                serialize_end_ns=serialize_end,
                send_end_ns=send_end,
                get_end_ns=get_end,
            )
        if self.rtc:
            from lerobot.policies.rtc.protocol import RTCResult
            from linker_lerobot.recording.rtc import Prediction

            info = getattr(chunk[0], "rtc_info", None)
            if not isinstance(info, RTCResult):
                raise ValueError("RTC response omitted protocol metadata")
            info.validate(rtc_request, self.steps, mode=self.setup.rtc_options.mode)
            if any(getattr(item, "rtc_info", None) != info for item in chunk):
                raise ValueError("Inconsistent RTC chunk metadata")
            return Prediction(actions, info)
        return actions

    def close(self):
        self.channel.close()


class TestPredictor:
    """Deterministic small motion, allowed exclusively on software backends."""

    def __init__(self, cfg, contract, robot):
        if any(
            robot.config.arm_for(s).type != "mock" or robot.config.hand_for(s).type not in {"mock", "none"}
            for s in robot.sides
        ):
            raise ValueError("Test policy cannot control real hardware")
        self.cfg, self.contract = cfg, contract

    def reset(self):
        pass

    def __call__(self, snapshot):
        q = np.asarray([snapshot["raw"][name] for name in self.contract.action_names])
        return np.stack([q + 0.002 * (i + 1) for i in range(self.cfg.chunk_steps)])

    def close(self):
        pass


class PolicyRuntime:
    """Single inference worker; bounded latest input/output, no hardware IO in worker."""

    def __init__(self, cfg, contract, predictor, max_age_s, *, start_worker=True):
        cfg.validate()
        if cfg.execution.mode != "legacy" and abs(contract.fps - 30) > 1e-9:
            raise ValueError("time-aligned/cubic execution currently requires 30 Hz")
        self.cfg, self.contract, self.predictor = cfg, contract, predictor
        self.max_age_ns = int(min(cfg.max_observation_age_s, max_age_s) * 1e9)
        self.period_ns = int(1e9 / contract.fps)
        self._condition = threading.Condition()
        self._stop = False
        self._pending = self._result = self._active = self._candidate = None
        self._generation = 0
        self._rtc = None
        if cfg.rtc:
            from linker_lerobot.recording.rtc import RTCController
            from linker_lerobot.rtc_budget import check_startup_budget

            self.rtc_startup_budget = check_startup_budget(
                asdict(cfg),
                contract.fps,
                getattr(predictor, "rtc_warmup_ms", 0),
                training_max_delay=getattr(predictor, "rtc_training_max_delay", None)
                if cfg.rtc_mode == "trained"
                else None,
            )
            self._rtc = RTCController(cfg, contract.fps, getattr(predictor, "rtc_warmup_ms", 0))
        self._paused = False
        self._last_requested = self._last_used = -1
        self._last_proposed = {}
        self._last_proposal = None
        self._shadow_targets = {}
        self._shadow_published = {}
        self._shadow_control_tick_ns = None
        self._last_started_ns = 0
        self.sequence = 0
        self.failed = False
        self.fatal_error = None
        self.stats = {
            "requests": 0,
            "started": 0,
            "pending_replaced": 0,
            "expired_inputs": 0,
            "completed": 0,
            "submitted": 0,
            "scheduled": 0,
            "installed": 0,
            "expired": 0,
            "expired_chunks": 0,
            "invalid_observations": 0,
            "invalidations": 0,
            "superseded": 0,
            "failures": 0,
            "skipped_steps": 0,
            "last_error": None,
            "inference_ms": 0.0,
        }
        self._timings = {
            name: deque(maxlen=10000)
            for name in (
                "snapshot_ms",
                "observation_to_enqueue_ms",
                "queue_wait_ms",
                "image_prepare_ms",
                "inference_ms",
                "worker_ms",
                "observation_to_result_ms",
                "sensor_to_result_ms",
                "action_age_ms",
                "shadow_poll_delay_ms",
                "capture_read_ms",
            )
        }
        self._timing_samples = deque(maxlen=1000)
        self.last_prediction = None
        self._thread = None
        if start_worker:
            self._thread = threading.Thread(target=self._run, name="linker-policy", daemon=True)
            self._thread.start()

    def invalidate(self):
        with self._condition:
            diag.emit("policy_invalidate", generation=self._generation, reason="reset_or_takeover")
            self.stats["invalidations"] += 1
            self._generation += 1
            self.last_prediction = None
            self._pending = self._result = self._active = self._candidate = None
            self._last_proposed.clear()
            self._last_proposal = None
            self._shadow_targets.clear()
            self._shadow_published.clear()
            self._shadow_control_tick_ns = None
            self._last_requested = -1
            self._last_started_ns = 0
            if self._rtc:
                self._rtc.invalidate("policy_reset", reset=True)
            self._condition.notify_all()

    def _input_is_current(self, current, snapshot):
        """Called under the condition before expensive preparation and inference."""
        if current != self._generation or self._paused or self._stop:
            diag.emit("input_dropped", trace=diag.identity(snapshot, current), reason="superseded_or_paused")
            self.stats["superseded"] += 1
            return False
        now = time.monotonic_ns()
        if not 0 <= now - snapshot["monotonic_ns"] <= self.max_age_ns or now > snapshot["valid_until_ns"]:
            diag.emit("input_dropped", trace=diag.identity(snapshot, current), reason="observation_expired")
            self.stats["expired_inputs"] += 1
            return False
        return True

    def _run(self):
        generation = -1
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stop or self._pending is not None)
                if self._stop:
                    return
                if self._rtc and not self._rtc.ready(time.monotonic_ns()):
                    self._condition.wait(timeout=self.period_ns / 1e9)
                    continue
                # Throttle inference starts, not publication of the latest input.
                # Keep replacing the single pending slot even while this wait runs.
                remaining_ns = self.cfg.refresh_steps * self.period_ns - (
                    time.monotonic_ns() - self._last_started_ns
                )
                if remaining_ns > 0:
                    self._condition.wait(timeout=remaining_ns / 1e9)
                    continue
                current, snapshot, queued_ns = self._pending
                snapshot = {**snapshot, "_generation": current}
                self._pending = None
                if not self._input_is_current(current, snapshot):
                    continue
            start = time.monotonic_ns()
            try:
                snapshot = self.contract.prepare_snapshot(snapshot, self.cfg)
                prepared = time.monotonic_ns()
                if diag.enabled():
                    diag.emit(
                        "inference_start",
                        trace=diag.identity(snapshot, current),
                        queued_ns=queued_ns,
                        worker_start_ns=start,
                        prepared_ns=prepared,
                        state={k: v for k, v in snapshot["raw"].items() if isinstance(v, (int, float, str))},
                        samples=snapshot["samples"],
                        policy_config=asdict(self.cfg),
                        action_names=self.contract.action_names,
                        fps=self.contract.fps,
                    )
                with self._condition:
                    # Takeover, expiry or shutdown may happen during image preparation.
                    if not self._input_is_current(current, snapshot):
                        continue
                    self._last_started_ns = prepared
                    self.stats["started"] += 1
                if generation != current:
                    self.predictor.reset()
                    generation = current
                if self._rtc:
                    with self._condition:
                        context = snapshot["_rtc_context"]
                        if context.parent_id is not None and context.continuity_epoch != self._rtc.epoch:
                            context = replace(
                                context,
                                parent_id=None,
                                parent_start=0,
                                continuity_epoch=self._rtc.epoch,
                                reason="history_changed",
                            )
                        snapshot = {**snapshot, "_rtc_context": context}
                predicted = self.predictor(snapshot)
                info = None
                if self._rtc:
                    from linker_lerobot.recording.rtc import Prediction

                    if not isinstance(predicted, Prediction):
                        raise ValueError("RTC predictor omitted result metadata")
                    info = predicted.rtc_info
                    snapshot = {**snapshot, "_rtc_info": info}
                    actions = np.asarray(predicted.actions)
                else:
                    actions = np.asarray(predicted)
                if (
                    actions.ndim != 2
                    or actions.shape[1] != len(self.contract.action_names)
                    or len(actions) < self.cfg.chunk_steps
                    or not np.isfinite(actions).all()
                ):
                    raise ValueError("Policy must return a finite [chunk, action_dim] array")
                actions = actions[: self.cfg.chunk_steps].copy()
                with self._condition:
                    self.stats["completed"] += 1
                    finished = time.monotonic_ns()
                    oldest_sensor_ns = snapshot.get(
                        "oldest_sensor_monotonic_ns",
                        snapshot["valid_until_ns"] - int(self.cfg.max_observation_age_s * 1e9),
                    )
                    timings = {
                        "snapshot_ms": snapshot.get("snapshot_ms", 0.0),
                        "observation_to_enqueue_ms": (queued_ns - snapshot["monotonic_ns"]) / 1e6,
                        "queue_wait_ms": (start - queued_ns) / 1e6,
                        "image_prepare_ms": (prepared - start) / 1e6,
                        "inference_ms": (finished - prepared) / 1e6,
                        "worker_ms": (finished - start) / 1e6,
                        "observation_to_result_ms": (finished - snapshot["monotonic_ns"]) / 1e6,
                        "sensor_to_result_ms": (finished - oldest_sensor_ns) / 1e6,
                    }
                    if diag.enabled():
                        diag.emit(
                            "prediction",
                            trace=diag.identity(snapshot, current),
                            timing_ms=timings,
                            finished_ns=finished,
                            actions=actions.tolist(),
                            rtc=asdict(info) if info is not None else None,
                            current_generation=self._generation,
                        )
                    self.stats["inference_ms"] = timings["inference_ms"]
                    for name, value in timings.items():
                        self._timings[name].append(value)
                    self._timing_samples.append({"observation_id": snapshot["observation_id"], **timings})
                    if (
                        current == self._generation
                        and not self._stop
                        and self._rtc
                        and not self._rtc.accept_result(snapshot, info, finished)
                    ):
                        self.stats["superseded"] += 1
                        continue
                    if current == self._generation and not self._stop:
                        self.last_prediction = {
                            "observation_id": snapshot["observation_id"],
                            "valid_until_ns": snapshot["valid_until_ns"],
                            "completed_monotonic_ns": finished,
                            "actions": actions.tolist(),
                            **({"rtc": asdict(info)} if info is not None else {}),
                        }
                    if current == self._generation and not self._stop:
                        self.failed = False
                        self._result = (snapshot, actions)
                    else:
                        self.stats["superseded"] += 1
            except Exception as exc:
                diag.emit(
                    "prediction_error",
                    trace=diag.identity(snapshot, current),
                    error=f"{type(exc).__name__}: {exc}",
                )
                with self._condition:
                    self.stats["failures"] += 1
                    self.stats["last_error"] = f"{type(exc).__name__}: {exc}"
                    fatal = isinstance(exc, FatalPolicyError)
                    if fatal:
                        self.fatal_error = self.stats["last_error"]
                        self._pending = None
                    if current == self._generation or fatal:
                        self.failed = True
                        self._active = self._result = self._candidate = None
                        if self._rtc:
                            self._rtc.invalidate("prediction_error", reset=True)

    def _enqueue(self, snapshot):
        if self.fatal_error is not None:
            return
        if snapshot is not None and snapshot["observation_id"] != self._last_requested:
            if self._pending is not None:
                self.stats["pending_replaced"] += 1
            if diag.enabled():
                diag.emit(
                    "observation_enqueue",
                    trace=diag.identity(snapshot, self._generation),
                    replaced_observation_id=self._pending[1]["observation_id"] if self._pending else None,
                    rtc_context=asdict(snapshot["_rtc_context"]) if "_rtc_context" in snapshot else None,
                )
            self._pending = (self._generation, snapshot, time.monotonic_ns())
            self._last_requested = snapshot["observation_id"]
            self.stats["requests"] += 1
            self._condition.notify()

    def dispatch_feedback(
        self, snapshot, sent, dispatch, groups, *, error=None, now_ns=None, session_id=None
    ):
        """Called only after real (or explicitly simulated shadow) dispatch.

        ``snapshot=None`` with ``session_id`` is a tick whose observation was
        rejected: its dispatch receipt still extends the RTC history (a missing
        receipt would reset it), but no new inference is requested from it.
        """
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        with self._condition:
            if self._paused or self._stop or (snapshot is None and session_id is None):
                return False
            receipt = snapshot if snapshot is not None else {"session_id": session_id}
            traces = [entry.get("policy_trace") for entry in dispatch.values()]
            trace = traces[0] if traces else None
            if (
                not error
                and trace
                and all(t == trace for t in traces)
                and all(entry.get("dispatched") for entry in dispatch.values())
                and self._candidate is not None
                and trace.get("block_id") == self._block_id(self._candidate[0])
                and trace.get("generation") == self._generation
            ):
                self._active, self._candidate = self._candidate, None
                self.stats["installed"] += 1
                diag.emit("block_installed", trace=trace)
            if self._rtc is None:
                return False
            if error:
                # Waiting is not evidence of a changed trajectory. A subsequent
                # skipped receipt (or an expired parent) still invalidates guidance.
                self._rtc.pending(error, now_ns)
            else:
                self._rtc.feedback(receipt, sent, dispatch, groups, self._generation, now_ns)
            clear_policy = False
            # Pending guided chunks from disrupted history must never enter the
            # SDK validation queue. Already dispatched plans retain normal guards.
            # Dropping a candidate only retires that candidate's lane: the lane
            # that was already scheduled for this slot is still the right action,
            # and cancelling the whole queue here cost the next control tick its
            # already-approved target (a visible one-tick hold every epoch reset).
            for name in ("_result", "_candidate"):
                value = getattr(self, name)
                if value is not None:
                    info = value[0].get("_rtc_info")
                    if (
                        info
                        and info.applied
                        and info.request.continuity_epoch != self._rtc.epoch
                        and info.request.block_id not in self._rtc.dispatched
                    ):
                        setattr(self, name, None)
                        self._rtc.awaiting = None
                        self._rtc.counts["discarded_stale_guidance"] += 1
            if snapshot is None:
                return clear_policy
            context = self._rtc.request(snapshot, self._generation, now_ns)
            if diag.enabled():
                diag.emit(
                    "rtc_feedback",
                    trace=diag.identity(snapshot, self._generation),
                    rtc_request=asdict(context),
                    clear_policy=clear_policy,
                    counts=dict(self._rtc.counts),
                    rtc_status=self._rtc.status(),
                    rtc_budget=dict(self._rtc.last_budget),
                    awaiting=self._rtc.awaiting,
                    continuity_epoch=self._rtc.epoch,
                    error=error,
                )
            self._enqueue({**snapshot, "_rtc_context": context})
            self._condition.notify_all()
            return clear_policy

    @staticmethod
    def _block_id(snapshot):
        return f"{snapshot['session_id']}:{snapshot.get('_generation', 0)}:{snapshot['observation_id']}"

    def _proposal(self, plan, now_ns):
        if plan is None:
            return None
        original, actions = plan
        age = now_ns - original["monotonic_ns"]
        index = (age + self.period_ns) // self.period_ns
        if age < 0 or age > self.max_age_ns or now_ns > original["valid_until_ns"] or index >= len(actions):
            return None
        action_time_ns = original["monotonic_ns"] + index * self.period_ns
        planned_ns = now_ns + self.period_ns
        if planned_ns >= original["valid_until_ns"]:
            return None
        action = dict(zip(self.contract.action_names, map(float, actions[index]), strict=True))
        trace = {
            **diag.identity(original),
            "block_id": self._block_id(original),
            "index": int(index),
            "action": action,
            "execution_version": 2,
            "period_ns": self.period_ns,
            "execution": asdict(self.cfg.execution),
            "action_time_ns": int(action_time_ns),
            "planned_ns": int(planned_ns),
            "dispatch_deadline_ns": int(min(planned_ns + self.period_ns, original["valid_until_ns"])),
            "validation_headroom_fraction": self.cfg.execution.validation_headroom_fraction,
        }
        if self.cfg.execution.mode != "legacy":
            from linker_lerobot.trajectory import MAIN_NS, sample_chunk

            sample_ns = planned_ns + (
                self.period_ns + MAIN_NS if self.cfg.execution.mode == "timed_cubic" else 0
            )
            try:
                values, velocity, lower, fraction = sample_chunk(
                    actions,
                    original["monotonic_ns"],
                    self.period_ns,
                    sample_ns,
                    original["valid_until_ns"],
                    self.contract.action_names,
                )
            except ValueError:
                return None
            trace["time_sample"] = {
                "sample_ns": sample_ns,
                "lower_index": lower,
                "fraction": fraction,
                "action": values,
                "velocity": velocity,
                "chunk_end_ns": original["monotonic_ns"] + len(actions) * self.period_ns,
            }
        return trace

    def shadow_step(self, snapshot, *, control_tick_ns, now_ns=None):
        """Plan on the capture control clock; check receipts at actual publication time.

        The reporting poll may find successive samples 30/35ms apart even when
        the capture loop is running at 30Hz. It must not shift planned slots by
        that polling jitter. Actual gaps and expired slots remain invalid.
        """
        if snapshot is None:
            return None
        current_ns = time.monotonic_ns() if now_ns is None else now_ns
        if type(control_tick_ns) is not int or control_tick_ns > current_ns:
            raise ValueError("Shadow control tick must be a monotonic timestamp no later than publication")
        if snapshot["monotonic_ns"] != control_tick_ns:
            raise ValueError("Shadow observation and dispatch must use the same control-cycle reference")
        with self._condition:
            if self._shadow_control_tick_ns is not None and control_tick_ns <= self._shadow_control_tick_ns:
                return None
            self._shadow_control_tick_ns = control_tick_ns
            self._timings["shadow_poll_delay_ms"].append((current_ns - control_tick_ns) / 1e6)
            self._timings["capture_read_ms"].append(
                (snapshot.get("sampled_monotonic_ns", control_tick_ns) - control_tick_ns) / 1e6
            )
        proposal = self.step(snapshot, now_ns=control_tick_ns)
        # If no explicit test clock was supplied, sample the real clock again
        # after planning rather than backdating a receipt to the capture tick.
        self.simulate_dispatch(snapshot, proposal, now_ns=now_ns)
        return proposal

    def simulate_dispatch(self, snapshot, proposal=None, *, now_ns=None):
        """Shadow-only timed publication, never a claim of hardware completion."""
        if snapshot is None:
            return
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        with self._condition:
            if self._rtc:
                self._rtc.counts["simulated_receipts"] += 1
            proposal = proposal or self._last_proposal
            choices = []
            if proposal:
                primary = dict(proposal["policy_trace"])
                fallback = primary.pop("fallback", None)
                choices = [primary] + ([fallback] if fallback else [])
            choices = [t for t in choices if t["index"] > self._shadow_published.get(t["block_id"], -1)]
            allowed = {t["block_id"] for t in choices}
            self._shadow_targets = {
                k: v
                for k, v in self._shadow_targets.items()
                if k in allowed and now_ns < v["dispatch_deadline_ns"]
            }
            for trace in choices:
                self._shadow_targets.setdefault(trace["block_id"], trace)
            selected = next(
                (
                    self._shadow_targets[t["block_id"]]
                    for t in choices
                    if self._shadow_targets[t["block_id"]]["planned_ns"]
                    <= now_ns
                    < self._shadow_targets[t["block_id"]]["dispatch_deadline_ns"]
                ),
                None,
            )
            if selected is None:
                self.dispatch_feedback(snapshot, {}, {}, {}, error="not_due", now_ns=now_ns)
                return
            self._shadow_targets.pop(selected["block_id"], None)
            self._shadow_published = {k: v for k, v in self._shadow_published.items() if k in allowed}
            self._shadow_published[selected["block_id"]] = selected["index"]
            from linker_lerobot.recording.arbitration import execution_group

            sent = selected["action"]
            groups = {execution_group(key): {"action_source": "policy"} for key in sent}
            dispatch = {g: {"policy_trace": selected, "dispatched": True, "clamped": []} for g in groups}
            self.dispatch_feedback(snapshot, sent, dispatch, groups, now_ns=now_ns)
            for trace in choices:
                if trace["block_id"] == selected["block_id"] and trace["index"] > selected["index"]:
                    self._shadow_targets[trace["block_id"]] = trace

    def step(self, snapshot, *, paused=False, now_ns=None):
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        with self._condition:
            if paused != self._paused:
                self.invalidate()
                self._paused = paused
            if paused or self._stop:
                return None
            if self._rtc is None:
                self._enqueue(snapshot)
            else:
                self._rtc.ready(now_ns)
            if self._result is not None:
                self._candidate, self._result = self._result, None
                self._last_used = -1
            for name in ("_candidate", "_active"):
                plan = getattr(self, name)
                if plan is not None and self._proposal(plan, now_ns) is None:
                    self.stats["expired"] += 1
                    self.stats["expired_chunks"] += 1
                    diag.emit("chunk_expired", trace=diag.identity(plan[0]))
                    setattr(self, name, None)
            trace = self._proposal(self._candidate or self._active, now_ns)
            if trace is None:
                return None
            key, index = trace["block_id"], trace["index"]
            previous = self._last_proposed.get(key, -1)
            if index <= previous:
                return None
            skipped = max(0, index - previous - 1)
            self.stats["skipped_steps"] += skipped
            self._last_proposed[key] = self._last_used = index
            while len(self._last_proposed) > 4:
                del self._last_proposed[next(iter(self._last_proposed))]
            if self._candidate is not None:
                fallback = self._proposal(self._active, now_ns)
                if fallback is not None:
                    trace["fallback"] = fallback
            self.sequence += 1
            self.stats["scheduled"] += 1
            age_ms = (now_ns - trace["observed_ns"]) / 1e6
            self._timings["action_age_ms"].append(age_ms)
            diag.emit(
                "action_scheduled",
                trace=trace,
                index=index,
                policy_sequence=self.sequence,
                action=trace["action"],
                age_ms=age_ms,
                skipped_steps=skipped,
            )
            self._last_proposal = {
                "session_id": trace["session_id"],
                "sequence": self.sequence,
                "observation_id": trace["observation_id"],
                "valid_until_ns": trace["valid_until_ns"],
                "action": trace["action"],
                "policy_trace": trace,
            }
            return self._last_proposal

    _WINDOW_STATS = (
        "completed",
        "expired_chunks",
        "expired_inputs",
        "superseded",
        "failures",
        "invalid_observations",
        "invalidations",
    )
    _WINDOW_TIMINGS = ("observation_to_result_ms", "inference_ms", "image_prepare_ms", "queue_wait_ms")

    def take_window(self):
        """Inference counts and slowest timings since the previous call (per-second diagnostics)."""
        with self._condition:
            previous = getattr(self, "_window_counts", None) or dict.fromkeys(self._WINDOW_STATS, 0)
            current = {key: self.stats[key] for key in self._WINDOW_STATS}
            # RTC drops a queued chunk when one missed slot changes the continuity epoch.
            rtc = getattr(self, "_rtc", None)
            current["discarded_stale_guidance"] = rtc.counts.get("discarded_stale_guidance", 0) if rtc else 0
            previous.setdefault("discarded_stale_guidance", 0)
            self._window_counts = current
            new = min(current["completed"] - previous["completed"], len(self._timing_samples))
            samples = list(self._timing_samples)[len(self._timing_samples) - new :] if new > 0 else []
            return {
                **{key: current[key] - previous[key] for key in current},
                **{
                    f"{key}_max": round(max(s[key] for s in samples), 1) if samples else None
                    for key in self._WINDOW_TIMINGS
                },
            }

    def report(self):
        with self._condition:
            return {
                **self.stats,
                "fatal_error": self.fatal_error,
                "latency_ms": {
                    name: {
                        "count": len(values),
                        "p50": float(np.percentile(values, 50)),
                        "p95": float(np.percentile(values, 95)),
                        "max": float(max(values)),
                    }
                    for name, values in self._timings.items()
                    if values
                },
                "expired_fraction": self.stats["expired_chunks"] / max(1, self.stats["completed"]),
                "timing_window": 10000,
                # Paired samples allow attributing a slow request without subtracting
                # unrelated P95 values. snapshot_ms is part of observation_to_enqueue_ms.
                "timing_samples": list(self._timing_samples),
                "timing_samples_window": 1000,
                "rtc": self._rtc.report()
                if self._rtc
                else {"requested": "off", "negotiated": "off", "effective": False},
                "rtc_startup_budget": self.rtc_startup_budget if self._rtc else None,
            }

    def close(self):
        with self._condition:
            self._stop = True
            self.invalidate()
            self._condition.notify_all()
        self.predictor.close()
        if self._thread is not None:
            self._thread.join(timeout=self.cfg.request_timeout_s + 1)
            if self._thread.is_alive():
                raise TimeoutError("Policy inference did not stop within request_timeout_s")
        self.contract._image_cache.clear()
