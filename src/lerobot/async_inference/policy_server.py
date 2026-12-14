# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Example:
```shell
python -m lerobot.async_inference.policy_server \
     --host=127.0.0.1 \
     --port=8080 \
     --fps=30 \
     --inference_latency=0.033 \
     --obs_queue_timeout=1
```
"""

import logging
import pickle  # nosec
import threading
import time
import traceback
from concurrent import futures
from dataclasses import asdict, replace
from functools import wraps
from pprint import pformat
from queue import Empty, Queue
from typing import Any

import draccus
import grpc
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.rtc.protocol import RTC_PROTOCOL_VERSION, RTCOptions
from lerobot.policies.rtc.session import RTCSession
from lerobot.processor import (
    DeviceProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.processor.pipeline import DataProcessorPipeline
from lerobot.transport import (
    services_pb2,  # type: ignore
    services_pb2_grpc,  # type: ignore
)
from lerobot.transport.utils import receive_bytes_in_chunks
from lerobot.utils.telemetry import NullTelemetry, TelemetrySink

from .configs import PolicyServerConfig
from .constants import SUPPORTED_POLICIES
from .helpers import (
    FPSTracker,
    Observation,
    RemotePolicyConfig,
    TimedAction,
    TimedObservation,
    get_logger,
    observations_similar,
    raw_observation_to_observation,
)


def serialized(function):
    @wraps(function)
    def locked(self, *args, **kwargs):
        def invoke():
            with self._policy_setup_lock:
                return function(self, *args, **kwargs)

        worker = self._model_worker
        return worker.call(invoke) if worker is not None else invoke()

    return locked


class PolicyServer(services_pb2_grpc.AsyncInferenceServicer):
    prefix = "policy_server"
    logger = get_logger(prefix)

    def __init__(self, config: PolicyServerConfig, *, telemetry: TelemetrySink | None = None):
        self.telemetry = telemetry if telemetry is not None else NullTelemetry()
        self.config = config
        self.shutdown_event = threading.Event()

        # FPS measurement
        self.fps_tracker = FPSTracker(target_fps=config.fps)

        self.observation_queue = Queue(maxsize=1)

        self._predicted_timesteps_lock = threading.Lock()
        self._predicted_timesteps = set()

        self.last_processed_obs = None
        self._policy_specs = None
        self._policy_setup_lock = threading.RLock()
        self._model_worker = None
        self._resource_fault = None
        self.on_resource_fault = None
        self.rtc_session = RTCSession(config.fps)
        self.rtc_ready = False
        self.rtc_capabilities = {}
        self.rtc_warmup_ms = 0.0
        self.model_load_count = 0
        self.fixed_policy_setup = False
        self.completed_requests = 0

        # Attributes will be set by SendPolicyInstructions
        self.device = None
        self.policy_type = None
        self.lerobot_features = None
        self.actions_per_chunk = None
        self.policy = None
        self.preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None
        self.postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None

    def enable_model_worker(self):
        if self._model_worker is None:
            if self.policy is not None:
                raise RuntimeError("Enable the model worker before loading weights")
            from lerobot.async_inference.model_worker import ModelWorker

            self._model_worker = ModelWorker()

    def model_call(self, function, *args, **kwargs):
        return (
            self._model_worker.call(function, *args, **kwargs)
            if self._model_worker
            else function(*args, **kwargs)
        )

    def _check_resource_fault(self, context):
        if self._resource_fault is not None:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, self._resource_fault)

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    @property
    def policy_image_features(self):
        return self.policy.config.image_features

    @serialized
    def _reset_server(self) -> None:
        """Flushes server state when new client connects."""
        # only running inference on the latest observation received by the server
        self.shutdown_event.set()
        if self.policy is not None and hasattr(self.policy, "init_rtc_processor"):
            self.rtc_session.configure(self.policy, None, None)
        self.rtc_session.clear()
        self.rtc_session.options = self.rtc_session.client_epoch = None
        self.observation_queue = Queue(maxsize=1)
        self.last_processed_obs = None
        self.fps_tracker.reset()

        with self._predicted_timesteps_lock:
            self._predicted_timesteps = set()

    @serialized
    def Ready(self, request, context):  # noqa: N802
        self._check_resource_fault(context)
        client_id = context.peer()
        self.logger.info(f"Client {client_id} connected and ready")
        self._reset_server()
        self.shutdown_event.clear()

        return services_pb2.Empty()

    def _apply_rtc_setup(self, specs, context, *, reset=True):
        options = getattr(specs, "rtc_options", None)
        capability = self.rtc_capabilities.get(options.mode) if options is not None else None
        if options is not None:
            if capability is not None and capability.get("ready") is not True:
                raise ValueError(f"RTC {options.mode} capability has not passed warmup")
            if options.mode == "trained" and capability is None:
                raise ValueError("Trained RTC capability has not passed warmup")
        self.telemetry.emit(
            "server_setup",
            setup=asdict(specs),
            model_load_count=self.model_load_count,
            rtc_ready=self.rtc_ready,
            rtc_warmup_ms=self.rtc_warmup_ms,
            model_thread_id=threading.get_ident(),
        )
        if options is not None or hasattr(self.policy, "init_rtc_processor"):
            self.rtc_session.configure(self.policy, options, getattr(specs, "client_epoch", None))
        else:
            self.rtc_session.clear()
            self.rtc_session.options = self.rtc_session.client_epoch = None
            if reset:
                self.policy.reset()
        if options is not None:
            context.set_trailing_metadata(
                (
                    ("rtc-protocol", str(RTC_PROTOCOL_VERSION)),
                    ("rtc-mode", "on"),
                    ("rtc-sampling-mode", options.mode),
                    ("rtc-epoch", specs.client_epoch),
                    ("rtc-warmup-ms", str(capability["p95_ms"] if capability else self.rtc_warmup_ms)),
                    ("rtc-training-max-delay", str(getattr(self.policy.config, "rtc_training_max_delay", 0))),
                )
            )

    @serialized
    def SendPolicyInstructions(self, request, context):  # noqa: N802
        """Receive policy instructions from the robot client"""

        if not self.running:
            self.logger.warning("Server is not running. Ignoring policy instructions.")
            return services_pb2.Empty()

        self._check_resource_fault(context)
        client_id = context.peer()

        policy_specs = pickle.loads(request.data)  # nosec

        if not isinstance(policy_specs, RemotePolicyConfig):
            raise TypeError(f"Policy specs must be a RemotePolicyConfig. Got {type(policy_specs)}")

        if policy_specs.policy_type not in SUPPORTED_POLICIES:
            raise ValueError(
                f"Policy type {policy_specs.policy_type} not supported. "
                f"Supported policies: {SUPPORTED_POLICIES}"
            )

        self.logger.info(
            f"Receiving policy instructions from {client_id} | "
            f"Policy type: {policy_specs.policy_type} | "
            f"Pretrained name or path: {policy_specs.pretrained_name_or_path} | "
            f"Actions per chunk: {policy_specs.actions_per_chunk} | "
            f"Device: {policy_specs.device}"
        )

        options = getattr(policy_specs, "rtc_options", None)
        if options is not None:
            if (
                policy_specs.policy_type not in {"pi05", "sla_pi05"}
                or not self.rtc_ready
                or not isinstance(options, RTCOptions)
            ):
                raise ValueError("RTC capability is unavailable; restart and validate the model service")
            options.validate(policy_specs.actions_per_chunk)
            if not isinstance(policy_specs.client_epoch, str) or not policy_specs.client_epoch:
                raise ValueError("RTC session epoch is missing")

        with self._policy_setup_lock:
            if self.fixed_policy_setup and self.policy is not None:
                # A warmed deployment service never swaps models on a client request.
                # Only returned chunk length can change within the trained horizon.
                steps = policy_specs.actions_per_chunk
                if type(steps) is not int or not 1 <= steps <= self.policy.config.chunk_size:
                    raise ValueError("actions_per_chunk exceeds the loaded model horizon")
                if (
                    replace(
                        policy_specs,
                        actions_per_chunk=self._policy_specs.actions_per_chunk,
                        rtc_options=getattr(self._policy_specs, "rtc_options", None),
                        client_epoch=getattr(self._policy_specs, "client_epoch", None),
                    )
                    != self._policy_specs
                ):
                    raise ValueError(
                        "Model service has a fixed setup; restart the model service to change it"
                    )
                self._apply_rtc_setup(policy_specs, context)
                self.actions_per_chunk = steps
                self._policy_specs = policy_specs
                self.logger.info("Reusing the resident model; returning %s action steps", steps)
                return services_pb2.Empty()
            if self.policy is not None and policy_specs == self._policy_specs:
                self._apply_rtc_setup(policy_specs, context)
                self.logger.info("Reusing the loaded policy for the reconnecting client")
                return services_pb2.Empty()

            # A failed setup must not leave a previous model serving a new contract.
            self._policy_specs = None
            self.policy = self.preprocessor = self.postprocessor = None
            policy_class = get_policy_class(policy_specs.policy_type)
            config = PreTrainedConfig.from_pretrained(policy_specs.pretrained_name_or_path)
            config.device = policy_specs.device
            start = time.perf_counter()
            policy = policy_class.from_pretrained(policy_specs.pretrained_name_or_path, config=config)
            policy.to(policy_specs.device).eval()
            if hasattr(policy, "release_unused_inference_parameters"):
                policy.release_unused_inference_parameters()
            preprocessor, postprocessor = make_pre_post_processors(
                policy.config,
                pretrained_path=policy_specs.pretrained_name_or_path,
                preprocessor_overrides={
                    "device_processor": {"device": policy_specs.device},
                    "rename_observations_processor": {"rename_map": policy_specs.rename_map},
                },
                # Serialize CPU tensors so the robot client does not need CUDA.
                postprocessor_overrides={"device_processor": {"device": "cpu"}},
            )
            self.device = policy_specs.device
            self.policy_type = policy_specs.policy_type
            self.lerobot_features = policy_specs.lerobot_features
            self.actions_per_chunk = policy_specs.actions_per_chunk
            self.policy, self.preprocessor, self.postprocessor = policy, preprocessor, postprocessor
            self._policy_specs = policy_specs
            self._apply_rtc_setup(policy_specs, context, reset=False)
            self.model_load_count += 1
            self.logger.info(f"Time taken to put policy on {self.device}: {time.perf_counter() - start:.4f}s")

        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):  # noqa: N802
        """Receive observations from the robot client"""
        self._check_resource_fault(context)
        client_id = context.peer()
        self.logger.debug(f"Receiving observations from {client_id}")

        receive_time = time.time()  # comparing timestamps so need time.time()
        start_deserialize = time.perf_counter()
        received_bytes = receive_bytes_in_chunks(
            request_iterator, None, self.shutdown_event, self.logger
        )  # blocking call while looping over request_iterator
        timed_observation = pickle.loads(received_bytes)  # nosec
        deserialize_time = time.perf_counter() - start_deserialize
        timed_observation._diagnostic_received_ns = time.monotonic_ns()
        self.telemetry.emit(
            "server_receive",
            trace=getattr(timed_observation, "trace_context", None),
            bytes=len(received_bytes),
            timing_ms={"receive_deserialize_ms": deserialize_time * 1000},
        )

        self.logger.debug(f"Received observation #{timed_observation.get_timestep()}")

        obs_timestep = timed_observation.get_timestep()
        obs_timestamp = timed_observation.get_timestamp()

        # Calculate FPS metrics
        fps_metrics = self.fps_tracker.calculate_fps_metrics(obs_timestamp)

        self.logger.debug(
            f"Received observation #{obs_timestep} | "
            f"Avg FPS: {fps_metrics['avg_fps']:.2f} | "  # fps at which observations are received from client
            f"Target: {fps_metrics['target_fps']:.2f} | "
            f"One-way latency: {(receive_time - obs_timestamp) * 1000:.2f}ms"
        )

        self.logger.debug(
            f"Server timestamp: {receive_time:.6f} | "
            f"Client timestamp: {obs_timestamp:.6f} | "
            f"Deserialization time: {deserialize_time:.6f}s"
        )

        if not self._enqueue_observation(
            timed_observation  # wrapping a RawObservation
        ):
            self.logger.debug(f"Observation #{obs_timestep} has been filtered out")

        return services_pb2.Empty()

    def GetActions(self, request, context):  # noqa: N802
        """Returns actions to the robot client. Actions are sent as a single
        chunk, containing multiple actions."""
        self._check_resource_fault(context)
        client_id = context.peer()
        self.logger.debug(f"Client {client_id} connected for action streaming")

        # Generate action based on the most recent observation and its timestep
        try:
            getactions_starts = time.perf_counter()
            obs = self.observation_queue.get(timeout=self.config.obs_queue_timeout)
            self.logger.info(
                f"Running inference for observation #{obs.get_timestep()} (must_go: {obs.must_go})"
            )

            with self._predicted_timesteps_lock:
                self._predicted_timesteps.add(obs.get_timestep())

            compute_start_ns = time.monotonic_ns()
            received_ns = getattr(obs, "_diagnostic_received_ns", None)
            start_time = time.perf_counter()
            action_chunk = self._predict_action_chunk(obs)
            inference_time = time.perf_counter() - start_time

            start_time = time.perf_counter()
            actions_bytes = pickle.dumps(action_chunk)  # nosec
            serialize_time = time.perf_counter() - start_time

            # Create and return the action chunk
            actions = services_pb2.Actions(data=actions_bytes)

            self.logger.info(
                f"Action chunk #{obs.get_timestep()} generated | "
                f"Total time: {(inference_time + serialize_time) * 1000:.2f}ms"
            )

            self.logger.debug(
                f"Action chunk #{obs.get_timestep()} generated | "
                f"Inference time: {inference_time:.2f}s |"
                f"Serialize time: {serialize_time:.2f}s |"
                f"Total time: {inference_time + serialize_time:.2f}s"
            )

            time.sleep(
                max(0, self.config.inference_latency - max(0, time.perf_counter() - getactions_starts))
            )  # sleep controls inference latency

            self.telemetry.emit(
                "server_response",
                trace=getattr(obs, "trace_context", None),
                timing_ms={
                    "serialize_ms": serialize_time * 1000,
                    "queue_to_call_ms": (compute_start_ns - received_ns) / 1e6 if received_ns else None,
                    "inference_call_ms": inference_time * 1000,
                },
                response_bytes=len(actions_bytes),
            )
            self.completed_requests += 1
            return actions

        except Empty:  # no observation added to queue in obs_queue_timeout
            return services_pb2.Empty()

        except Exception as e:
            from lerobot.policies.pi05.native_alignment.cublas_workspace import CuBLASError

            resource_error = isinstance(e, torch.cuda.OutOfMemoryError) or (
                isinstance(e, CuBLASError) and e.code == 3
            )
            detail = f"Policy inference failed: {type(e).__name__}: {e}"
            if resource_error:
                detail += (
                    "; GPU resource allocation failed. Restart the model service before a new client session."
                )
                first_fault = self._resource_fault is None
                self._resource_fault = detail
                if first_fault and self.on_resource_fault is not None:
                    try:
                        self.on_resource_fault(detail)
                    except Exception:
                        self.logger.exception("Failed to persist model resource fault")
            self.telemetry.emit(
                "server_error",
                error=detail,
                traceback=traceback.format_exc(),
                trace=getattr(locals().get("obs"), "trace_context", None),
                resource_fault=resource_error,
            )
            self.logger.exception(detail)
            context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED if resource_error else grpc.StatusCode.INTERNAL, detail
            )

    def _obs_sanity_checks(self, obs: TimedObservation, previous_obs: TimedObservation) -> bool:
        """Check if the observation is valid to be processed by the policy"""
        with self._predicted_timesteps_lock:
            predicted_timesteps = self._predicted_timesteps

        if obs.get_timestep() in predicted_timesteps:
            self.logger.debug(f"Skipping observation #{obs.get_timestep()} - Timestep predicted already!")
            return False

        elif observations_similar(obs, previous_obs, lerobot_features=self.lerobot_features):
            self.logger.debug(
                f"Skipping observation #{obs.get_timestep()} - Observation too similar to last obs predicted!"
            )
            return False

        else:
            return True

    @serialized
    def _enqueue_observation(self, obs: TimedObservation) -> bool:
        """Enqueue an observation if it must go through processing, otherwise skip it.
        Observations not in queue are never run through the policy network"""

        rtc_context = getattr(obs, "rtc_context", None)
        if self.rtc_session.options is not None:
            if rtc_context is None:
                raise ValueError("RTC-on requires observation context")
            rtc_context.validate(self.rtc_session.client_epoch)
        elif rtc_context is not None:
            raise ValueError("RTC request received outside its negotiated session")
        if (
            obs.must_go
            or self.last_processed_obs is None
            or self._obs_sanity_checks(obs, self.last_processed_obs)
        ):
            last_obs = self.last_processed_obs.get_timestep() if self.last_processed_obs else "None"
            self.logger.debug(
                f"Enqueuing observation. Must go: {obs.must_go} | Last processed obs: {last_obs}"
            )

            # If queue is full, get the old observation to make room
            if self.observation_queue.full():
                # pops from queue
                _ = self.observation_queue.get_nowait()
                self.logger.debug("Observation queue was full, removed oldest observation")

            # Now put the new observation (never blocks as queue is non-full here)
            self.observation_queue.put(obs)
            return True

        return False

    def _time_action_chunk(
        self, t_0: float, action_chunk: list[torch.Tensor], i_0: int, rtc_info=None
    ) -> list[TimedAction]:
        """Turn a chunk of actions into a list of TimedAction instances,
        with the first action corresponding to t_0 and the rest corresponding to
        t_0 + i*environment_dt for i in range(len(action_chunk))
        """
        return [
            TimedAction(
                timestamp=t_0 + i * self.config.environment_dt,
                timestep=i_0 + i,
                action=action,
                rtc_info=rtc_info,
            )
            for i, action in enumerate(action_chunk)
        ]

    def _get_action_chunk(self, observation: dict[str, torch.Tensor], **kwargs) -> torch.Tensor:
        """Get an action chunk from the policy. The chunk contains only"""
        chunk = self.policy.predict_action_chunk(observation, **kwargs)
        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)  # adding batch dimension, now shape is (B, chunk_size, action_dim)

        return chunk[:, : self.actions_per_chunk, :]

    def _postprocess_action_chunk(self, actions: torch.Tensor) -> torch.Tensor:
        post = self.postprocessor
        # Only the standard PI05 pipeline is known to be independent per action.
        # Custom converters, hooks or steps retain their original per-step calls.
        if (
            self.policy_type == "pi05"
            and type(post) is DataProcessorPipeline
            and tuple(type(step) for step in post.steps) == (UnnormalizerProcessorStep, DeviceProcessorStep)
            and post.to_transition is policy_action_to_transition
            and post.to_output is transition_to_policy_action
            and not post.before_step_hooks
            and not post.after_step_hooks
        ):
            batch, steps, dim = actions.shape
            processed = post(actions.reshape(batch * steps, dim))
            return processed.reshape(batch, steps, -1)
        return torch.stack([post(actions[:, i, :]) for i in range(actions.shape[1])], dim=1)

    @serialized
    def _predict_action_chunk(self, observation_t: TimedObservation) -> list[TimedAction]:
        """Predict an action chunk based on an observation.

        Pipeline:
        1. Convert raw observation to LeRobot format
        2. Apply preprocessor (tokenization, normalization, batching, device placement)
        3. Run policy inference to get action chunk
        4. Apply postprocessor (unnormalization, device movement)
        5. Convert to TimedAction list
        """
        """1. Prepare observation"""
        compute_mono_ns = time.monotonic_ns()
        start_prepare = time.perf_counter()
        rtc_kwargs, rtc_info = {}, None
        request = getattr(observation_t, "rtc_context", None)
        if self.rtc_session.options is not None:
            rtc_kwargs, rtc_info = self.rtc_session.kwargs(request)
        elif request is not None:
            raise ValueError("RTC observation belongs to an inactive session")
        observation: Observation = raw_observation_to_observation(
            observation_t.get_observation(),
            self.lerobot_features,
            self.policy_image_features,
        )
        prepare_time = time.perf_counter() - start_prepare

        """2. Apply preprocessor"""
        start_preprocess = time.perf_counter()
        observation = self.preprocessor(observation)
        self.last_processed_obs: TimedObservation = observation_t
        preprocessing_time = time.perf_counter() - start_preprocess

        """3. Get action chunk"""
        start_inference = time.perf_counter()
        gpu_events = None
        gpu_timing_error = None
        if self.telemetry.enabled() and str(self.device).startswith("cuda") and torch.cuda.is_available():
            try:
                stream = torch.cuda.current_stream(torch.device(self.device))
                gpu_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                gpu_events[0].record(stream)
            except RuntimeError as exc:
                gpu_events, gpu_timing_error = None, str(exc)
        action_tensor = self._get_action_chunk(observation, **rtc_kwargs)
        if gpu_events is not None:
            try:
                gpu_events[1].record(stream)
            except RuntimeError as exc:
                gpu_events, gpu_timing_error = None, str(exc)
        if rtc_info is not None:
            self.rtc_session.remember(request, action_tensor)
        inference_time = time.perf_counter() - start_inference
        self.logger.info(
            f"Preprocessing and inference took {inference_time:.4f}s, action shape: {action_tensor.shape}"
        )

        """4. Apply postprocessor"""
        start_postprocess = time.perf_counter()
        action_tensor = self._postprocess_action_chunk(action_tensor).squeeze(0)
        if not torch.isfinite(action_tensor).all():
            raise ValueError("Policy returned non-finite actions")
        self.logger.debug(f"Postprocessed action shape: {action_tensor.shape}")
        action_tensor = action_tensor.detach().cpu()

        """5. Convert to TimedAction list"""
        action_chunk = self._time_action_chunk(
            observation_t.get_timestamp(),
            list(action_tensor),
            observation_t.get_timestep(),
            rtc_info=rtc_info,
        )
        postprocess_stops = time.perf_counter()
        postprocessing_time = postprocess_stops - start_postprocess
        if self.telemetry.enabled():
            gpu_ms = None
            if gpu_events is not None:
                try:
                    if gpu_events[1].query():
                        gpu_ms = gpu_events[0].elapsed_time(gpu_events[1])
                except RuntimeError as exc:
                    gpu_timing_error = str(exc)
            received_ns = getattr(observation_t, "_diagnostic_received_ns", None)
            self.telemetry.emit(
                "server_inference",
                trace=getattr(observation_t, "trace_context", None),
                rtc=asdict(rtc_info) if rtc_info else None,
                gpu_timing_error=gpu_timing_error,
                timing_ms={
                    "queue_to_compute_ms": (compute_mono_ns - received_ns) / 1e6 if received_ns else None,
                    "raw_adaptation_ms": prepare_time * 1000,
                    "preprocess_cpu_ms": preprocessing_time * 1000,
                    "model_call_cpu_ms": inference_time * 1000,
                    "model_cuda_ms": gpu_ms,
                    "postprocess_cpu_transfer_ms": postprocessing_time * 1000,
                    "total_ms": (postprocess_stops - start_prepare) * 1000,
                },
                model_load_count=self.model_load_count,
                model_thread_id=threading.get_ident(),
                model_config={
                    key: getattr(self.policy.config, key, None)
                    for key in (
                        "num_inference_steps",
                        "chunk_size",
                        "dtype",
                        "native_alignment",
                        "compile_model",
                    )
                },
            )

        self.logger.info(
            f"Observation {observation_t.get_timestep()} | "
            f"Total time: {1000 * (postprocess_stops - start_prepare):.2f}ms"
        )

        self.logger.debug(
            f"Observation {observation_t.get_timestep()} | "
            f"Prepare time: {1000 * prepare_time:.2f}ms | "
            f"Preprocessing time: {1000 * preprocessing_time:.2f}ms | "
            f"Inference time: {1000 * inference_time:.2f}ms | "
            f"Postprocessing time: {1000 * postprocessing_time:.2f}ms | "
            f"Total time: {1000 * (postprocess_stops - start_prepare):.2f}ms"
        )

        return action_chunk

    def stop(self):
        """Stop the server"""
        if self._model_worker is None or not self._model_worker.closed:
            self._reset_server()
        if self._model_worker is not None and not self._model_worker.closed:
            if self.policy is not None and getattr(self.policy.config, "native_alignment", False):
                from lerobot.policies.pi05.native_alignment.cublas_workspace import close_thread_workspaces

                self.model_call(close_thread_workspaces)
            self._model_worker.close()
        self.logger.info("Server stopping...")


@draccus.wrap()
def serve(cfg: PolicyServerConfig):
    """Start the PolicyServer with the given configuration.

    Args:
        config: PolicyServerConfig instance. If None, uses default configuration.
    """
    logging.info(pformat(asdict(cfg)))

    # Create the server instance first
    policy_server = PolicyServer(cfg)
    policy_server.enable_model_worker()

    # Setup and start gRPC server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    server.add_insecure_port(f"{cfg.host}:{cfg.port}")

    policy_server.logger.info(f"PolicyServer started on {cfg.host}:{cfg.port}")
    server.start()

    try:
        server.wait_for_termination()
    finally:
        server.stop(1).wait()
        policy_server.stop()

    policy_server.logger.info("Server terminated")


if __name__ == "__main__":
    serve()
