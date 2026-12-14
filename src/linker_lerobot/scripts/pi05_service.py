"""Launch LeRobot's native PolicyServer and exercise its standard protocol with recorded inputs."""

from __future__ import annotations

import hashlib
import json
import os
import pickle  # nosec - the existing LeRobot protocol, on loopback only
import threading
import time
import traceback
from concurrent import futures
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import grpc
import numpy as np
import torch

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.helpers import RemotePolicyConfig, TimedAction, TimedObservation
from lerobot.async_inference.policy_server import PolicyServer
from lerobot.transport import services_pb2 as pb, services_pb2_grpc as rpc
from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks
from linker_lerobot import diagnostics
from linker_lerobot.hardware_contract import CHECKPOINT_FILE
from linker_lerobot.policy_checkpoint import load_processors
from linker_lerobot.rpc_checkpoint import export_bound_checkpoint, verified_source_contract
from linker_lerobot.scripts.pi05_inference import (
    ROOT,
    hardware,
    prepare,
    read_observations,
    sha256,
    validate_observations,
)


def export_checkpoint(cfg, model, tokenizer, hashes):
    """Export verified bound metadata, or retain the legacy unbound export path."""
    model = Path(model)
    source, source_digest = verified_source_contract(model)
    if source is not None:
        config, _, _ = load_processors(cfg, model, tokenizer, device="cpu")
        config.device = cfg.device
        destination = export_bound_checkpoint(
            cfg,
            model,
            tokenizer,
            hashes,
            source,
            source_digest,
            cache_root=ROOT / ".cache/pi05/checkpoints",
        )
        return destination, config
    identity = [
        hashes,
        cfg.device,
        cfg.dtype,
        cfg.compile_model,
        getattr(cfg, "native_alignment", True),
        str(tokenizer),
    ]
    # Preserve existing cache paths when no sampling override was requested.
    if getattr(cfg, "num_inference_steps", None) is not None:
        identity.append({"num_inference_steps": cfg.num_inference_steps})
    signature = json.dumps(identity, sort_keys=True).encode()
    destination = ROOT / ".cache/pi05/checkpoints" / hashlib.sha256(signature).hexdigest()[:16]
    if destination.is_symlink():
        raise ValueError("Legacy RPC checkpoint cache must not be a symbolic link")
    legacy_contract = destination / CHECKPOINT_FILE
    if legacy_contract.exists() or legacy_contract.is_symlink():
        raise ValueError("Unbound source cannot reuse an RPC cache carrying a hardware contract")
    if destination.is_dir() and any(
        path.is_symlink() and path.name != "model.safetensors" for path in destination.iterdir()
    ):
        raise ValueError("Legacy RPC checkpoint metadata must not be a symbolic link")
    weights = destination / "model.safetensors"
    if weights.exists() and (
        not weights.is_symlink() or weights.resolve() != (model / "model.safetensors").resolve()
    ):
        raise ValueError("Legacy RPC checkpoint cache weights do not reference the selected source")
    destination.mkdir(parents=True, exist_ok=True)
    config, pre, post = load_processors(cfg, model, tokenizer, device="cpu")
    config.device = cfg.device
    config.save_pretrained(destination)
    pre.save_pretrained(destination, config_filename="policy_preprocessor.json")
    post.save_pretrained(destination, config_filename="policy_postprocessor.json")
    weights = destination / "model.safetensors"
    # A moved checkpoint leaves a dangling link that exists() follows to False.
    if weights.is_symlink() and not weights.exists():
        weights.unlink()
    if not weights.exists():
        weights.symlink_to((model / "model.safetensors").resolve())
    return destination, config


def prepare_session_config(cfg, model, tokenizer, samples, hashes):
    """Resolve one template for both sides of the standard RPC handshake."""
    from linker_lerobot.scripts.policy_session import read_config

    checkpoint, config = export_checkpoint(cfg, model, tokenizer, hashes)
    session = read_config(Path(cfg.session_config))
    if (
        cfg.dataset_root
        and Path(session["policy"]["dataset_info"]).resolve()
        != (Path(cfg.dataset_root) / "meta/info.json").resolve()
    ):
        raise ValueError("Session and service must use the same training dataset_info")
    original = session["policy"].get("checkpoint")
    if original and Path(original).resolve() not in {Path(model).resolve(), checkpoint.resolve()}:
        raise ValueError("Session template checkpoint differs from the model being prepared")
    session["policy"].update(
        backend="rpc",
        checkpoint=str(checkpoint),
        tokenizer=str(tokenizer),
        device=cfg.device,
        dtype=cfg.dtype,
        server_address=f"{cfg.service_host}:{cfg.service_port}",
    )
    deployment_key = json.dumps(
        [session, {key: value for key, value in asdict(cfg).items() if key != "session_config"}],
        sort_keys=True,
    ).encode()
    out = checkpoint / "deployment" / hashlib.sha256(deployment_key).hexdigest()[:16]
    out.mkdir(parents=True, exist_ok=True)
    resolved = out / "policy_session.resolved.json"
    resolved.write_text(json.dumps(session, indent=2) + "\n")
    cfg.session_config = str(resolved)
    policy_setup(cfg, checkpoint, config, samples)
    service = out / "pi05_service.resolved.json"
    service.write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    print(json.dumps({"session_config": str(resolved), "service_config": str(service)}, indent=2))
    return resolved, service


def recorded_features(samples, state_names=None):
    """Describe a recorded fixture in the same feature schema used by RobotClient.

    state.N names preserve the checkpoint's vector order; they are not hardware joint names.
    """
    validate_observations(samples)
    state_dim = samples["observation.state"].shape[1]
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": state_names or [f"state.{i}" for i in range(state_dim)],
        }
    }
    for key, value in samples.items():
        if key.startswith("observation.images."):
            features[key] = {
                "dtype": "image",
                "shape": (*value.shape[2:], value.shape[1]),
                "names": ["height", "width", "channels"],
            }
    return features


def raw_observation(samples, index, state_names=None):
    """Convert recorded CHW floats to the standard raw HWC uint8 camera contract."""
    state = samples["observation.state"][index]
    names = state_names or [f"state.{i}" for i in range(len(state))]
    raw = {name: float(value) for name, value in zip(names, state, strict=True)}
    raw["task"] = str(samples["task"][index])
    for key, values in samples.items():
        if key.startswith("observation.images."):
            raw[key.removeprefix("observation.images.")] = np.rint(
                values[index].transpose(1, 2, 0) * 255
            ).astype(np.uint8)
    return raw


def policy_setup(cfg, checkpoint, config, samples):
    if samples["observation.state"].shape[1] != config.input_features["observation.state"].shape[0]:
        raise ValueError("Recorded state dimension differs from the checkpoint")
    actual = {key for key in samples if key.startswith("observation.images.")}
    required = {
        key for key in config.image_features if not key.startswith("observation.images.empty_camera_")
    }
    if actual != required:
        raise ValueError(f"Recorded camera features differ: expected {required}, got {actual}")
    if cfg.session_config:
        from linker_lerobot.recording.policy import PolicyConfig, PolicyContract
        from linker_lerobot.scripts.policy_session import capture_preset, read_config

        session = read_config(Path(cfg.session_config))
        preset = capture_preset(session)
        policy = PolicyConfig(**session["policy"])
        policy.validate()
        contract = PolicyContract.from_dataset(policy, preset.fps)
        contract.validate_checkpoint(config, policy)
        if preset.fps != cfg.service_fps or policy.device != cfg.device or policy.dtype != cfg.dtype:
            raise ValueError("Session and service FPS/device/dtype must match")
        if Path(policy.checkpoint).resolve() != Path(checkpoint).resolve():
            raise ValueError("Session must use the exported service checkpoint; run prepare --session-config")
        cameras = preset.robot.get("cameras", {})
        if set(contract.images.values()) - cameras.keys():
            raise ValueError("Training cameras must exist in the saved capture preset")
        features = recorded_features(samples, contract.state_names)
        for key, camera in contract.images.items():
            raw = cameras[camera]
            expected = contract.image_shapes.get(key, (raw.get("height"), raw.get("width"), 3))
            if features[key]["shape"] != expected:
                raise ValueError("Warmup samples and Session observation schemas differ")
        if set(features) != {"observation.state", *contract.images}:
            raise ValueError("Warmup samples and Session observation schemas differ")
        return RemotePolicyConfig(config.type, str(checkpoint), features, policy.chunk_steps, cfg.device)
    names = None
    if cfg.dataset_root:
        info = json.loads((Path(cfg.dataset_root) / "meta/info.json").read_text())
        names = info["features"]["observation.state"]["names"]
    return RemotePolicyConfig(
        config.type, str(checkpoint), recorded_features(samples, names), config.chunk_size, cfg.device
    )


def start_server(service, address):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=[("grpc.so_reuseport", 0)])
    rpc.add_AsyncInferenceServicer_to_server(service, server)
    port = server.add_insecure_port(address)
    if not port:
        raise RuntimeError(f"Cannot bind {address}")
    server.start()
    return server, port


def output_directory(kind):
    path = ROOT / "outputs" / kind / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path.mkdir(parents=True)
    return path


@contextmanager
def preserve_model_rng(service):
    def save():
        gpu = torch.cuda.get_rng_state(service.device) if str(service.device).startswith("cuda") else None
        return torch.random.get_rng_state(), gpu

    state, gpu_state = service.model_call(save)
    try:
        yield
    finally:

        def restore():
            torch.random.set_rng_state(state)
            if gpu_state is not None:
                torch.cuda.set_rng_state(gpu_state, service.device)

        service.model_call(restore)


def recorded_rpc_self_test(service, address, setup, samples, timeout):
    """Test the actual gRPC path before ready, using only recorded inputs.

    Multiple transport threads are retained. All model work must stay on the
    prewarmed owner, even when reconnecting or toggling RTC.
    """
    import uuid

    from lerobot.policies.rtc.protocol import RTCOptions, RTCRequest

    worker = service._model_worker
    if worker is None:
        raise RuntimeError("RPC self-test requires a prewarmed model worker")
    original_setup = setup
    if service.rtc_ready:
        # Probe the full trained horizon even if the default client requests one
        # returned step; the real client's chunk length is restored afterwards.
        setup = replace(setup, actions_per_chunk=service.policy.config.chunk_size)
    names = setup.lerobot_features["observation.state"]["names"]
    resident, loads = service.policy, service.model_load_count
    result = {
        "passed": False,
        "scope": "recorded inputs only",
        "model_worker_thread_id": worker.thread_id,
        "modes": [],
        "requests": 0,
        "guided_requests": 0,
        "trained_requests": 0,
        "sampling_modes": [],
        "probe_actions_per_chunk": setup.actions_per_chunk,
        "restored_actions_per_chunk": original_setup.actions_per_chunk,
        "timings_ms": [],
    }
    with (
        preserve_model_rng(service),
        grpc.insecure_channel(address, options=grpc_channel_options()) as channel,
    ):
        grpc.channel_ready_future(channel).result(timeout=timeout)
        stub = rpc.AsyncInferenceStub(channel)
        available = [mode for mode, report in service.rtc_capabilities.items() if report.get("ready")]
        if service.rtc_ready and not available:
            available = ["guided"]
        modes = [None, *available, None] if available else [None]
        for mode in modes:
            enabled = mode is not None
            epoch = uuid.uuid4().hex if enabled else None
            options = RTCOptions(horizon=min(20, setup.actions_per_chunk), mode=mode) if enabled else None
            spec = replace(setup, rtc_options=options, client_epoch=epoch)
            stub.Ready(pb.Empty(), timeout=timeout)
            _, call = stub.SendPolicyInstructions.with_call(
                pb.PolicySetup(data=pickle.dumps(spec)), timeout=timeout
            )
            metadata = dict(call.trailing_metadata())
            if enabled and (metadata.get("rtc-epoch") != epoch or metadata.get("rtc-sampling-mode") != mode):
                raise RuntimeError("RTC loopback negotiation failed")
            previous = None
            for index in range(2 if enabled else 1):
                now_ns = time.monotonic_ns()
                request = (
                    RTCRequest(
                        epoch,
                        "startup-replay",
                        0,
                        0,
                        index,
                        now_ns,
                        now_ns + int(max(1.0, timeout) * 1e9),
                        min(1, options.horizon - 2),
                        parent_id=previous.block_id if previous else None,
                        parent_start=(now_ns - previous.observed_ns) // service.rtc_session.period_ns
                        if previous
                        else 0,
                    )
                    if enabled
                    else None
                )
                observed = TimedObservation(
                    time.time(),
                    index,
                    raw_observation(samples, index % len(samples["task"]), names),
                    must_go=True,
                    rtc_context=request,
                )
                start = time.perf_counter()
                stub.SendObservations(
                    send_bytes_in_chunks(pickle.dumps(observed), pb.Observation), timeout=timeout
                )
                response = stub.GetActions(pb.Empty(), timeout=timeout)
                chunk = pickle.loads(response.data)  # nosec - trusted loopback self-test
                if len(chunk) != setup.actions_per_chunk or not all(
                    torch.isfinite(a.action).all() for a in chunk
                ):
                    raise RuntimeError("RPC startup returned invalid actions")
                if enabled:
                    info = chunk[0].rtc_info
                    info.validate(request, setup.actions_per_chunk, mode=mode)
                    if previous is not None and not info.applied:
                        raise RuntimeError(f"{mode} RTC startup failed: {info.reason}")
                    result[f"{mode}_requests"] += int(info.applied)
                result["timings_ms"].append((time.perf_counter() - start) * 1000)
                result["requests"] += 1
                previous = request
            result["modes"].append("on" if enabled else "off")
            result["sampling_modes"].append(mode or "off")
        # Clear self-test observations and RTC history before any user's Session.
        stub.Ready(pb.Empty(), timeout=timeout)
        stub.SendPolicyInstructions(
            pb.PolicySetup(data=pickle.dumps(replace(original_setup, rtc_options=None, client_epoch=None))),
            timeout=timeout,
        )
    if service.policy is not resident or service.model_load_count != loads:
        raise RuntimeError("RPC startup unexpectedly reloaded the resident model")
    result.update(passed=True, model_load_count=service.model_load_count)
    return result


def serve(cfg, model, tokenizer, samples, hashes, machine):
    checkpoint, config = export_checkpoint(cfg, model, tokenizer, hashes)
    setup = policy_setup(cfg, checkpoint, config, samples)
    service = PolicyServer(
        PolicyServerConfig(
            host=cfg.service_host, port=cfg.service_port, fps=cfg.service_fps, inference_latency=0
        ),
        telemetry=diagnostics,
    )

    service.enable_model_worker()
    out = output_directory("pi05-service") / "server.json"
    report = {
        "state": "starting",
        "pid": os.getpid(),
        "process_start_ticks": Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
        "address": f"{cfg.service_host}:{cfg.service_port}",
        "protocol": "lerobot.AsyncInference",
        "checkpoint_path": str(checkpoint),
        "settings": asdict(cfg),
        "asset_sha256": hashes,
        "hardware": machine,
        "model_source_sha256": sha256(ROOT / "src/lerobot/policies/pi05/modeling_pi05.py"),
        "server_source_sha256": sha256(ROOT / "src/lerobot/async_inference/policy_server.py"),
        "scope": "Recorded-input warmup and loopback RPC self-test; no robot connection or actuation",
    }
    out.write_text(json.dumps(report, indent=2) + "\n")

    def resource_fault(detail):
        report.update(state="failed", error=detail)
        out.write_text(json.dumps(report, indent=2) + "\n")

    service.on_resource_fault = resource_fault
    server = None
    try:
        report.update(service.model_call(initialize_resident_service, service, cfg, setup, config, samples))
        print(json.dumps({"rtc_capability": report["rtc"]}), flush=True)
        server, port = start_server(service, f"{cfg.service_host}:{cfg.service_port}")
        report["address"] = f"{cfg.service_host}:{port}"
        report["rpc_self_test"] = recorded_rpc_self_test(
            service, report["address"], setup, samples, cfg.request_timeout_s
        )
        service.model_call(torch.cuda.empty_cache)
        report.update(
            state="ready",
            model_load_count=service.model_load_count,
            fixed_policy_setup=service.fixed_policy_setup,
        )
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "state": "ready",
                    "report": str(out),
                    "checkpoint_path": str(checkpoint),
                    "rpc_self_test": report["rpc_self_test"],
                },
                indent=2,
            ),
            flush=True,
        )
        server.wait_for_termination()
    except KeyboardInterrupt:
        if report["state"] != "failed":
            report["state"] = "stopped"
    except BaseException as exc:
        report.update(state="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        raise
    finally:
        if server is not None:
            server.stop(1).wait()
        service.stop()
        if report["state"] != "failed":
            report["state"] = "stopped"
        report.update(
            model_load_count=service.model_load_count, completed_requests=service.completed_requests
        )
        if torch.cuda.is_initialized():
            try:
                report.update(
                    inference_peak_allocated_gib=torch.cuda.max_memory_allocated(cfg.device) / 2**30,
                    inference_peak_reserved_gib=torch.cuda.max_memory_reserved(cfg.device) / 2**30,
                )
            except RuntimeError as exc:
                report["memory_report_error"] = str(exc)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"state": report["state"], "report": str(out)}), flush=True)


def initialize_resident_service(service, cfg, setup, config, samples):
    """Must run on the persistent model worker before publishing ready."""

    class StartupContext:
        def peer(self):
            return "local-startup"

    machine = hardware(cfg)
    print(json.dumps(machine, indent=2), flush=True)
    index = torch.device(cfg.device).index
    torch.cuda.set_device(torch.cuda.current_device() if index is None else index)
    torch.manual_seed(cfg.seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    service.SendPolicyInstructions(pb.PolicySetup(data=pickle.dumps(setup)), StartupContext())
    service.fixed_policy_setup = True
    service.policy.requires_grad_(False)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    startup_peak = torch.cuda.max_memory_allocated() / 2**30
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for i in range(cfg.warmup_runs):
        service._predict_action_chunk(
            TimedObservation(
                time.time(),
                i,
                raw_observation(
                    samples, i % len(samples["task"]), setup.lerobot_features["observation.state"]["names"]
                ),
            )
        )
    torch.cuda.synchronize()
    from lerobot.async_inference.helpers import raw_observation_to_observation
    from lerobot.policies.rtc.warmup import warmup_rtc

    def rtc_batch(index):
        raw = raw_observation(
            samples, index % len(samples["task"]), setup.lerobot_features["observation.state"]["names"]
        )
        return service.preprocessor(
            raw_observation_to_observation(raw, setup.lerobot_features, config.image_features)
        )

    modes = ["guided"]
    if getattr(service.policy.config, "rtc_training_max_delay", 0) > 0:
        modes.append("trained")
    service.rtc_capabilities = {
        mode: warmup_rtc(
            service.policy, rtc_batch, service._postprocess_action_chunk, cfg.warmup_runs, mode=mode
        )
        for mode in modes
    }
    rtc_report = {
        **service.rtc_capabilities["guided"],
        "ready": any(report["ready"] for report in service.rtc_capabilities.values()),
        "modes": service.rtc_capabilities,
    }
    service.rtc_ready = rtc_report["ready"]
    service.rtc_warmup_ms = rtc_report.get("p95_ms", 0.0)
    service.rtc_session.clear()
    # Release unused PyTorch cache at startup boundaries, outside inference. Live
    # requests use this same worker, so cuBLAS/Torch TLS resources already exist.
    torch.cuda.empty_cache()
    from lerobot.policies.pi05.native_alignment.cublas_workspace import runtime as blas_runtime

    return {
        "hardware": machine,
        "load_seconds": load_seconds,
        "startup_peak_allocated_gib": startup_peak,
        "rtc": rtc_report,
        "model_worker_thread_id": threading.get_ident(),
        "native_blas": blas_runtime() if cfg.native_alignment else None,
    }


def recorded_client(cfg, offline):
    """Use the existing RobotClient wire format, without constructing or moving a robot."""
    model, tokenizer, data, hashes = prepare(cfg, offline)
    samples = read_observations(cfg, data)
    checkpoint, config = export_checkpoint(cfg, model, tokenizer, hashes)
    setup = policy_setup(cfg, checkpoint, config, samples)
    timings, outputs = [], []
    address = f"{cfg.service_host}:{cfg.service_port}"
    with grpc.insecure_channel(address, options=grpc_channel_options()) as channel:
        grpc.channel_ready_future(channel).result(timeout=cfg.request_timeout_s)
        stub = rpc.AsyncInferenceStub(channel)
        stub.Ready(pb.Empty(), timeout=cfg.request_timeout_s)
        started = time.perf_counter()
        stub.SendPolicyInstructions(pb.PolicySetup(data=pickle.dumps(setup)), timeout=cfg.request_timeout_s)
        handshake_ms = (time.perf_counter() - started) * 1000
        for index in range(cfg.benchmark_runs):
            obs = TimedObservation(
                time.time(),
                index * setup.actions_per_chunk,
                raw_observation(
                    samples,
                    index % len(samples["task"]),
                    setup.lerobot_features["observation.state"]["names"],
                ),
                must_go=True,
            )
            started = time.perf_counter()
            stub.SendObservations(
                send_bytes_in_chunks(pickle.dumps(obs), pb.Observation), timeout=cfg.request_timeout_s
            )
            response = stub.GetActions(pb.Empty(), timeout=cfg.request_timeout_s)
            elapsed = (time.perf_counter() - started) * 1000
            if not response.data:
                raise RuntimeError("The native policy server returned no actions")
            chunk = pickle.loads(response.data)  # nosec
            if not isinstance(chunk, list) or len(chunk) != setup.actions_per_chunk:
                raise ValueError("Invalid native action chunk")
            for offset, action in enumerate(chunk):
                if not isinstance(action, TimedAction) or action.get_timestep() != obs.timestep + offset:
                    raise ValueError("Action timestep differs from its observation")
                if action.get_timestamp() != obs.timestamp + offset / cfg.service_fps:
                    raise ValueError("Action timestamp differs from its observation")
                tensor = action.get_action()
                if (
                    tensor.device.type != "cpu"
                    or tuple(tensor.shape) != config.output_features["action"].shape
                    or not torch.isfinite(tensor).all()
                ):
                    raise ValueError("Invalid action shape/device/value")
            outputs.append(torch.stack([action.get_action() for action in chunk]).numpy())
            timings.append(elapsed)
            print(f"RPC {index + 1}/{cfg.benchmark_runs}: {elapsed:.1f} ms", flush=True)
    out = output_directory("pi05-client")
    np.savez_compressed(out / "inputs.npz", **samples)
    np.savez_compressed(out / "actions.npz", actions=np.stack(outputs))
    report = {
        "protocol": "lerobot.AsyncInference",
        "settings": asdict(cfg),
        "asset_sha256": hashes,
        "checkpoint_path": str(checkpoint),
        "handshake_ms": handshake_ms,
        "requests": len(timings),
        "rpc_ms": {"p50": float(np.percentile(timings, 50)), "p95": float(np.percentile(timings, 95))},
        "individual_rpc_ms": timings,
        "finite_cpu_actions": True,
        "action_shape": list(np.stack(outputs).shape),
        "cuda_initialized_in_client": torch.cuda.is_initialized(),
        "scope": "Standard protocol smoke; server-generated noise, no offline numerical-equivalence claim; no robot actuation",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(out / "report.json"), "rpc_ms": report["rpc_ms"]}, indent=2))
