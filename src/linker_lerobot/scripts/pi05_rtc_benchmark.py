"""Paired RTC replay on recorded observations; no service, robot or ROS session."""

import json
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import torch

from lerobot.policies.rtc.protocol import RTCOptions
from lerobot.policies.rtc.session import configure_policy_rtc
from lerobot.policies.rtc.warmup import warmup_rtc
from linker_lerobot.scripts.pi05_inference import ROOT, InferenceRuntime, sample_noise


def compare_rtc(cfg, model, tokenizer, samples, hashes, machine):
    gradient_check = validate_frozen_ffn_vjp(cfg.device)
    torch.cuda.empty_cache()
    runtime = InferenceRuntime(cfg, model, tokenizer)
    runtime.validate(samples)
    policy = runtime.policy
    policy.requires_grad_(False)
    parameter_ids = [(name, p.data_ptr()) for name, p in policy.named_parameters()]
    options = RTCOptions(horizon=min(20, policy.config.chunk_size))
    count = len(samples["task"])
    noise = sample_noise(cfg, count, *runtime.noise_shape[1:]).to(cfg.device)

    def batch(index):
        observation = {
            key: torch.from_numpy(value[index % count].copy())
            for key, value in samples.items()
            if key.startswith("observation.")
        }
        observation["task"] = str(samples["task"][index % count])
        return runtime.pre(observation)

    warmup = warmup_rtc(policy, batch, runtime.post, cfg.warmup_runs)
    if not warmup["ready"]:
        raise RuntimeError(f"RTC warmup failed: {warmup['error']}")
    delay = min(options.horizon - 1, max(1, int(np.ceil(warmup["p95_ms"] * cfg.service_fps / 1000)) + 1))

    def infer(index, prefix=None, *, cached=True):
        # no_grad allows RTC's local enable_grad to compute the input VJP.
        # Explicit noise makes comparisons independent of RNG consumption.
        with (
            torch.no_grad(),
            (
                nullcontext()
                if cached
                else patch(
                    "lerobot.policies.pi05.native_alignment.sampler.inference_cache",
                    side_effect=lambda **kw: nullcontext(),
                )
            ),
        ):
            torch.cuda.synchronize()
            start = time.perf_counter()
            inputs = batch(index)
            torch.cuda.synchronize()
            pre = time.perf_counter()
            kwargs = (
                {}
                if prefix is None
                else {
                    "prev_chunk_left_over": prefix,
                    "inference_delay": delay,
                    "execution_horizon": options.horizon,
                }
            )
            raw = policy.predict_action_chunk(
                inputs, noise=noise[index % count : index % count + 1].clone(), **kwargs
            )
            torch.cuda.synchronize()
            predicted = time.perf_counter()
            action = runtime.post(raw)
            torch.cuda.synchronize()
            end = time.perf_counter()
            if tuple(action.shape) != runtime.shape or not torch.isfinite(action).all():
                raise ValueError("Nonfinite or invalid replay actions")
            if raw.requires_grad or any(p.grad is not None for p in policy.parameters()):
                raise AssertionError("RTC retained gradients")
            return (
                raw.detach(),
                action.float().cpu().numpy(),
                {
                    "preprocess_ms": (pre - start) * 1000,
                    "model_ms": (predicted - pre) * 1000,
                    "postprocess_ms": (end - predicted) * 1000,
                    "total_ms": (end - start) * 1000,
                },
            )

    originals, normalized = [], []
    for i in range(count):
        # Compare against the unchanged original benchmark (inference_mode) path.
        reference, _ = runtime.infer(samples, i, noise[i : i + 1])
        raw, action, _ = infer(i)
        np.testing.assert_array_equal(action, reference)
        originals.append(action)
        normalized.append(raw)

    timings = {"off": [], "on": []}
    outputs = {"off": [], "on": []}
    memory = []
    seams = []
    cache_error = None
    cycles = max(3, cfg.benchmark_runs // count)
    for cycle in range(cycles):
        for mode in ("off", "on"):
            configure_policy_rtc(policy, options if mode == "on" else None)
            for i in range(count):
                # A fixed recorded predecessor, sliced as a dispatched block would be.
                prefix = normalized[(i - 1) % count][:, 1:] if mode == "on" else None
                raw, action, timing = infer(i, prefix)
                if mode == "off":
                    np.testing.assert_array_equal(action, originals[i])
                if mode == "on" and cycle == 0:
                    reference_raw, _, _ = infer(i, prefix, cached=False)
                    torch.testing.assert_close(raw, reference_raw, rtol=0, atol=0)
                    cache_error = 0.0
                    old = prefix[:, : options.horizon].float().cpu().numpy()
                    fresh = raw[:, : options.horizon].float().cpu().numpy()
                    plain = normalized[i][:, : options.horizon].float().cpu().numpy()
                    seams.append(
                        {
                            "sample": i,
                            "off_prefix_rmse": float(np.sqrt(np.mean((plain - old) ** 2))),
                            "on_prefix_rmse": float(np.sqrt(np.mean((fresh - old) ** 2))),
                            "off_splice_l2": float(np.linalg.norm(plain[:, delay] - old[:, delay])),
                            "on_splice_l2": float(np.linalg.norm(fresh[:, delay] - old[:, delay])),
                        }
                    )
                timings[mode].append(timing)
                if cycle == 0:
                    outputs[mode].append(action)
            memory.append(
                {
                    "cycle": cycle,
                    "mode": mode,
                    "allocated_gib": torch.cuda.memory_allocated() / 2**30,
                    "reserved_gib": torch.cuda.memory_reserved() / 2**30,
                }
            )
            print(
                f"RTC replay {cycle + 1}/{cycles} {mode}: {timings[mode][-1]['total_ms']:.1f} ms", flush=True
            )
    configure_policy_rtc(policy, None)
    if parameter_ids != [(name, p.data_ptr()) for name, p in policy.named_parameters()]:
        raise AssertionError("Mode selection replaced model parameters")
    service_replay = replay_service_path(runtime, samples, warmup)
    stats = {
        mode: {
            key: {
                "p50": float(np.percentile([v[key] for v in values], 50)),
                "p95": float(np.percentile([v[key] for v in values], 95)),
            }
            for key in values[0]
        }
        for mode, values in timings.items()
    }
    out = ROOT / "outputs/pi05-rtc" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir(parents=True)
    report = {
        "scope": "Recorded-input offline replay; no robot commands, driver or service started",
        "settings": asdict(cfg),
        "hardware": machine,
        "asset_sha256": hashes,
        "model_contract": runtime.contract,
        "model_load_count": 1,
        "mode_switches": cycles * 2,
        "off_bitwise_unchanged": True,
        "cached_vs_uncached_max_abs_error": cache_error,
        "frozen_ffn_vjp": gradient_check,
        "service_replay": service_replay,
        "finite_actions": True,
        "parameter_gradients": False,
        "rtc_options": asdict(options),
        "delay_steps": delay,
        "warmup": warmup,
        "latency_ms": stats,
        "individual_timings": timings,
        "memory_samples": memory,
        "normalized_prefix_comparison": seams,
        **runtime.memory_report(),
        "limitations": "Recorded predecessors are synthetic timing pairs, not hardware receipts. "
        "Prefix RMSE is not task success or accuracy. No end-to-end robot latency is measured.",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    np.savez_compressed(
        out / "actions.npz",
        **{mode: np.concatenate(v) for mode, v in outputs.items()},
        noise=noise.cpu().numpy(),
    )
    print(
        json.dumps(
            {
                "report": str(out / "report.json"),
                "latency_ms": stats,
                "peak_allocated_gib": report["peak_allocated_gib"],
            },
            indent=2,
        ),
        flush=True,
    )
    return report


def validate_frozen_ffn_vjp(device):
    """Check shared frozen packing against the original contiguous training VJP."""
    from lerobot.policies.pi05.native_alignment.feed_forward import _Bf16FeedForward
    from lerobot.policies.pi05.native_alignment.inference_cache import inference_cache

    with torch.random.fork_rng(devices=[torch.device(device).index or 0]):
        torch.manual_seed(71)
        x = torch.randn(1, 50, 1024, device=device, dtype=torch.bfloat16).requires_grad_()
        weights = [
            torch.randn(*shape, device=device) * 0.02 for shape in ((4096, 1024), (4096, 1024), (1024, 4096))
        ]
        cotangent = torch.randn_like(x)
        # Trainable parameters select the audited original contiguous layout.
        original = _Bf16FeedForward.apply(x, *(w.requires_grad_() for w in weights))
        reference = torch.autograd.grad(original, x, cotangent)[0]
        for weight in weights:
            weight.requires_grad_(False)
        # The cache is enabled from no_grad, as it is in the real sampler.
        with torch.no_grad(), inference_cache(enabled=True), torch.enable_grad():
            actual = _Bf16FeedForward.apply(x, *weights)
            vjp = torch.autograd.grad(actual, x, cotangent)[0]
        torch.testing.assert_close(actual, original, rtol=0, atol=0)
        torch.testing.assert_close(vjp, reference, rtol=0, atol=0)
    return {"forward_max_abs_error": 0.0, "input_vjp_max_abs_error": 0.0}


def replay_service_path(runtime, samples, warmup):
    """Exercise service preprocessing, negotiation and cache in-process; no listener."""
    import pickle

    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.helpers import RemotePolicyConfig, TimedObservation
    from lerobot.async_inference.policy_server import PolicyServer
    from lerobot.policies.rtc.protocol import RTCRequest
    from lerobot.transport import services_pb2 as pb
    from linker_lerobot import diagnostics
    from linker_lerobot.scripts.pi05_service import raw_observation, recorded_features

    class Context:
        def peer(self):
            return "offline-recorded-replay"

        def set_trailing_metadata(self, metadata):
            self.metadata = dict(metadata)

    cfg = runtime.cfg
    service = PolicyServer(
        PolicyServerConfig(fps=cfg.service_fps, inference_latency=0), telemetry=diagnostics
    )
    service.policy, service.preprocessor, service.postprocessor = runtime.policy, runtime.pre, runtime.post
    service.policy_type, service.device = "pi05", cfg.device
    features = recorded_features(samples)
    service.lerobot_features = features
    service.actions_per_chunk = runtime.shape[1]
    service.rtc_ready, service.rtc_warmup_ms = True, warmup["p95_ms"]
    service.model_load_count = 1
    service.fixed_policy_setup = True
    spec = RemotePolicyConfig("pi05", "resident-replay", features, runtime.shape[1], cfg.device)
    service._policy_specs = spec
    from dataclasses import replace

    contexts, modes = [], []
    context = Context()
    options = RTCOptions(horizon=min(20, runtime.shape[1]))
    for mode in (False, True, False, True, False):
        service.Ready(pb.Empty(), context)
        chosen = replace(
            spec, rtc_options=options if mode else None, client_epoch="offline" if mode else None
        )
        service.SendPolicyInstructions(pb.PolicySetup(data=pickle.dumps(chosen)), context)
        if mode:
            assert context.metadata["rtc-mode"] == "on"
        parent = None
        for i in range(3):
            observed_ns = time.monotonic_ns()
            rtc_request = None
            if mode:
                rtc_request = RTCRequest(
                    "offline",
                    "recorded",
                    0,
                    0,
                    i,
                    observed_ns,
                    observed_ns + 1_000_000_000,
                    min(options.horizon - 2, int(np.ceil(warmup["p95_ms"] * cfg.service_fps / 1000)) + 3),
                    parent_id=parent.block_id if parent else None,
                    parent_start=(observed_ns - parent.observed_ns) // int(1e9 / cfg.service_fps)
                    if parent
                    else 0,
                )
            observed = TimedObservation(
                time.time(),
                i,
                raw_observation(samples, i % len(samples["task"])),
                must_go=True,
                rtc_context=rtc_request,
            )
            actions = service._predict_action_chunk(observed)
            assert all(torch.isfinite(a.action).all() for a in actions)
            if mode:
                info = actions[0].rtc_info
                info.validate(rtc_request, runtime.shape[1])
                if parent is not None and not info.applied:
                    raise AssertionError(f"Offline service RTC did not guide: {info.reason}")
                contexts.append(asdict(info))
                parent = rtc_request
            else:
                assert all(a.rtc_info is None for a in actions)
        modes.append("on" if mode else "off")
    assert service.model_load_count == 1 and service.policy is runtime.policy
    return {
        "modes": modes,
        "model_load_count": service.model_load_count,
        "guided_chunks": sum(info["applied"] for info in contexts),
        "requests": contexts,
    }
