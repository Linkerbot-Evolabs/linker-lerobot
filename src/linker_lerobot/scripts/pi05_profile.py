"""Decompose recorded PI05 inference without starting a service or robot session."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from unittest.mock import patch

from linker_lerobot.inference_profile import summarize_spans, summarize_trace


class Recorder:
    """Events on the model's stream; synchronize once after the entire prediction."""

    def __init__(self, torch, device, *, annotations=False):
        self.torch, self.device, self.annotations = torch, device, annotations
        self.stream = torch.cuda.current_stream(device)
        self.stack, self.rows = [], []

    @contextmanager
    def span(self, name):
        start, stop = (self.torch.cuda.Event(enable_timing=True) for _ in range(2))
        row = {"id": len(self.rows), "parent": self.stack[-1] if self.stack else None, "name": name}
        self.rows.append(row)
        self.stack.append(row["id"])
        scope = self.torch.profiler.record_function("pi05/" + name) if self.annotations else nullcontext()
        with scope:
            before = time.perf_counter_ns()
            start.record(self.stream)
            try:
                yield
            finally:
                stop.record(self.stream)
                row.update(cpu_ms=(time.perf_counter_ns() - before) / 1e6, events=(start, stop))
                assert self.stack.pop() == row["id"]

    def finish(self):
        self.torch.cuda.synchronize(self.device)
        rows = []
        for row in self.rows:
            events = row["events"]
            rows.append(
                {k: v for k, v in row.items() if k != "events"}
                | {"stream_ms": events[0].elapsed_time(events[1])}
            )
        return rows, summarize_spans(rows)


@contextmanager
def instrument(policy, recorder, *, operators=False):
    """Only bind this offline model instance; undo every wrapper even on failure."""
    core = policy.model
    pg = core.paligemma_with_expert
    from lerobot.policies.pi05.native_alignment import sampler

    def wrapper(function, name):
        @wraps(function)
        def call(*args, **kwargs):
            with recorder.span(name(*args, **kwargs) if callable(name) else name):
                return function(*args, **kwargs)

        return call

    with ExitStack() as stack:
        targets = [
            (policy, "_preprocess_images", "image_resize"),
            (core, "embed_prefix", "embed_prefix"),
            (pg, "embed_image", "vision_encoder"),
            (pg, "embed_language_tokens", "language_embedding"),
            (core, "denoise_step", "denoise_forward"),
            (core, "embed_suffix", "action_time_embedding"),
            (
                pg,
                "forward",
                lambda *a, **kw: "prefix_kv" if kw["inputs_embeds"][0] is not None else "expert_transformer",
            ),
            (sampler, "euler_integrate", "denoise_loop"),
            (recorder.torch.autograd, "grad", "rtc_input_vjp"),
        ]
        if core.rtc_processor is not None:
            targets.append((core.rtc_processor, "denoise_step", "rtc_step"))
        if operators:
            for layer in pg.gemma_expert.model.layers:
                targets.extend(
                    [(layer.self_attn, "forward", "expert_attention"), (layer.mlp, "forward", "expert_ffn")]
                )
        for owner, attribute, name in targets:
            stack.enter_context(patch.object(owner, attribute, wrapper(getattr(owner, attribute), name)))
        yield


def percentiles(values):
    import numpy as np

    return {
        "count": len(values),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "mean": float(np.mean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def gpu_status():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks.mem",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/tasks/durian/model.json"))
    p.add_argument("--output-dir", type=Path)
    p.add_argument(
        "--runs",
        type=int,
        default=30,
        help="Measured uninstrumented and event-instrumented runs per condition",
    )
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, nargs="+", default=[10, 5])
    p.add_argument("--rtc-horizon", type=int, default=30)
    p.add_argument("--rtc-delay", type=int, default=23)
    p.add_argument("--parent-start", type=int, default=20)
    p.add_argument("--skip-trace", action="store_true")
    return p


def run(args, output):
    import numpy as np
    import torch

    from lerobot.policies.rtc.protocol import RTCOptions
    from lerobot.policies.rtc.session import configure_policy_rtc
    from linker_lerobot.scripts.pi05_inference import (
        InferenceRuntime,
        hardware,
        prepare,
        read_observations,
        read_settings,
        sample_noise,
        sha256,
    )

    cfg = read_settings(args.config)
    # Profile the deployed arithmetic. Compilation is not silently toggled as a tuning experiment.
    if not cfg.native_alignment or cfg.compile_model:
        raise ValueError(
            "This profiler requires the deployed native_alignment=true, compile_model=false path"
        )
    cfg.num_inference_steps = 10
    cfg.session_config = None
    if (
        args.runs < 1
        or args.warmup < 1
        or any(s < 1 for s in args.steps)
        or len(set(args.steps)) != len(args.steps)
    ):
        raise ValueError("Require positive warmup/runs/unique step counts")
    if not args.parent_start >= 0 or not 0 <= args.rtc_delay <= args.rtc_horizon - 2:
        raise ValueError("Invalid RTC prefix budget")
    machine = hardware(cfg)
    status_before = gpu_status()
    model, tokenizer, data, hashes = prepare(cfg, offline=True)
    samples = read_observations(cfg, data)
    np.savez_compressed(output / "observations.npz", **samples)
    hashes["fixed_observations.npz"] = sha256(output / "observations.npz")
    root = Path(__file__).resolve().parents[3]
    sources = {
        str(p.relative_to(root)): sha256(p)
        for sub in ["src/lerobot/policies/pi05", "src/lerobot/policies/rtc"]
        for p in (root / sub).rglob("*.py")
    }
    sources.update(
        {
            str(Path(__file__).relative_to(root)): sha256(Path(__file__)),
            "src/linker_lerobot/inference_profile.py": sha256(
                root / "src/linker_lerobot/inference_profile.py"
            ),
        }
    )
    write_json(
        output / "provenance.json",
        {
            "settings": asdict(cfg),
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "hardware": machine,
            "assets": hashes,
            "source_sha256": sources,
            "gpu_before": status_before,
            "fixture_scope": "Recorded dataset observations; not images from the six diagnostic trials, which did not save images.",
        },
    )
    runtime = InferenceRuntime(cfg, model, tokenizer)
    runtime.validate(samples)
    policy = runtime.policy
    policy.requires_grad_(False)
    if args.parent_start + args.rtc_horizon > runtime.shape[1]:
        raise ValueError("Parent slice exceeds trained action chunk")
    options = RTCOptions(horizon=args.rtc_horizon, guidance_weight=1.0, prefix_schedule="EXP", mode="guided")
    options.validate(runtime.shape[1])
    count = len(samples["task"])
    noise = sample_noise(cfg, count, *runtime.noise_shape[1:]).to(cfg.device)
    observations = [
        {
            **{k: torch.from_numpy(v[i].copy()) for k, v in samples.items() if k.startswith("observation.")},
            "task": str(samples["task"][i]),
        }
        for i in range(count)
    ]
    prefixes = [None] * count
    parameters = [(n, p.data_ptr(), p._version) for n, p in policy.named_parameters()]

    def predict(sample, steps, guided, *, detail=False, annotations=False):
        policy.config.num_inference_steps = steps
        configure_policy_rtc(policy, options if guided else None)
        recorder = Recorder(torch, cfg.device, annotations=annotations)
        kwargs = (
            {
                "prev_chunk_left_over": prefixes[sample],
                "inference_delay": args.rtc_delay,
                "execution_horizon": args.rtc_horizon,
            }
            if guided
            else {}
        )
        torch.cuda.synchronize(cfg.device)
        with (
            torch.no_grad(),
            instrument(policy, recorder, operators=annotations) if detail else nullcontext(),
        ):
            with recorder.span("pipeline"):
                with recorder.span("preprocess"):
                    batch = runtime.pre(observations[sample])
                with recorder.span("model"):
                    raw = policy.predict_action_chunk(
                        batch, noise=noise[sample : sample + 1].clone(), **kwargs
                    )
                with recorder.span("postprocess"):
                    action = runtime.post(raw.clone())
            spans, timing = recorder.finish()
        if raw.requires_grad or any(p.grad is not None for p in policy.parameters()):
            raise AssertionError("Profiling retained parameter/action gradients")
        if tuple(action.shape) != runtime.shape or not torch.isfinite(action).all():
            raise AssertionError("Invalid action output")
        return raw.detach(), action.float().cpu().numpy(), spans, timing

    print("Loaded one frozen model; generating fixed normalized predecessor prefixes", flush=True)
    # A fixed 10-step parent is shared by all child conditions. No rolling outputs or timing-dependent RTC budget.
    normalized = []
    for i in range(count):
        raw, _, _, _ = predict(i, 10, False)
        normalized.append(raw.clone())
    for i in range(count):
        prefixes[i] = normalized[(i - 1) % count][
            :, args.parent_start : args.parent_start + args.rtc_horizon
        ].clone()
    np.savez_compressed(
        output / "fixed-noise-prefixes.npz",
        noise=noise.cpu().numpy(),
        prefixes=np.concatenate([p.cpu().numpy() for p in prefixes]),
    )
    modes = [(steps, guided) for steps in args.steps for guided in [False, True]]
    references = {}
    for steps, guided in modes:
        label = f"steps{steps}-rtc{'on' if guided else 'off'}"
        for i in range(max(count, args.warmup)):
            _, action, _, _ = predict(i % count, steps, guided)
            references[(steps, guided, i % count)] = action.copy()
        print(f"Warmed {label}", flush=True)
    measurements = []
    rng = np.random.default_rng(cfg.seed)
    for trial in range(args.runs):
        # Balance ordering and retain three fixed input identities in every condition.
        for mode_index in rng.permutation(len(modes)):
            steps, guided = modes[mode_index]
            sample = trial % count
            for detail in [False, True] if trial % 2 == 0 else [True, False]:
                _, action, spans, timing = predict(sample, steps, guided, detail=detail)
                reference = references[(steps, guided, sample)]
                if not np.array_equal(action, reference):
                    raise AssertionError(
                        f"Timing changed output: steps={steps}, guided={guided}, sample={sample}, max={abs(action - reference).max()}"
                    )
                measurements.append(
                    {
                        "trial": trial,
                        "sample": sample,
                        "steps": steps,
                        "guided": guided,
                        "detail": detail,
                        "timing": timing,
                        "spans": spans if detail else [],
                    }
                )
        if trial % 3 == 2 or trial == args.runs - 1:
            write_json(output / "measurements.json", measurements)
            print(f"Paired runs {trial + 1}/{args.runs}; all outputs bitwise unchanged", flush=True)
    summaries = {}
    for steps, guided in modes:
        label = f"steps{steps}-rtc{'on' if guided else 'off'}"
        groups = {}
        for detail in [False, True]:
            entries = [
                r
                for r in measurements
                if r["steps"] == steps and r["guided"] == guided and r["detail"] == detail
            ]
            stages = defaultdict(lambda: defaultdict(list))
            for entry in entries:
                for name, values in entry["timing"].items():
                    for metric, value in values.items():
                        stages[name][metric].append(value)
            groups["detailed" if detail else "baseline"] = {
                name: {metric: percentiles(values) for metric, values in metrics.items()}
                for name, metrics in stages.items()
            }
        groups["model_instrumentation_overhead_percent"] = 100 * (
            groups["detailed"]["model"]["stream_ms"]["p50"] / groups["baseline"]["model"]["stream_ms"]["p50"]
            - 1
        )
        summaries[label] = groups
    write_json(output / "stages.json", summaries)
    trace_reports = {}
    if not args.skip_trace:
        for steps, guided in modes:
            label = f"steps{steps}-rtc{'on' if guided else 'off'}"
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            ) as prof:
                _, action, _, timing = predict(0, steps, guided, detail=True, annotations=True)
            np.testing.assert_array_equal(action, references[(steps, guided, 0)])
            path = output / f"{label}-trace.json"
            prof.export_chrome_trace(str(path))
            events = json.loads(path.read_text())["traceEvents"]
            trace_reports[label] = summarize_trace(events) | {"instrumented_timing": timing}
            ops = []
            for event in prof.key_averages():
                ops.append(
                    {
                        "name": event.key,
                        "count": event.count,
                        "self_cpu_ms": event.self_cpu_time_total / 1000,
                        "self_device_ms": getattr(event, "self_device_time_total", 0) / 1000,
                        "total_device_ms": getattr(event, "device_time_total", 0) / 1000,
                    }
                )
            write_json(
                output / f"{label}-operators.json",
                sorted(ops, key=lambda e: e["self_device_ms"], reverse=True),
            )
            print(f"Captured {label}: {trace_reports[label]['kernel_count']} CUDA kernels", flush=True)
            # CPU operator tracing materially perturbs Python launch latency. Record a
            # second CUDA-only pass with just the four coarse event scopes.
            predict(0, steps, guided)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            ) as device_prof:
                _, action, _, device_timing = predict(0, steps, guided)
            np.testing.assert_array_equal(action, references[(steps, guided, 0)])
            device_path = output / f"{label}-cuda-trace.json"
            device_prof.export_chrome_trace(str(device_path))
            device_events = json.loads(device_path.read_text())["traceEvents"]
            trace_reports[label]["cuda_only"] = summarize_trace(device_events) | {
                "instrumented_timing": device_timing,
                "model_overhead_vs_baseline_percent": 100
                * (
                    device_timing["model"]["stream_ms"]
                    / summaries[label]["baseline"]["model"]["stream_ms"]["p50"]
                    - 1
                ),
            }
            del events, device_events, prof, device_prof

    if parameters != [(n, p.data_ptr(), p._version) for n, p in policy.named_parameters()]:
        raise AssertionError("Model parameters changed")
    hashes_after = {f: sha256(root / f) for f in sources}
    if hashes_after != sources:
        raise RuntimeError(
            "Model/profiler source changed during capture; repeat with a stable source snapshot"
        )
    report = {
        "scope": "Offline fixed recorded observations; no robot, ROS node, RPC listener or motion",
        "model_contract": runtime.contract,
        "conditions": summaries,
        "traces": trace_reports,
        "actions_bitwise_unchanged": True,
        "parameter_versions_unchanged": True,
        "model_load_count": 1,
        "model_load_seconds": runtime.load_seconds,
        "gpu_after": gpu_status(),
        "memory": runtime.memory_report(),
        "limitations": [
            "CUDA event intervals include stream waiting and host launch gaps; not pure kernel execution.",
            "Stage inclusive times are nested; use self_stream_ms or disjoint stages, never sum parent and child.",
            "CUPTI trace overhead is excluded from baseline timing and may increase apparent GPU gaps.",
            "Fixed recorded predecessors are performance fixtures, not physical RTC receipts or task acceptance.",
            "No inference setting or model parameter was changed in the deployed configuration files.",
        ],
    }
    write_json(output / "report.json", report)
    print(
        json.dumps(
            {
                "output": str(output),
                "model_p50_ms": {k: v["baseline"]["model"]["stream_ms"]["p50"] for k, v in summaries.items()},
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
    )
    output = args.output_dir or Path("outputs/pi05-profile") / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        return run(args, output)
    except BaseException as error:
        write_json(output / "failure.json", {"type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
