"""Warm RTC capability without hardware or a live client session."""

import gc
import logging
import time
from dataclasses import asdict

import numpy as np
import torch

from lerobot.policies.rtc.protocol import RTC_PROTOCOL_VERSION, RTCOptions
from lerobot.policies.rtc.session import configure_policy_rtc


def warmup_rtc(policy, make_batch, postprocess, runs=3, *, mode="guided"):
    device = next(policy.parameters()).device
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    policy.requires_grad_(False)
    options = RTCOptions(horizon=min(20, policy.config.chunk_size), mode=mode)
    report = {
        "mode": mode,
        "training_max_delay": getattr(policy.config, "rtc_training_max_delay", 0),
        "protocol_version": RTC_PROTOCOL_VERSION,
        "ready": False,
        "error": None,
        "defaults": asdict(options),
        f"{mode}_warmups": 0,
    }

    def sync():
        if devices:
            torch.cuda.synchronize(device)

    timings = []
    # Added RTC warmup must not perturb the original off-mode noise sequence.
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        try:
            configure_policy_rtc(policy, None)
            previous = policy.predict_action_chunk(make_batch(0)).detach()
            configure_policy_rtc(policy, options)
            for i in range(runs + 1):
                sync()
                start = time.perf_counter()
                actions = policy.predict_action_chunk(
                    make_batch(i),
                    prev_chunk_left_over=previous,
                    inference_delay=min(2, options.horizon - 1, policy.config.rtc_training_max_delay)
                    if mode == "trained"
                    else min(2, options.horizon - 1),
                    execution_horizon=options.horizon,
                )
                processed = postprocess(actions)
                sync()
                if not torch.isfinite(processed).all():
                    raise ValueError("RTC warmup produced non-finite actions")
                previous = actions.detach()
                elapsed = (time.perf_counter() - start) * 1000
                # Cold kernel initialization must not become a permanent delay
                # floor that prevents all subsequent RTC requests from guiding.
                if i == 0:
                    report[f"cold_{mode}_ms"] = elapsed
                else:
                    timings.append(elapsed)
                report[f"{mode}_warmups"] += 1
            report.update(ready=True, p95_ms=float(np.percentile(timings, 95)), timings_ms=timings)
        except (RuntimeError, ValueError) as exc:
            logging.getLogger(__name__).exception("RTC %s warmup failed", mode)
            report["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            configure_policy_rtc(policy, None)
        # Only retain off-ready after failure if the original path still works.
        if not report["ready"]:
            gc.collect()
            if devices:
                torch.cuda.empty_cache()
            check = postprocess(policy.predict_action_chunk(make_batch(0)))
            sync()
            if not torch.isfinite(check).all():
                raise RuntimeError("Both RTC warmup and off-mode recovery failed")
    report["parameters_have_grad"] = any(p.grad is not None for p in policy.parameters())
    if report["parameters_have_grad"]:
        raise RuntimeError("RTC warmup accumulated parameter gradients")
    if devices:
        report.update(
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
        )
    return report
