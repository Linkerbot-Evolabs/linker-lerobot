"""Read-only SDK benchmark gate. Reports never constitute a motion approval."""

import json
import math
import time
from pathlib import Path

SCHEMA = "arm_trajectory_validation_benchmark_v1"


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def validate_report(path, profiles, *, now=None, boot=None):
    if not path:
        raise ValueError(
            "timed-cubic requires --trajectory-validation-report from the read-only SDK benchmark"
        )
    report = json.loads(Path(path).expanduser().read_text())
    age = (time.time() if now is None else now) - report.get("created_unix_s", 0)
    if (
        report.get("schema") != SCHEMA
        or bool(report.get("error"))
        or report.get("physical_driver") is not True
        or report.get("boot_id") != (boot_id() if boot is None else boot)
        or not 0 <= age <= 86400
    ):
        raise ValueError("SDK benchmark report must be from this host boot and within 24 hours")
    for side, profile in profiles.items():
        entry = report.get("arms", {}).get(side, {})
        latency = entry.get("rtt_p95_ms", math.inf)
        if (
            entry.get("profile_id") != profile
            or entry.get("samples", 0) < 30
            or entry.get("valid_count") != entry.get("samples")
            or not isinstance(latency, (int, float))
            or not math.isfinite(latency)
            or not 0 < latency <= 25
        ):
            raise ValueError(
                f"{side}: whole-curve SDK benchmark must have >=30 valid replies, matching profile and RTT P95 <=25ms"
            )
    return report
