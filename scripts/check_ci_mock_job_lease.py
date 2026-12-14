#!/usr/bin/env python3
"""Prove UI-style Jobs can reenter an exec-owned compute lease without allowing control.

Run under ci_run, then runtime_resources.py compute. No robot or web listener is
started; this exercises the same production JobRunner used by the mock workbench.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def check(log_directory: Path) -> dict:
    from linker_lerobot import runtime_resources as resources
    from linker_lerobot.web.jobs import JobRunner

    if (
        os.environ.get("LINKER_RUNTIME_OWNER_PID") != str(os.getpid())
        or os.environ.get("LINKER_RUNTIME_LEASE_MODE") != "compute"
    ):
        raise RuntimeError("This probe must be exec'd directly by runtime_resources.py compute")
    manager = resources.resources()
    if manager.mode != "compute" or manager.references != 1:
        raise RuntimeError("Expected the inherited global compute lease")
    original_fd = manager.fd
    runner = JobRunner(log_directory, workers=1)
    try:

        def work(context):
            with resources.compute_lease("nested job library operation"):
                context.log("Job and guarded library reentered the same global compute lease")
                return {"pid": os.getpid(), "mode": resources.resources().mode}

        job = runner.submit("ci-lease-proof", work)
    finally:
        runner._pool.shutdown(wait=True)
    if job.status != "done" or job.result != {"pid": os.getpid(), "mode": "compute"}:
        raise RuntimeError(f"Mock job failed to reenter the global compute lease: {job.error}")
    child = r"""
from linker_lerobot.runtime_resources import RuntimeResources, ResourceBusy
try:
    lease = RuntimeResources().acquire("control", "CI must reject this real-control attempt")
except ResourceBusy:
    print("control-blocked")
else:
    lease.release()
    raise SystemExit("ERROR: global compute protection was bypassed")
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", child], capture_output=True, text=True, timeout=10, check=True
    )
    if result.stdout.strip() != "control-blocked":
        raise RuntimeError("The independent control process was not rejected")
    if manager.references != 1 or manager.fd != original_fd:
        raise RuntimeError("Job cleanup changed the UI's base compute lease")
    os.fstat(original_fd)
    return {
        "ok": True,
        "job_status": job.status,
        "nested_compute_reentered": True,
        "independent_control_blocked": True,
        "lease_owner_pid": os.getpid(),
        "base_lease_still_open": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(check(args.logs), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
