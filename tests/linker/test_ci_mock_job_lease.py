"""Exercise the actual global lock handoff while pytest keeps the physical lease open."""

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_direct_exec_jobs_reenter_global_lease_and_reject_real_control(
    _isolated_mock_runtime_under_ci_compute, monkeypatch, tmp_path
):
    inherited = _isolated_mock_runtime_under_ci_compute
    if inherited.get("LINKER_RUNTIME_OWNER_PID") != str(os.getpid()):
        pytest.skip("Run ci_run -> runtime_resources compute -> pytest to exercise same-PID inheritance")
    from linker_lerobot import runtime_resources

    for name, value in inherited.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(runtime_resources, "_manager", None)
    spec = importlib.util.spec_from_file_location(
        "ci_mock_lease", ROOT / "scripts/check_ci_mock_job_lease.py"
    )
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    report = probe.check(tmp_path / "jobs")
    assert report["nested_compute_reentered"]
    assert report["independent_control_blocked"]
    assert report["base_lease_still_open"]
    # The fixture's isolated manager never closes the original inherited FD.
    os.fstat(int(inherited["LINKER_RUNTIME_LEASE_FD"]))
