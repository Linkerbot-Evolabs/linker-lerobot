"""Exercise OS leases across processes; all paths and devices are isolated."""

import contextlib
import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from linker_lerobot import runtime_resources as runtime
from linker_lerobot.runtime_resources import ResourceBusy, RuntimeResources

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def manager(tmp_path, monkeypatch):
    value = RuntimeResources(tmp_path / "resources", scan=lambda: [])
    monkeypatch.setattr(runtime, "_manager", value)
    yield value
    assert value.references == 0


@contextlib.contextmanager
def holder(directory, mode):
    code = """
import sys
from linker_lerobot.runtime_resources import RuntimeResources
with RuntimeResources(sys.argv[1], scan=lambda: []).acquire(sys.argv[2], 'test child'):
    print('ready', flush=True)
    sys.stdin.read()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(directory), mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout.readline().strip() == "ready"
        yield process
    finally:
        process.communicate(timeout=5)
        assert process.returncode == 0


@pytest.mark.parametrize(
    "active,blocked", [("control", "compute"), ("compute", "control"), ("compute", "compute")]
)
def test_cross_process_exclusion_and_release(manager, active, blocked):
    with holder(manager.directory, active):
        assert manager.status()["mode"] == active
        with pytest.raises(ResourceBusy):
            manager.acquire(blocked)
        if active == "control":
            with manager.acquire("control"):
                assert manager.status()["control_allowed"]
    with manager.acquire(blocked):
        assert manager.status()["mode"] == blocked


def test_orphan_child_retains_open_file_lease(manager):
    lease = manager.acquire("compute")
    child = subprocess.Popen(
        [sys.executable, "-c", 'import sys; print("ready", flush=True); sys.stdin.read()'],
        pass_fds=manager.inherited_fds(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        lease.release()
        # Metadata is gone but the kernel lock remains authoritative.
        assert manager.status()["mode"] == "compute"
        with pytest.raises(ResourceBusy):
            manager.acquire("control")
    finally:
        child.communicate(timeout=5)
        lease.release()
    with manager.acquire("control"):
        pass


def test_crash_releases_lock_and_stale_metadata(manager):
    code = 'from linker_lerobot.runtime_resources import RuntimeResources; import os,sys; r=RuntimeResources(sys.argv[1],scan=lambda:[]); r.acquire("compute"); os._exit(17)'
    result = subprocess.run([sys.executable, "-c", code, str(manager.directory)], check=False)
    assert result.returncode == 17
    assert manager.status()["mode"] == "idle"
    assert manager.status()["holders"] == []
    with manager.acquire("control"):
        pass


def test_existing_legacy_driver_blocks_compute(tmp_path):
    manager = RuntimeResources(
        tmp_path / "leases", scan=lambda: [{"pid": os.getpid(), "mode": "control", "label": "legacy driver"}]
    )
    with pytest.raises(ResourceBusy):
        manager.acquire("compute")
    assert not manager.status()["compute_allowed"]


def test_jobs_reserve_queued_work_and_release_on_failure(manager, tmp_path):
    from linker_lerobot.web.jobs import JobRunner

    runner = JobRunner(tmp_path / "jobs", workers=1)
    started, finish = threading.Event(), threading.Event()

    def work(ctx):
        started.set()
        assert finish.wait(5)
        return os.getpriority(os.PRIO_PROCESS, threading.get_native_id())

    first = runner.submit("first", work)
    assert started.wait(5)
    second = runner.submit("second", lambda ctx: 1 / 0)
    try:
        assert second.status == "queued"
        assert manager.references == 2
        with pytest.raises(ResourceBusy):
            manager.acquire("control")
    finally:
        finish.set()
        runner._pool.shutdown(wait=True)
    assert first.status == "done" and first.result >= 10
    assert second.status == "failed"
    assert manager.status()["mode"] == "idle"
    with pytest.raises(RuntimeError, match="shutdown"):
        runner.submit("closed", lambda ctx: None)


def test_job_initialization_failure_cleans_both_reservations(manager, tmp_path, monkeypatch):
    from linker_lerobot.web import jobs

    runner = jobs.JobRunner(tmp_path / "jobs")
    cleaned = threading.Event()

    def fail(*args):
        raise OSError("disk unavailable")

    monkeypatch.setattr(jobs, "JobContext", fail)
    job = runner.submit("failed init", lambda ctx: pytest.fail("must not execute"), cleanup=cleaned.set)
    runner._pool.shutdown(wait=True)
    assert job.status == "failed" and cleaned.is_set()
    assert manager.references == 0


def test_http_conflict_precedes_collection_scan(manager, tmp_path):
    from fastapi.testclient import TestClient

    from linker_lerobot.web.app import create_app
    from linker_lerobot.web.deps import get_state

    with (
        TestClient(create_app(tmp_path / "data", mock=True)) as client,
        manager.acquire("control", "test driver"),
    ):
        response = client.post("/api/tasks/not-a-task/collection/generate", json={})
        assert response.status_code == 409
        assert "臂驱动" in response.json()["detail"]
        assert get_state().jobs.list() == []
        status = client.get("/api/runtime/resources").json()
        assert not status["compute_allowed"]


def test_baseline_guard_runs_before_old_package_import(manager, tmp_path):
    baseline = tmp_path / "baseline"
    package = baseline / "linker_lerobot"
    package.mkdir(parents=True)
    marker = tmp_path / "baseline-imported"
    (package / "__init__.py").write_text(f"from pathlib import Path; Path({str(marker)!r}).touch()")
    code = """
import importlib.util, sys, runpy
from pathlib import Path
root, directory, baseline = map(Path, sys.argv[1:])
sys.path.insert(0, str(root/'scripts'))
spec = importlib.util.spec_from_file_location('linker_lerobot.runtime_resources', root/'src/linker_lerobot/runtime_resources.py')
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module._manager = module.RuntimeResources(directory, scan=lambda: [])
sys.argv = ['benchmark', '--source-root', '/missing', '--report-root', '/missing', '--scenario', 'native', '--baseline-src', str(baseline)]
runpy.run_path(str(root/'scripts/benchmark_training_conversion.py'), run_name='__main__')
"""
    with manager.acquire("control"):
        result = subprocess.run(
            [sys.executable, "-c", code, str(ROOT), str(manager.directory), str(baseline)],
            capture_output=True,
            text=True,
        )
    assert result.returncode != 0 and "ResourceBusy" in result.stderr
    assert not marker.exists()


def test_realtime_probe_failure_is_actionable(monkeypatch):
    from linker_lerobot import realtime

    monkeypatch.setattr(realtime.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    with pytest.raises(RuntimeError, match="尚未连接或上电"):
        realtime.require_realtime()
    assert realtime.threads(999999999) == []


def test_real_startup_is_unconfigured_but_mock_remains_available(tmp_path):
    spec = importlib.util.spec_from_file_location("run_arm", ROOT / "scripts/run_arm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import yaml

    settings = yaml.safe_load((ROOT / "configs/hardware/arm.yaml").read_text())
    settings["urdf_path"] = str(ROOT / "src/linker_lerobot/assets/ar507_right_tcp.urdf")
    settings["arms"]["right"].update(remote_ip="192.0.2.10", local_ip="192.0.2.11")
    config = tmp_path / "arm.yaml"
    config.write_text(yaml.safe_dump(settings))
    _, real = module.build_spec(config)
    _, mock = module.build_spec(config, mock=True)
    settings = real["controller_manager"]["ros__parameters"]
    assert settings["thread_priority"] == 50
    assert settings["hardware_components_initial_state"]["unconfigured"]
    assert "hardware_components_initial_state" not in mock["controller_manager"]["ros__parameters"]


def test_simultaneous_control_and_compute_never_both_succeed(manager):
    code = """
import sys
from linker_lerobot.runtime_resources import RuntimeResources, ResourceBusy
r = RuntimeResources(sys.argv[1], scan=lambda: [])
print('ready', flush=True); sys.stdin.readline()
try:
    lease = r.acquire(sys.argv[2])
except ResourceBusy:
    print('busy', flush=True)
else:
    print('acquired', flush=True)
sys.stdin.read()
"""
    children = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(manager.directory), mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for mode in ("compute", "control")
    ]
    try:
        for child in children:
            assert child.stdout.readline().strip() == "ready"
        for child in children:
            child.stdin.write("\n")
            child.stdin.flush()
        assert sorted(child.stdout.readline().strip() for child in children) == ["acquired", "busy"]
    finally:
        for child in children:
            child.communicate(timeout=5)


def test_diagnostic_history_survives_session_disconnect():
    from linker_lerobot.robots.arm.validation_diagnostics import budget_failure, decode_validation
    from linker_lerobot.ros2.latest_cache import LatestCache
    from linker_lerobot.web.validation_monitor import ValidationMonitor

    detail = {
        "latched": "true",
        "budget_ms": "3",
        "last_overrun_wall_ms": "6.1",
        "last_overrun_cpu_ms": ".2",
        "overrun_count": "1",
    }
    message = SimpleNamespace(
        status=[
            SimpleNamespace(
                message="budget exceeded",
                values=[SimpleNamespace(key=key, value=value) for key, value in detail.items()],
            )
        ]
    )
    decoded = decode_validation(message)
    assert decoded["latched"] is True
    assert "6.100 ms" in budget_failure("right", decoded)
    monitor = ValidationMonitor.__new__(ValidationMonitor)
    monitor.caches = {"right": LatestCache()}
    monitor.caches["right"].put(decoded)
    assert monitor.snapshot()["right"]["last_overrun_wall_ms"] == 6.1


def test_exec_guard_can_call_guarded_library_again(manager):
    nested = 'from linker_lerobot import runtime_resources as r; import sys; r._manager=r.RuntimeResources(sys.argv[1],scan=lambda:[]); lease=r.compute_lease(); print(r.resources().status()["mode"]); lease.release()'
    launcher = """
from linker_lerobot import runtime_resources as r
import sys
path, nested = sys.argv[1:]
r._manager = r.RuntimeResources(path, scan=lambda: [])
sys.argv = ['guard', 'compute', '--', sys.executable, '-c', nested, path]
r.main()
"""
    result = subprocess.run(
        [sys.executable, "-c", launcher, str(manager.directory), nested], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "compute"
    assert manager.status()["mode"] == "idle"


def test_runtime_check_requires_actual_fifo_and_locked_memory(monkeypatch):
    from linker_lerobot import realtime

    monkeypatch.setattr(
        realtime, "threads", lambda pid: [{"tid": 12, "policy": os.SCHED_FIFO, "priority": 50}]
    )
    monkeypatch.setattr(realtime, "memory_locked_kib", lambda pid: 0)
    with pytest.raises(RuntimeError, match="不会激活硬件"):
        realtime.wait_controller_realtime(12345, timeout=0.001)
    monkeypatch.setattr(realtime, "memory_locked_kib", lambda pid: 128)
    assert realtime.wait_controller_realtime(12345)[0]["priority"] == 50


def test_activation_requires_success_and_actual_active_state():
    spec = importlib.util.spec_from_file_location(
        "activate_arm_hardware", ROOT / "scripts/activate_arm_hardware.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for ok, state in [(False, 3), (True, 2), (False, 2)]:
        with pytest.raises(RuntimeError, match="did not activate"):
            module.require_active(SimpleNamespace(ok=ok, state=SimpleNamespace(id=state)), "RightArmSystem")
    module.require_active(SimpleNamespace(ok=True, state=SimpleNamespace(id=3)), "RightArmSystem")


def test_live_pid_metadata_without_kernel_lease_does_not_block(manager):
    import json

    manager._directory()
    (manager.directory / f"owner-{os.getpid()}.json").write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "start": runtime.process_start(os.getpid()),
                "mode": "compute",
                "label": "stale exec",
            }
        )
    )
    assert manager.status()["mode"] == "idle"
    with manager.acquire("control"):
        pass
