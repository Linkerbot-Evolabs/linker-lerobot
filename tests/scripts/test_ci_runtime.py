"""Exercise host serialization with actual competing processes and listening sockets."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci_run.py"


@pytest.fixture(autouse=True)
def _clear_parent_runtime(monkeypatch):
    for variable in ("LINKER_E2E_PORT", "LINKER_E2E_DATA_ROOT", "E2E_OUTPUT_DIR"):
        monkeypatch.delenv(variable, raising=False)


def _command(lock, code, timeout="5"):
    return [
        sys.executable,
        str(SCRIPT),
        "--lock-file",
        str(lock),
        "--lock-timeout",
        timeout,
        "--",
        sys.executable,
        "-u",
        "-c",
        code,
    ]


def test_ci_lock_prevents_concurrent_runtime_and_releases_on_exit(tmp_path):
    lock = tmp_path / "host.lock"
    code = "import sys; print('LOCKED', flush=True); sys.stdin.readline()"
    first = subprocess.Popen(_command(lock, code), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert first.stdout is not None
        while first.stdout.readline().strip() != "LOCKED":
            assert first.poll() is None
        blocked = subprocess.run(
            _command(lock, "raise AssertionError('overlap')", timeout="0.1"),
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert blocked.returncode == 1
        assert "Timed out waiting" in blocked.stderr
        first.communicate("release\n", timeout=5)
        assert first.returncode == 0
        next_job = subprocess.run(
            _command(lock, "print('second')"), capture_output=True, text=True, timeout=5
        )
        assert next_job.returncode == 0, next_job.stderr
        assert "second" in next_job.stdout
    finally:
        if first.poll() is None:
            first.kill()
            first.wait()


def test_ci_config_is_passed_to_child_and_nonzero_status_preserved(tmp_path):
    code = """import json, os, socket
with socket.socket() as sock:
    sock.bind(('127.0.0.1', int(os.environ['LINKER_E2E_PORT'])))
    print(json.dumps({key: os.environ[key] for key in ('ROS_DOMAIN_ID', 'LINKER_TEST_ROS_DOMAIN_ID', 'LINKER_MOCK_ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'E2E_OUTPUT_DIR', 'LINKER_E2E_DATA_ROOT')}))
raise SystemExit(23)
"""
    run = subprocess.run(_command(tmp_path / "host.lock", code), capture_output=True, text=True, timeout=5)
    assert run.returncode == 23
    config = json.loads(run.stdout.splitlines()[-1])
    assert config["ROS_DOMAIN_ID"] == config["LINKER_TEST_ROS_DOMAIN_ID"]
    assert config["ROS_DOMAIN_ID"] != config["LINKER_MOCK_ROS_DOMAIN_ID"]
    assert config["ROS_LOCALHOST_ONLY"] == "1"
    assert not Path(config["E2E_OUTPUT_DIR"]).parent.exists()


def test_ci_cancellation_releases_lock_and_terminates_child(tmp_path):
    code = "import os, time; print('PID=' + str(os.getpid()), flush=True); time.sleep(60)"
    proc = subprocess.Popen(_command(tmp_path / "host.lock", code), stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline().strip()
            if line.startswith("PID="):
                child_pid = int(line[4:])
                break
            assert proc.poll() is None
        proc.terminate()
        assert proc.wait(timeout=7) == 143
        assert not Path(f"/proc/{child_pid}").exists()
        result = subprocess.run(_command(tmp_path / "host.lock", "pass"), capture_output=True, timeout=5)
        assert result.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
