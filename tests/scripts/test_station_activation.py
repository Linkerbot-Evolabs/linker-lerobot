"""Bootstrap re-execs into the station Conda env only when it should."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import station_activation  # noqa: E402


def make_station(tmp_path, monkeypatch, *, python=True):
    station = tmp_path / "station"
    (station / "poses").mkdir(parents=True)
    config = {
        "format": 1,
        "conda_base": str(tmp_path / "conda"),
        "environment": "capture",
        "workspace": str(tmp_path / "ws"),
        "data_root": str(tmp_path / "data"),
        "ros_domain": 37,
    }
    (station / "station.json").write_text(json.dumps(config))
    prefix = tmp_path / "conda" / "envs" / "capture"
    if python:
        (prefix / "bin").mkdir(parents=True)
        (prefix / "bin" / "python").symlink_to(sys.executable)
    return station, config


def run_activate(monkeypatch, argv):
    calls = []
    monkeypatch.setattr(station_activation.os, "execve", lambda *a: calls.append(a))
    station_activation.activate(argv)
    return calls


def test_station_resolved_from_profile(tmp_path, monkeypatch):
    station, _ = make_station(tmp_path, monkeypatch)
    profile = tmp_path / "deploy.json"
    profile.write_text(json.dumps({"station": str(station)}))
    assert station_activation.station_directory(["--profile", str(profile)]) == station.resolve()


def test_missing_station_is_silent_noop(monkeypatch):
    calls = run_activate(monkeypatch, ["entry.py", "--station", "/nonexistent/station"])
    assert calls == []


def test_missing_environment_python_is_noop(tmp_path, monkeypatch):
    station, _ = make_station(tmp_path, monkeypatch, python=False)
    calls = run_activate(monkeypatch, ["entry.py", "--station", str(station)])
    assert calls == []


def test_execs_through_station_environment(tmp_path, monkeypatch):
    station, config = make_station(tmp_path, monkeypatch)
    script = tmp_path / "entry.py"
    script.write_text("")
    calls = run_activate(monkeypatch, [str(script), "--station", str(station), "--dry-run"])
    assert len(calls) == 1
    path, argv, env = calls[0]
    assert path == "/bin/bash" and argv[0] == "bash"
    assert env["LINKER_CONDA_ENV"] == "capture"
    assert env["ROS_DOMAIN_ID"] == "37"
    assert env["LINKER_STATION_DIR"] == str(station.resolve())
    command = argv[2]
    assert "activate_linker.sh" in command
    assert str(tmp_path / "conda" / "envs" / "capture" / "bin" / "python") in command
    assert str(script.resolve()) in command


def test_already_active_is_noop(tmp_path, monkeypatch):
    station, _ = make_station(tmp_path, monkeypatch)
    python = tmp_path / "conda" / "envs" / "capture" / "bin" / "python"
    monkeypatch.setattr(station_activation.sys, "executable", str(python))
    monkeypatch.setattr(station_activation.sys, "prefix", str(python.parents[1]))
    calls = run_activate(monkeypatch, ["entry.py", "--station", str(station)])
    assert calls == []
