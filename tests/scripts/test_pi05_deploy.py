"""Launcher regressions use temporary configs and CPU stand-ins; never start devices."""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import pi05_deploy as deploy  # noqa: E402

from linker_lerobot.policy_cli import apply_session_overrides  # noqa: E402


@pytest.fixture
def profile(tmp_path):
    station = tmp_path / "station with spaces"
    (station / "poses").mkdir(parents=True)
    (station / "station.json").write_text(
        json.dumps(
            {
                "format": 1,
                "conda_base": str(tmp_path / "conda"),
                "environment": "capture",
                "workspace": str(tmp_path / "ws"),
                "ros_domain": 89,
                "data_root": str(tmp_path / "data"),
                "ui_port": 9999,
            }
        )
    )
    (station / "preset.json").write_text("{}")
    pose = tmp_path / "initial pose.json"
    pose.write_text("{}")
    source = tmp_path / "profile.json"
    source.write_text(
        json.dumps(
            {
                "station": str(station),
                "model_env": "model",
                "policy_config": "session.json",
                "service_config": "service.json",
                "pose_file": str(pose),
            }
        )
    )
    (tmp_path / "session.json").write_text(
        json.dumps(
            {
                "duration_s": 60,
                "output_dir": "reports",
                "policy": {
                    "checkpoint": "checkpoint",
                    "dataset_info": "dataset/meta/info.json",
                    "tokenizer": "tokens",
                    "device": "cuda",
                    "dtype": "bfloat16",
                    "task": "old",
                    "chunk_steps": 50,
                    "refresh_steps": 2,
                    "max_observation_age_s": 1.0,
                    "request_timeout_s": 10,
                },
            }
        )
    )
    (tmp_path / "service.json").write_text(
        json.dumps(
            {
                "checkpoint_path": "checkpoint",
                "tokenizer_path": "tokens",
                "dataset_root": "dataset",
                "device": "cuda",
                "dtype": "bfloat16",
                "service_port": 8081,
            }
        )
    )
    return source


def args_for(profile, *options):
    return deploy.build_parser().parse_args(["run", "--profile", str(profile), *options])


def launcher(profile, monkeypatch, tmp_path, *options):
    args = args_for(profile, *options)
    plan = deploy.read_plan(args)
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    return deploy.Launcher(args, plan)


def test_overrides_are_resolved_for_both_sides_without_editing_sources(profile):
    before = {p: p.read_bytes() for p in profile.parent.rglob("*.json")}
    args = args_for(
        profile,
        "--duration",
        "12",
        "--max-age",
        ".4",
        "--chunk-steps",
        "30",
        "--refresh-steps",
        "3",
        "--port",
        "8093",
        "--request-timeout",
        "8",
        "--task",
        "place `literal` $(literal)\nitem",
    )
    plan = deploy.read_plan(args)
    session, service = plan["session"], plan["service"]
    assert session["duration_s"] == 12
    assert session["policy"]["max_observation_age_s"] == 0.4
    assert session["policy"]["chunk_steps"] == 30 and session["policy"]["refresh_steps"] == 3
    assert "num_inference_steps" not in service
    assert session["policy"]["server_address"] == "127.0.0.1:8093"
    assert session["policy"]["request_timeout_s"] == 8
    assert "model_env" not in plan
    assert plan["model_settings"].startswith("Inherited")
    assert Path(session["policy"]["checkpoint"]) == profile.parent / "checkpoint"
    assert Path(service["tokenizer_path"]) == profile.parent / "tokens"
    assert session["policy"]["task"] == args.task
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--duration", "0"),
        ("--duration", "nan"),
        ("--max-age", "-1"),
        ("--denoise-steps", "0"),
        ("--chunk-steps", "1.5"),
    ],
)
def test_bad_cli_numbers_rejected_without_start(profile, flag, value):
    with pytest.raises(SystemExit):
        args_for(profile, flag, value)


def test_invalid_refresh_and_combined_pose_rejected(profile):
    with pytest.raises(ValueError, match="refresh_steps"):
        deploy.read_plan(args_for(profile, "--chunk-steps", "1", "--refresh-steps", "2"))
    with pytest.raises(SystemExit):
        args_for(profile, "--restore-pose")


def test_dry_run_never_spawns_or_opens_network(profile, monkeypatch, capsys):
    monkeypatch.setattr(deploy.subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    monkeypatch.setattr(deploy, "urlopen", lambda *a, **k: pytest.fail("must not contact UI"))
    monkeypatch.setattr(deploy, "workstation_lock", lambda *a: pytest.fail("dry run must not create lock"))
    assert deploy.main(["model", "--profile", str(profile), "--dry-run", "--denoise-steps", "4"]) == 0
    assert json.loads(capsys.readouterr().out)["service"]["num_inference_steps"] == 4


def test_motion_permission_checked_before_any_child(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path)
    monkeypatch.setattr(app, "prepare", lambda: pytest.fail("must not prepare"))
    monkeypatch.setattr(app, "check_other_writer", lambda: pytest.fail("must not contact services"))
    with pytest.raises(ValueError, match="allow-motion"):
        app.execute()
    assert not app.owned


@pytest.mark.parametrize("fail_at", [None, "connect_model", "wait_sensors"])
def test_inference_only_starts_client(profile, monkeypatch, tmp_path, fail_at):
    app = launcher(profile, monkeypatch, tmp_path, "--allow-motion")
    calls = []
    for name in ["check_other_writer", "connect_model", "wait_sensors"]:

        def step(*a, label=name, **kw):
            calls.append(label)
            if label == fail_at:
                raise RuntimeError("injected " + label)

        monkeypatch.setattr(app, name, step)

    def require(names, *, require_running=False):
        assert names == ("arm", "hand", "cameras") and require_running
        calls.append("require_components")
        return []

    monkeypatch.setattr(app, "driver_plan", require)
    monkeypatch.setattr(app, "start_drivers", lambda *a: pytest.fail("inference must not start drivers/Pico"))
    monkeypatch.setattr(app, "restore", lambda *a: pytest.fail("inference must not restore pose"))
    monkeypatch.setattr(app, "start_model", lambda *a: pytest.fail("client must not start a model"))
    monkeypatch.setattr(app, "prepare", lambda *a: pytest.fail("client must not prepare/load model assets"))
    monkeypatch.setattr(app, "capture", lambda command, **kw: calls.append(command))
    if fail_at:
        with pytest.raises(RuntimeError, match="injected"):
            app.execute()
        assert "run" not in calls
    else:
        app.execute()
        assert calls == [
            "check_other_writer",
            "require_components",
            "connect_model",
            "check",
            "wait_sensors",
            "run",
        ]


@pytest.mark.parametrize("command", ["run", "shadow"])
def test_skip_preflight_skips_check_and_sensors(profile, monkeypatch, tmp_path, command):
    app = launcher(profile, monkeypatch, tmp_path, "--allow-motion", "--skip-check", "--skip-sensors")
    app.args.command = command
    calls = []
    monkeypatch.setattr(app, "check_other_writer", lambda: calls.append("check_other_writer"))
    monkeypatch.setattr(app, "connect_model", lambda: calls.append("connect_model"))
    monkeypatch.setattr(app, "driver_plan", lambda *a, **kw: [])
    monkeypatch.setattr(app, "wait_sensors", lambda: pytest.fail("preflight must be skipped"))
    monkeypatch.setattr(app, "capture", lambda name, **kw: calls.append(name))
    app.execute()
    assert calls == ["check_other_writer", "connect_model", command]


@pytest.mark.parametrize("command", ["run", "shadow"])
def test_skip_sensors_starts_client_without_preflight(profile, monkeypatch, tmp_path, command):
    app = launcher(profile, monkeypatch, tmp_path, "--allow-motion")
    app.args.command = command
    app.args.skip_sensors = True
    calls = []
    monkeypatch.setattr(app, "check_other_writer", lambda: calls.append("check_other_writer"))
    monkeypatch.setattr(app, "connect_model", lambda: calls.append("connect_model"))
    monkeypatch.setattr(app, "driver_plan", lambda *a, **kw: [])
    monkeypatch.setattr(app, "wait_sensors", lambda: pytest.fail("sensor preflight must be skipped"))
    monkeypatch.setattr(app, "capture", lambda name, **kw: calls.append(name))
    app.execute()
    assert calls == ["check_other_writer", "connect_model", "check", command]


@pytest.mark.parametrize("rtc", ["off", "on"])
@pytest.mark.parametrize("pico_running", [False, True])
def test_inference_never_tracks_pico_process(profile, monkeypatch, tmp_path, rtc, pico_running):
    app = launcher(profile, monkeypatch, tmp_path, "--allow-motion", "--rtc", rtc)
    drivers = {"arm": 101, "hand": 102, "cameras": 103}
    running = {**drivers, **({"pico": 104} if pico_running else {})}
    inspected = []
    captured = []

    def processes(name, config):
        inspected.append(name)
        return [(running[name], "fixture")] if name in running else []

    monkeypatch.setattr(deploy.deployment, "component_processes", processes)
    monkeypatch.setattr(deploy, "owned_by_station", lambda *a: True)
    monkeypatch.setattr(
        deploy, "process_stat", lambda pid: {"start": "original"} if pid in running.values() else None
    )
    monkeypatch.setattr(app, "check_other_writer", lambda: None)
    monkeypatch.setattr(app, "connect_model", lambda: None)
    monkeypatch.setattr(app, "wait_sensors", app.check_services)
    monkeypatch.setattr(app, "capture", lambda command, **kw: captured.append(command))
    monkeypatch.setattr(app, "spawn", lambda *a, **kw: pytest.fail("must not start devices"))
    app.execute()
    assert inspected == ["arm", "hand", "cameras"]
    assert set(app.dependencies) == set(drivers.values())
    assert captured == ["check", "run"]
    running.pop("pico", None)
    app.check_services()  # Losing an unrelated Pico process must not stop inference.
    assert not app.owned


@pytest.mark.parametrize("missing", ["arm", "hand", "cameras"])
def test_inference_still_requires_each_hardware_driver(profile, monkeypatch, tmp_path, missing):
    app = launcher(profile, monkeypatch, tmp_path, "--allow-motion")
    monkeypatch.setattr(app, "check_other_writer", lambda: None)
    monkeypatch.setattr(
        deploy.deployment,
        "component_processes",
        lambda name, cfg: [] if name == missing else [(123, "fixture")],
    )
    monkeypatch.setattr(deploy, "owned_by_station", lambda *a: True)
    monkeypatch.setattr(deploy, "process_stat", lambda pid: {"start": "original"})
    monkeypatch.setattr(app, "connect_model", lambda: pytest.fail("missing driver must block startup"))
    with pytest.raises(RuntimeError, match=f"start_policy_{missing}.py"):
        app.execute()


def test_reuses_only_proven_station_drivers(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path, "--allow-motion")
    monkeypatch.setattr(deploy.deployment, "component_processes", lambda *a: [(111, "driver")])
    monkeypatch.setattr(deploy, "owned_by_station", lambda *a: False)
    with pytest.raises(RuntimeError, match="其他站点"):
        app.driver_plan(("arm", "hand", "cameras", "pico"))
    assert not app.owned
    monkeypatch.setattr(deploy, "owned_by_station", lambda *a: True)
    monkeypatch.setattr(deploy, "process_stat", lambda pid: {"start": "test"})
    assert app.driver_plan(("arm", "hand", "cameras", "pico")) == [] and not app.owned


def test_activation_quotes_paths_and_keeps_environments_separate(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/wrong/python")
    command, env = app.capture_command(["script with spaces.py", "--task", "$(do_not_run)"])
    assert "'script with spaces.py'" in command[-1]
    assert "'$(do_not_run)'" in command[-1]
    assert "PYTHONPATH" not in env
    assert env["ROS_DOMAIN_ID"] == "89" and env["HF_HUB_OFFLINE"] == "1"


def test_cleanup_stops_owned_standins_and_leaves_external_process(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path)
    external = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    owned = app.spawn("client-run", [sys.executable, "-c", "import time; time.sleep(30)"], dict(os.environ))
    try:
        time.sleep(0.1)
        app.cleanup()
        assert owned.poll() is not None
        assert external.poll() is None
    finally:
        external.terminate()
        external.wait(timeout=3)
        if owned.poll() is None:
            owned.terminate()
            owned.wait(timeout=3)


def test_lock_excludes_second_launcher_and_releases(monkeypatch, tmp_path):
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    with (
        deploy.workstation_lock(89),
        pytest.raises(RuntimeError, match="已有部署入口"),
        deploy.workstation_lock(89),
    ):
        pytest.fail("second launcher acquired lock")

    with deploy.workstation_lock(89):
        pass


def test_original_run_policy_cli_override_dispatch(monkeypatch, tmp_path):
    from linker_lerobot.scripts import policy_session

    source = {"duration_s": 60, "policy": {"chunk_steps": 50, "refresh_steps": 2, "max_observation_age_s": 1}}
    path = tmp_path / "original.json"
    path.write_text(json.dumps(source))
    calls = []
    monkeypatch.setattr(
        sys, "argv", ["run_policy.py", "run", "--config", str(path), "--duration", "15", "--max-age", ".5"]
    )
    monkeypatch.setattr(policy_session, "execute", lambda command, cfg: calls.append((command, cfg)))
    policy_session.main()
    assert calls[0][0] == "run" and calls[0][1]["duration_s"] == 15
    assert calls[0][1]["policy"]["max_observation_age_s"] == 0.5
    assert json.loads(path.read_text()) == source


def test_override_helper_does_not_mutate_nested_source():
    source = {"duration_s": 60, "policy": {"chunk_steps": 50, "refresh_steps": 2}}
    original = copy.deepcopy(source)
    result = apply_session_overrides(source, argparse.Namespace(chunk_steps=20))
    assert result["policy"]["chunk_steps"] == 20 and source == original


def test_main_failure_runs_cleanup_and_records_failure(profile, monkeypatch, tmp_path):
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    cleaned = []

    def fail(self):
        raise RuntimeError("injected startup failure")

    monkeypatch.setattr(deploy.Launcher, "execute", fail)
    monkeypatch.setattr(deploy.Launcher, "cleanup", lambda self: cleaned.append(self.out))
    with pytest.raises(RuntimeError, match="injected"):
        deploy.main(["run", "--profile", str(profile), "--allow-motion"])
    assert len(cleaned) == 1
    report = json.loads((cleaned[0] / "result.json").read_text())
    assert not report["success"] and "injected" in report["error"]


def test_ready_report_rejects_reused_pid_and_different_code(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path)
    resolved = tmp_path / "session.resolved.json"
    resolved.write_text(json.dumps(app.plan["session"]))
    app.resolved = {"session_config": str(resolved)}
    report_path = tmp_path / "outputs/pi05-service/test/server.json"
    report_path.parent.mkdir(parents=True)
    report = {
        "state": "ready",
        "pid": 1234,
        "process_start_ticks": "old",
        "address": "127.0.0.1:8081",
        "checkpoint_path": app.plan["session"]["policy"]["checkpoint"],
        "server_source_sha256": "current",
        "model_source_sha256": "current",
        "fixed_policy_setup": True,
        "settings": {"checkpoint_path": app.plan["service"]["checkpoint_path"]},
    }
    monkeypatch.setattr(deploy, "process_stat", lambda pid: {"start": "new"})
    monkeypatch.setattr(deploy.deployment, "sha", lambda path: "current")
    report_path.write_text(json.dumps(report))
    assert app.ready_report() is None
    report["process_start_ticks"] = "new"
    report["server_source_sha256"] = "stale"
    report_path.write_text(json.dumps(report))
    assert app.ready_report() is None
    report["server_source_sha256"] = "current"
    report_path.write_text(json.dumps(report))
    assert app.ready_report()["pid"] == 1234


@pytest.mark.parametrize("entry", ["cameras", "hand", "arm", "pico", "pose"])
def test_non_inference_scripts_do_not_require_model_assets(profile, entry):
    (profile.parent / "session.json").unlink()
    (profile.parent / "service.json").unlink()
    args = deploy.build_parser(entry).parse_args(["--profile", str(profile)])
    plan = deploy.read_plan(args)
    assert plan["command"] == entry
    assert "session" not in plan and "service" not in plan and "model_env" not in plan
    if entry in deploy.HARDWARE:
        assert plan["components"] == [entry]


@pytest.mark.parametrize("entry,components", [(name, [name]) for name in sorted(deploy.HARDWARE)])
def test_component_scripts_only_start_their_own_components(profile, monkeypatch, tmp_path, entry, components):
    args = deploy.build_parser(entry).parse_args(
        ["--profile", str(profile)] + (["--allow-motion"] if entry in {"arm", "hand"} else [])
    )
    plan = deploy.read_plan(args)
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    app = deploy.Launcher(args, plan)
    calls = []
    monkeypatch.setattr(deploy.deployment, "component_processes", lambda *a: [])

    def spawn(name, command, env, **kwargs):
        assert kwargs["foreground"] is True
        assert env["PYTHONUNBUFFERED"] == "1"
        assert env["RCUTILS_LOGGING_BUFFERED_STREAM"] == "0"
        calls.append(name)

    monkeypatch.setattr(app, "spawn", spawn)
    monkeypatch.setattr(app, "prepare", lambda: pytest.fail("must not prepare model"))
    monkeypatch.setattr(app, "restore", lambda *a, **kw: pytest.fail("must not restore"))
    monkeypatch.setattr(app, "capture", lambda *a, **kw: pytest.fail("must not start policy"))
    monkeypatch.setattr(app, "supervise_components", lambda: calls.append("supervise"))
    app.execute()
    assert calls == components + ["supervise"]


def test_pose_only_uses_existing_arm_and_hand(profile, monkeypatch, tmp_path):
    args = deploy.build_parser("pose").parse_args(["--profile", str(profile), "--allow-motion"])
    plan = deploy.read_plan(args)
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    app = deploy.Launcher(args, plan)
    calls = []
    monkeypatch.setattr(app, "check_other_writer", lambda: None)

    def require(names, *, require_running=False):
        assert names == ("arm", "hand") and require_running
        calls.append("existing_arm_hand")

    monkeypatch.setattr(app, "driver_plan", require)
    monkeypatch.setattr(
        app, "restore", lambda **kw: calls.append("verify" if kw.get("dry_run") else "restore")
    )
    monkeypatch.setattr(app, "start_drivers", lambda *a: pytest.fail("pose must not start drivers"))
    monkeypatch.setattr(app, "prepare", lambda: pytest.fail("pose must not load model assets"))
    monkeypatch.setattr(app, "start_model", lambda: pytest.fail("pose must not start model"))
    app.execute()
    assert calls == ["existing_arm_hand", "verify", "restore"]


@pytest.mark.parametrize("entry", ["inference", "pose"])
def test_missing_dependencies_fail_without_starting_any_process(profile, monkeypatch, tmp_path, entry):
    args = deploy.build_parser(entry).parse_args(["--profile", str(profile), "--allow-motion"])
    plan = deploy.read_plan(args)
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    app = deploy.Launcher(args, plan)
    monkeypatch.setattr(app, "check_other_writer", lambda: None)
    monkeypatch.setattr(deploy.deployment, "component_processes", lambda *a: [])
    monkeypatch.setattr(app, "spawn", lambda *a, **k: pytest.fail("must not spawn"))
    monkeypatch.setattr(app, "prepare", lambda: pytest.fail("must not prepare before dependency check"))
    with pytest.raises(RuntimeError, match="start_policy_arm.py"):
        app.execute()
    assert not app.owned


def test_inference_cannot_call_driver_start_even_accidentally(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path, "--allow-motion")
    monkeypatch.setattr(app, "spawn", lambda *a, **k: pytest.fail("must not spawn"))
    with pytest.raises(RuntimeError, match="各自脚本"):
        app.start_drivers(["arm"])
    with pytest.raises(RuntimeError, match="各自脚本"):
        app.start_drivers(["pico"])


def test_component_locks_allow_concurrency_but_control_lock_is_exclusive(monkeypatch, tmp_path):
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    with (
        deploy.workstation_lock(89, "arm"),
        deploy.workstation_lock(89, "hand"),
        deploy.workstation_lock(89, "cameras"),
        deploy.workstation_lock(89, "model-8081"),
        deploy.workstation_lock(89, "pico"),
        deploy.workstation_lock(89, "control"),
    ):
        with (
            pytest.raises(RuntimeError, match="control 已有部署入口"),
            deploy.workstation_lock(89, "control"),
        ):
            pytest.fail("pose must not overlap inference")
        with (
            pytest.raises(RuntimeError, match="arm 已有部署入口"),
            deploy.workstation_lock(89, "arm"),
        ):
            pytest.fail("second driver supervisor must not overlap")


def test_dependency_loss_stops_inference_without_claiming_driver_ownership(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path)
    app.dependencies[1234] = {"name": "arm", "start": "original"}
    monkeypatch.setattr(deploy, "process_stat", lambda pid: {"start": "reused"})
    with pytest.raises(RuntimeError, match="依赖的 arm"):
        app.check_services()
    assert not app.owned


@pytest.mark.parametrize(
    "script,command",
    [
        ("start_policy_cameras.py", "cameras"),
        ("start_policy_hand.py", "hand"),
        ("start_policy_arm.py", "arm"),
        ("start_policy_model.py", "model"),
        ("start_policy_pico.py", "pico"),
        ("run_policy_inference.py", "run"),
        ("reset_policy_pose.py", "pose"),
    ],
)
def test_standalone_entry_dry_run(script, command, profile):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--profile", str(profile), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout)["command"] == command


def test_independent_cleanup_preserves_other_roles(profile, monkeypatch, tmp_path):
    """Real process groups, but all children are CPU sleep stand-ins, never robot tools."""
    apps = {}
    for entry in ("cameras", "hand", "arm", "pico", "model", "inference", "pose"):
        args = deploy.build_parser(entry).parse_args(["--profile", str(profile)])
        plan = deploy.read_plan(args)
        monkeypatch.setattr(deploy, "ROOT", tmp_path)
        apps[entry] = deploy.Launcher(args, plan)
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    children = {}
    try:
        for name in ("arm", "hand", "cameras"):
            children[name] = apps[name].spawn(name, command, dict(os.environ))
        children["pico"] = apps["pico"].spawn("pico", command, dict(os.environ))
        children["model"] = apps["model"].spawn("model", command, dict(os.environ))
        children["client"] = apps["inference"].spawn("client-run", command, dict(os.environ))
        time.sleep(0.1)
        apps["inference"].cleanup()
        assert children["client"].poll() is not None
        assert all(children[n].poll() is None for n in ("model", "arm", "hand", "cameras", "pico"))
        children["pose"] = apps["pose"].spawn("pose", command, dict(os.environ))
        apps["pose"].cleanup()
        assert children["pose"].poll() is not None
        assert all(children[n].poll() is None for n in ("model", "arm", "hand", "cameras", "pico"))
        apps["pico"].cleanup()
        assert children["pico"].poll() is not None
        assert all(children[n].poll() is None for n in ("arm", "hand", "cameras"))
        for name in ("arm", "hand", "cameras"):
            apps[name].cleanup()
            assert children[name].poll() is not None
            assert children["model"].poll() is None
        apps["model"].cleanup()
        assert all(p.poll() is not None for p in children.values())
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=3)


def test_model_parameters_belong_to_model_entry(profile):
    args = deploy.build_parser("model").parse_args(
        [
            "--profile",
            str(profile),
            "--denoise-steps",
            "5",
            "--device",
            "cuda:0",
            "--dtype",
            "float32",
            "--port",
            "8093",
        ]
    )
    plan = deploy.read_plan(args)
    assert plan["service"]["num_inference_steps"] == 5
    assert plan["service"]["dtype"] == plan["session"]["policy"]["dtype"] == "float32"
    assert plan["service"]["device"] == plan["session"]["policy"]["device"] == "cuda:0"
    assert plan["session"]["policy"]["server_address"] == "127.0.0.1:8093"
    with pytest.raises(SystemExit):
        deploy.build_parser("inference").parse_args(["--denoise-steps", "5"])
    with pytest.raises(ValueError, match="模型超参"):
        deploy.read_plan(args_for(profile, "--denoise-steps", "5"))


def test_model_entry_stays_ready_without_any_hardware_or_client(profile, monkeypatch, tmp_path):
    args = deploy.build_parser("model").parse_args(["--profile", str(profile)])
    plan = deploy.read_plan(args)
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    app = deploy.Launcher(args, plan)
    calls = []
    for name in ("prepare", "start_model", "wait_model", "supervise_components"):
        monkeypatch.setattr(app, name, lambda name=name: calls.append(name))
    monkeypatch.setattr(app, "driver_plan", lambda *a, **k: pytest.fail("no hardware dependencies"))
    monkeypatch.setattr(app, "capture", lambda *a, **k: pytest.fail("no capture environment or client"))
    app.execute()
    assert calls == ["prepare", "start_model", "wait_model", "supervise_components"]


@pytest.mark.parametrize("rtc", [False, True])
def test_client_adopts_resident_model_without_preparing_or_changing_it(profile, monkeypatch, tmp_path, rtc):
    app = launcher(
        profile,
        monkeypatch,
        tmp_path,
        "--duration",
        "12",
        "--max-age",
        ".4",
        "--chunk-steps",
        "20",
        "--rtc",
        "on" if rtc else "off",
    )
    warmup = copy.deepcopy(app.plan["session"])
    warmup["duration_s"] = 999
    warmup["policy"].update(
        checkpoint=str(tmp_path / "exported"),
        device="cuda:1",
        dtype="float32",
        tokenizer=str(tmp_path / "model-tokenizer"),
        max_observation_age_s=9,
        chunk_steps=50,
    )
    path = tmp_path / "warmup-session.json"
    path.write_text(json.dumps(warmup))
    original = path.read_bytes()
    report = {
        "pid": 1234,
        "process_start_ticks": "original",
        "address": "127.0.0.1:8081",
        "checkpoint_path": warmup["policy"]["checkpoint"],
        "settings": {"session_config": str(path), "service_fps": 30},
        "report_path": str(tmp_path / "server.json"),
        "rtc": {"protocol_version": deploy.RTC_PROTOCOL_VERSION, "ready": True, "p95_ms": 100.0},
    }
    monkeypatch.setattr(app, "ready_report", lambda: report)
    monkeypatch.setattr(app, "spawn", lambda *a, **k: pytest.fail("connect_model must not spawn"))
    monkeypatch.setattr(app, "model_command", lambda *a: pytest.fail("must not enter model environment"))
    app.connect_model()
    actual = json.loads(Path(app.resolved["session_config"]).read_text())
    assert actual["duration_s"] == 12 and actual["policy"]["max_observation_age_s"] == 0.4
    assert actual["policy"]["chunk_steps"] == 20
    assert actual["policy"]["device"] == "cuda:1" and actual["policy"]["dtype"] == "float32"
    assert actual["policy"]["checkpoint"] == warmup["policy"]["checkpoint"]
    assert path.read_bytes() == original
    assert app.dependencies[1234]["name"] == "model" and not app.owned
    assert actual["policy"]["rtc"] is rtc
    assert app.plan["rtc_capability"]["protocol_version"] == deploy.RTC_PROTOCOL_VERSION


def test_missing_model_does_not_start_one(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path)
    monkeypatch.setattr(app, "ready_report", lambda: None)
    monkeypatch.setattr(app, "spawn", lambda *a, **k: pytest.fail("must not spawn"))
    with pytest.raises(RuntimeError, match="start_policy_model.py"):
        app.connect_model()
    with pytest.raises(RuntimeError, match="模型只能"):
        app.start_model()
    with pytest.raises(RuntimeError, match="只有模型脚本"):
        app.prepare()


def test_driver_stdout_and_stderr_are_visible_before_process_exits(profile, monkeypatch, tmp_path, capsys):
    args = deploy.build_parser("arm").parse_args(["--profile", str(profile), "--allow-motion"])
    plan = deploy.read_plan(args)
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    app = deploy.Launcher(args, plan)
    command = [
        sys.executable,
        "-u",
        "-c",
        "import sys,time; print('driver connected'); print('driver status', file=sys.stderr); time.sleep(30)",
    ]
    child = app.spawn("arm", command, dict(os.environ), foreground=True)
    try:
        deadline = time.monotonic() + 3
        while "driver status" not in (app.out / "arm.log").read_text():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert child.poll() is None
        output = capsys.readouterr().out
        assert "driver connected" in output and "driver status" in output
    finally:
        app.cleanup()


def test_combined_driver_entry_is_disabled():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/start_policy_drivers.py")], capture_output=True, text=True
    )
    assert result.returncode != 0 and "组合驱动入口已停用" in result.stderr


def test_model_port_lock_is_shared_across_ros_domains(monkeypatch, tmp_path):
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    with (
        deploy.workstation_lock(89, "model-8081"),
        deploy.workstation_lock(90, "model-8082"),
        pytest.raises(RuntimeError),
        deploy.workstation_lock(90, "model-8081"),
    ):
        pytest.fail("same RPC port must not be managed twice")


def test_client_rejects_ready_service_without_deployment_config(profile, monkeypatch, tmp_path):
    app = launcher(profile, monkeypatch, tmp_path)
    monkeypatch.setattr(app, "ready_report", lambda: {"settings": {"session_config": None}})
    monkeypatch.setattr(app, "spawn", lambda *a, **k: pytest.fail("must not spawn"))
    with pytest.raises(ValueError, match="缺少部署配置"):
        app.connect_model()


def test_rtc_cli_is_per_session_and_never_modifies_model_config(profile):
    source = (profile.parent / "session.json").read_bytes()
    baseline = deploy.read_plan(args_for(profile))
    on = deploy.read_plan(
        args_for(
            profile,
            "--rtc",
            "on",
            "--rtc-horizon",
            "18",
            "--rtc-prefix-mode",
            "model-plan",
            "--rtc-guidance-weight",
            "0.75",
            "--rtc-prefix-schedule",
            "linear",
            "--rtc-delay-margin-steps",
            "2",
        )
    )
    policy = on["session"]["policy"]
    assert policy["rtc"] is True and policy["rtc_horizon"] == 18
    assert policy["rtc_guidance_weight"] == 0.75 and policy["rtc_prefix_schedule"] == "LINEAR"
    assert policy["rtc_delay_margin_steps"] == 2
    assert policy["rtc_prefix_mode"] == "model_plan"
    assert on["service"] == baseline["service"]
    assert source == (profile.parent / "session.json").read_bytes()
    off = deploy.read_plan(args_for(profile, "--rtc", "off"))
    assert off["session"]["policy"]["rtc"] is False


@pytest.mark.parametrize(
    "capability, message",
    [
        ({}, "RTC 协议版本不兼容"),
        ({"protocol_version": 1, "ready": True}, "RTC 协议版本不兼容"),
        ({"protocol_version": deploy.RTC_PROTOCOL_VERSION + 1, "ready": True}, "RTC 协议版本不兼容"),
        (
            {"protocol_version": deploy.RTC_PROTOCOL_VERSION, "ready": False, "error": "CUDA failure"},
            "RTC 预热：CUDA failure",
        ),
        ({"protocol_version": deploy.RTC_PROTOCOL_VERSION, "ready": "true"}, "RTC 预热"),
    ],
)
def test_rtc_requires_explicit_ready_capability_before_starting_capture(
    profile, monkeypatch, tmp_path, capability, message
):
    app = launcher(profile, monkeypatch, tmp_path, "--rtc", "on")
    monkeypatch.setattr(app, "ready_report", lambda: {"rtc": capability})
    monkeypatch.setattr(app, "capture", lambda *a, **kw: pytest.fail("must not open capture"))
    monkeypatch.setattr(app, "spawn", lambda *a, **kw: pytest.fail("must not spawn"))
    with pytest.raises(ValueError, match=message):
        app.connect_model()


def test_launcher_import_uses_shared_rtc_version_without_model_dependencies():
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(ROOT / 'scripts')!r}); "
        "import pi05_deploy; "
        "print(json.dumps({'version': pi05_deploy.RTC_PROTOCOL_VERSION, "
        "'heavy': sorted(set(sys.modules) & {'torch', 'numpy', 'grpc', 'rclpy'})}))"
    )
    result = subprocess.run([sys.executable, "-S", "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == {"version": deploy.RTC_PROTOCOL_VERSION, "heavy": []}


def test_impossible_rtc_budget_is_rejected_before_client_or_hardware_start(profile, monkeypatch, tmp_path):
    app = launcher(
        profile, monkeypatch, tmp_path, "--rtc", "on", "--chunk-steps", "50", "--rtc-horizon", "20"
    )
    monkeypatch.setattr(
        app,
        "ready_report",
        lambda: {
            "rtc": {"protocol_version": deploy.RTC_PROTOCOL_VERSION, "ready": True, "p95_ms": 516.34},
            "settings": {"service_fps": 30},
        },
    )
    monkeypatch.setattr(app, "write_client_config", lambda: pytest.fail("must reject before launching"))
    monkeypatch.setattr(app, "capture", lambda *a, **k: pytest.fail("must not open hardware"))
    with pytest.raises(ValueError, match="requires at least 21"):
        app.connect_model()


def test_jerk_flags_are_client_only_and_do_not_modify_source_or_model(profile):
    source = (profile.parent / "session.json").read_bytes()
    baseline = deploy.read_plan(args_for(profile))
    limited = deploy.read_plan(args_for(profile, "--jerk", "on", "--arm-jerk", "30", "--hand-jerk", "100"))
    execution = limited["session"]["policy"]["execution"]
    assert execution["smoothing_enabled"] and execution["jerk_enabled"]
    assert execution["arm_jerk_rad_s3"] == 30 and execution["hand_jerk_rad_s3"] == 100
    assert limited["service"] == baseline["service"]
    assert (profile.parent / "session.json").read_bytes() == source


@pytest.fixture
def prepared_model_launcher(profile, monkeypatch, tmp_path):
    """Run the launcher preparation boundary without a model, GPU or hardware process."""
    args = deploy.build_parser("model").parse_args(["--profile", str(profile)])
    plan = deploy.read_plan(args)
    monkeypatch.setattr(deploy, "ROOT", tmp_path)
    app = deploy.Launcher(args, plan)
    calls = []
    monkeypatch.setattr(app, "model_command", lambda arguments: (list(arguments), {}))

    def spawn(name, command, env):
        assert name == "prepare"
        manifest = Path(command[command.index("--manifest") + 1])
        assert not manifest.exists(), "Previous resolution must not stand in for a new validation"
        calls.append(manifest)
        resolved = {}
        for key in ("session_config", "service_config"):
            path = manifest.parent / f"{key}.json"
            path.write_text("{}")
            resolved[key] = str(path)
        manifest.write_text(json.dumps(resolved))
        return object()

    monkeypatch.setattr(app, "spawn", spawn)
    monkeypatch.setattr(app, "wait", lambda *args, **kwargs: 0)
    return app, calls


def test_cached_manifest_never_bypasses_model_preparation(prepared_model_launcher):
    app, calls = prepared_model_launcher
    app.prepare()
    assert all(Path(value).is_file() for value in app.resolved.values())
    app.prepare()
    assert len(calls) == 2
    assert calls[0] == calls[1], "An unchanged routing key still requires validation"


def test_failed_revalidation_cannot_adopt_previous_resolution(prepared_model_launcher, monkeypatch):
    app, calls = prepared_model_launcher
    app.prepare()
    monkeypatch.setattr(app, "wait", lambda *args, **kwargs: 1)
    with pytest.raises(RuntimeError, match="配置准备失败"):
        app.prepare()
    assert len(calls) == 2
    assert app.resolved is None


@pytest.mark.parametrize(
    "relative",
    [
        "dataset/meta/stats.json",
        "dataset/meta/linker/hardware_contract.json",
        "src/linker_lerobot/rpc_checkpoint.py",
        "src/linker_lerobot/hardware_contract.py",
    ],
)
def test_launcher_key_tracks_binding_metadata_and_export_implementation(
    prepared_model_launcher, tmp_path, relative
):
    app, calls = prepared_model_launcher
    source = tmp_path / relative
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("first version")
    app.prepare()
    source.write_text("different source version")
    app.prepare()
    assert len(calls) == 2
    assert calls[0] != calls[1]
