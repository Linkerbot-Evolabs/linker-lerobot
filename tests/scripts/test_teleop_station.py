"""Fixed-station preflight and ownership-aware supervision; no hardware/ROS starts."""

import importlib.util
import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures.decxin import site_profile

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/teleop_station.py"
spec = importlib.util.spec_from_file_location("teleop_station_under_test", SCRIPT)
launcher = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = launcher
spec.loader.exec_module(launcher)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def make_package(tmp_path, monkeypatch, mode="gamepad-right"):
    station, data = tmp_path / "station", tmp_path / "data"
    station.mkdir()
    data.mkdir()
    (station / "poses").mkdir()
    model = station / "models/arm.urdf"
    model.parent.mkdir()
    model.write_text("<robot/>")
    base, workspace = tmp_path / "conda", tmp_path / "workspace"
    for path in [
        base / "etc/profile.d/conda.sh",
        base / "envs/test/bin/python",
        workspace / "install/local_setup.bash",
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    # No host ROS dependency; the check remains an ordinary file existence test.
    original_is_file = Path.is_file
    monkeypatch.setattr(
        Path, "is_file", lambda p: True if str(p) == "/opt/ros/jazzy/setup.bash" else original_is_file(p)
    )
    dual, pico = mode == "pico-dual", mode.startswith("pico-")
    single = "left" if mode.endswith("-left") else "right"
    sides = ["left", "right"] if dual else [single]
    robot = {"side": "both" if dual else single, "cameras": {"head_left": {}}}
    for side in sides:
        robot[f"{side}_arm" if dual else "arm"] = {
            "type": "ros2_pico_servo" if pico else "ros2_joint_trajectory",
            "urdf_path": str(model),
            "home_position": None,
        }
        write_json(
            station / (f"hand-{side}.json" if dual else "hand.json"),
            {"side": side, "can_interface": "can0" if side == "left" else "can1"},
        )
    teleop = {
        "type": "linker_pico" if pico else "linker_gamepad",
        "sides": sides,
        "linear_speed_m_s": 0.1,
        "angular_speed_rad_s": 0.09,
    }
    if pico:
        teleop.update(arm_control_backend="pico_servo", control_hz=100)
    preset = {
        "name": "fixed_" + mode,
        "robot": robot,
        "teleop": teleop,
        "fps": 30,
        "primitive_speed": 1.0,
        "hand_mode": "inprocess",
        "recording": {},
        "include_images": True,
    }
    cfg = {
        "format": 1,
        "data_root": str(data),
        "conda_base": str(base),
        "environment": "test",
        "workspace": str(workspace),
        "ros_domain": 37,
        "ui_port": 8899,
        "camera_profile": "camera_profile.json",
    }
    write_json(station / "station.json", cfg)
    write_json(station / "preset.json", preset)
    write_json(station / "arm.json", {"arms": {side: {"enforce_joint_safety": True} for side in sides}})
    camera = site_profile()["cameras"][0]
    write_json(station / "camera_profile.json", {"cameras": [camera]})
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: str(p) == camera["device"] or exists(p))
    write_json(data / "presets.json", [preset])
    write_json(
        data / "preset-policy.json",
        {"schema": 1, "mode": "mcap", "default_preset": preset["name"], "presets": {preset["name"]: preset}},
    )
    write_json(
        station / "assets.sha256.json",
        {p.relative_to(station).as_posix(): launcher.sha256(p) for p in station.rglob("*") if p.is_file()},
    )
    registry = tmp_path / "registry.json"
    write_json(registry, {"schema": 1, "modes": {mode: {"station": str(station), "preset": preset["name"]}}})
    return registry, station, data, preset


@pytest.mark.parametrize(
    "mode,components",
    [
        ("gamepad-right", ("cameras", "hand", "arm", "web")),
        ("pico-right", ("cameras", "hand", "arm", "pico", "web")),
        ("pico-left", ("cameras", "hand", "arm", "pico", "web")),
        ("pico-dual", ("cameras", "hand-left", "hand-right", "arm", "pico", "web")),
    ],
)
def test_fixed_mode_contract_and_deployment_commands(tmp_path, monkeypatch, mode, components):
    registry, station, _, preset = make_package(tmp_path, monkeypatch, mode)
    plan = launcher.load_plan(registry, mode)
    assert plan.components == components
    assert plan.preset["name"] == preset["name"]
    for component in components:
        command = plan.command(component)
        assert command[command.index("--station") + 1] == str(station)
        assert ("--allow-motion" in command) == component.startswith(("hand", "arm"))


def test_check_is_default_and_does_not_spawn_or_acquire_control(tmp_path, monkeypatch):
    registry, _, _, _ = make_package(tmp_path, monkeypatch)
    monkeypatch.setattr(launcher, "check_runtime", lambda _: None)
    monkeypatch.setattr(launcher, "lock_busy", lambda _: False)
    monkeypatch.setattr(launcher, "control_lease", lambda: pytest.fail("check must not acquire control"))
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **k: pytest.fail("check must not spawn"))
    assert launcher.main(["--registry", str(registry), "gamepad"]) == 0


def test_start_without_motion_authorization_does_not_even_check_hardware(monkeypatch):
    monkeypatch.setattr(launcher, "load_plan", lambda *args: pytest.fail("must reject before preflight"))
    with pytest.raises(SystemExit) as exc:
        launcher.main(["gamepad", "start"])
    assert exc.value.code == 2


def test_mutable_pose_libraries_and_initial_pose_do_not_change_deployment_manifest(tmp_path, monkeypatch):
    registry, station, _, _ = make_package(tmp_path, monkeypatch)
    write_json(station / "poses/custom.json", {"pose": [1, 2, 3]})
    write_json(station / "right_initial_pose.json", {"arm": {"positions": [1]}})
    (station / "preset.json.lock").touch()
    assert launcher.load_plan(registry, "gamepad-right")
    write_json(station / "arm.json", {"changed": True})
    with pytest.raises(launcher.PreflightError, match="已变更"):
        launcher.load_plan(registry, "gamepad-right")


def test_manifest_requires_models_and_rejects_symlinks_and_escape(tmp_path, monkeypatch):
    registry, station, _, _ = make_package(tmp_path, monkeypatch)
    path = station / "assets.sha256.json"
    manifest = launcher.read_json(path)
    removed = manifest.pop("models/arm.urdf")
    write_json(path, manifest)
    with pytest.raises(launcher.PreflightError, match="不完整"):
        launcher.load_plan(registry, "gamepad-right")
    manifest["../outside"] = removed
    write_json(path, manifest)
    with pytest.raises(launcher.PreflightError, match="越界"):
        launcher.load_plan(registry, "gamepad-right")
    manifest.pop("../outside")
    manifest["models/arm.urdf"] = removed
    write_json(path, manifest)
    (station / "poses/alias").symlink_to(tmp_path)
    with pytest.raises(launcher.PreflightError, match="符号链接"):
        launcher.load_plan(registry, "gamepad-right")


def test_sidecar_saved_and_station_must_agree(tmp_path, monkeypatch):
    registry, _, data, preset = make_package(tmp_path, monkeypatch)
    preset["teleop"]["linear_speed_m_s"] = 0.7
    write_json(data / "presets.json", [preset])
    with pytest.raises(launcher.PreflightError, match="保护基线不一致"):
        launcher.load_plan(registry, "gamepad-right")


def test_saved_description_and_created_at_are_not_motion_pins(tmp_path, monkeypatch):
    registry, _, data, preset = make_package(tmp_path, monkeypatch)
    preset.update(description="operator note", created_at="later")
    write_json(data / "presets.json", [preset])
    assert launcher.load_plan(registry, "gamepad-right")


def test_wrong_backend_rejected_even_if_all_hashes_and_pins_agree(tmp_path, monkeypatch):
    registry, station, data, preset = make_package(tmp_path, monkeypatch)
    preset["robot"]["arm"]["type"] = "ros2_pico_servo"
    for path, value in [(station / "preset.json", preset), (data / "presets.json", [preset])]:
        write_json(path, value)
    policy = launcher.read_json(data / "preset-policy.json")
    policy["presets"][preset["name"]] = preset
    write_json(data / "preset-policy.json", policy)
    manifest = launcher.read_json(station / "assets.sha256.json")
    manifest["preset.json"] = launcher.sha256(station / "preset.json")
    write_json(station / "assets.sha256.json", manifest)
    with pytest.raises(launcher.PreflightError, match="后端"):
        launcher.load_plan(registry, "gamepad-right")


def can_state(**overrides):
    data = {
        "ctrlmode_supported": ["LOOPBACK", "LISTEN-ONLY"],
        "state": "ERROR-ACTIVE",
        "bittiming": {"bitrate": 1000000},
        **overrides,
    }
    return [{"flags": ["UP", "LOWER_UP"], "mtu": 16, "linkinfo": {"info_kind": "can", "info_data": data}}]


def test_can_read_only_json_command_and_supported_flags_are_not_active_flags():
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps(can_state()))

    launcher.check_can("can1", run=run)
    assert calls == [["ip", "-details", "-json", "link", "show", "dev", "can1"]]


@pytest.mark.parametrize(
    "data",
    [
        can_state(ctrlmode=["LOOPBACK"]),
        can_state(ctrlmode=["LISTEN-ONLY"]),
        can_state(bittiming={"bitrate": 500000}),
        can_state(state="BUS-OFF"),
        can_state(ctrlmode_supported=None),
    ],
)
def test_unsafe_or_unverifiable_can_only_offers_manual_command(data):
    with pytest.raises(launcher.PreflightError, match="can_up.sh.*can1.*1000000"):
        launcher.check_can("can1", run=lambda *a, **k: SimpleNamespace(stdout=json.dumps(data)))


def test_foreign_services_ignores_shell_and_self_but_finds_other_station():
    def record(pid, args):
        return {"pid": pid, "state": "S", "args": args}

    assert launcher.foreign_services(
        [
            record(222, ["bash", "-c", "run_arm.py --config any"]),
            record(333, ["/opt/ros/jazzy/lib/controller_manager/ros2_control_node"]),
            record(444, ["python", "scripts/run_arm.py", "--config", "/another/site/arm.json"]),
            record(555, ["python", "-m", "linker_lerobot.cameras.decxin"]),
        ]
    ) == [333, 444, 555]


def test_occupied_port_rejected_without_killing_anything(monkeypatch):
    plan = SimpleNamespace(config={"ui_port": 8899}, mode="gamepad-right", interfaces=())
    monkeypatch.setattr(launcher, "foreign_services", lambda: [])
    monkeypatch.setattr(launcher, "lock_busy", lambda _: False)
    monkeypatch.setattr(launcher, "port_free", lambda _: False)
    monkeypatch.setattr(launcher.os, "killpg", lambda *a: pytest.fail("preflight must not signal"))
    with pytest.raises(launcher.PreflightError, match="端口 8899"):
        launcher.check_runtime(plan)


class FakeLoop:
    def __init__(self):
        self.now = 0
        self.alive = {999}  # unrelated group must remain untouched
        self.signals = []
        self.created = []
        self.on_pause = lambda: None

    def spawn(self, plan, component):
        process = SimpleNamespace(pid=100 + len(self.created), code=None)
        process.poll = lambda: process.code
        child = launcher.Child(component, process, ready=True)
        self.created.append(child)
        self.alive.add(process.pid)
        return child

    def pause(self, interval):
        self.now += interval
        self.on_pause()

    def signal(self, pid, sig):
        self.signals.append((pid, sig))
        self.alive.discard(pid)
        for child in self.created:
            if child.process.pid == pid:
                child.process.code = 0

    def supervisor(self, components):
        plan = SimpleNamespace(components=components, config={"ui_port": 8899}, preset={"name": "fixed"})
        return launcher.Supervisor(
            plan,
            spawn=self.spawn,
            health_spawn=lambda plan, child: None,
            clock=lambda: self.now,
            pause=self.pause,
            group_signal=self.signal,
            alive=lambda pid: pid in self.alive,
            startup_timeout=0.3,
            shutdown_timeout=0.3,
        )


def test_ctrl_c_cleanup_order_and_no_signal_to_unowned_processes():
    loop = FakeLoop()
    supervisor = loop.supervisor(("cameras", "hand-left", "hand-right", "arm", "pico", "web"))
    loop.on_pause = supervisor.request_stop
    supervisor.run()
    by_pid = {child.process.pid: child.component for child in loop.created}
    assert [by_pid[pid] for pid, _ in loop.signals] == [
        "web",
        "pico",
        "arm",
        "hand-right",
        "hand-left",
        "cameras",
    ]
    assert all(sig == signal.SIGINT for _, sig in loop.signals)
    assert loop.alive == {999}


def test_startup_failure_stops_owned_services_and_never_starts_later_ones():
    loop = FakeLoop()
    original_spawn = loop.spawn

    def spawn(plan, component):
        child = original_spawn(plan, component)
        if component == "arm":
            child.process.code = 7
        return child

    supervisor = loop.supervisor(("cameras", "hand", "arm", "pico", "web"))
    supervisor.spawn = spawn
    with pytest.raises(RuntimeError, match="arm 意外退出"):
        supervisor.run()
    assert [child.component for child in loop.created] == ["cameras", "hand", "arm"]
    assert loop.alive == {999}
    assert [pid for pid, _ in loop.signals] == [102, 101, 100]


def test_readiness_timeout_cleans_up_and_does_not_power_later_components():
    loop = FakeLoop()
    original_spawn = loop.spawn

    def spawn(plan, component):
        child = original_spawn(plan, component)
        child.ready = False
        return child

    supervisor = loop.supervisor(("cameras", "hand", "arm", "web"))
    supervisor.spawn = spawn
    with pytest.raises(RuntimeError, match="启动等待超时"):
        supervisor.run()
    assert [child.component for child in loop.created] == ["cameras"]
    assert loop.alive == {999}


def test_no_sigkill_if_owned_driver_does_not_exit():
    loop = FakeLoop()
    supervisor = loop.supervisor(("arm",))
    supervisor.children = [loop.spawn(supervisor.plan, "arm")]
    supervisor.group_signal = lambda pid, sig: loop.signals.append((pid, sig))
    with pytest.raises(RuntimeError, match="未确认退出"):
        supervisor.shutdown()
    assert loop.signals == [(100, signal.SIGINT)]
    assert loop.alive == {100, 999}


def test_single_left_hand_readiness_uses_station_side():
    left = SimpleNamespace(mode="pico-left", preset={"robot": {"side": "left"}})
    right = SimpleNamespace(mode="pico-right", preset={"robot": {"side": "right"}})
    dual = SimpleNamespace(mode="pico-dual", preset={"robot": {"side": "both"}})
    ready = (
        "Configured and activated all the parsed controllers list : "
        "['joint_state_broadcaster', 'left_hand_controller']!"
    )
    wrong = ready.replace("left_hand_controller", "right_hand_controller")
    assert launcher.ready_line(left, "hand", ready)
    assert not launcher.ready_line(left, "hand", wrong)
    assert launcher.ready_line(right, "hand", wrong)
    assert not launcher.ready_line(right, "hand", ready)
    assert launcher.ready_line(dual, "hand-left", ready)
    assert launcher.ready_line(dual, "hand-right", wrong)
    assert not launcher.ready_line(dual, "hand-left", wrong)
    assert not launcher.ready_line(dual, "hand-right", ready)


def test_spawner_success_never_marks_arm_ready():
    plan = SimpleNamespace(mode="pico-dual", camera_count=3)
    assert not launcher.ready_line(
        plan, "arm", "Configured and activated all the parsed controllers list: ['right_arm_controller']"
    )
    assert not launcher.ready_line(
        plan,
        "arm",
        "Configured and activated all the parsed controllers list: ['left_arm_controller', 'right_arm_controller']",
    )
    assert not launcher.ready_line(plan, "cameras", "Started head")
    assert launcher.ready_line(plan, "cameras", "3 cameras running; logs: /new/run")


def add_impedance_task(data, base):
    import copy

    from pico_task_fixture import profile

    task = copy.deepcopy(base)
    task["name"] += "_impedance"
    for key in ("arm", "left_arm", "right_arm"):
        if key in task["robot"]:
            task["robot"][key].update(control_mode="joint_impedance", impedance_profile=profile())
    policy = json.loads((data / "preset-policy.json").read_text())
    policy["presets"][task["name"]] = task
    write_json(data / "preset-policy.json", policy)
    write_json(data / "presets.json", [base, task])
    return task


@pytest.mark.parametrize("mode", ["pico-right", "pico-dual"])
def test_fixed_impedance_task_selection_is_shared_with_driver(tmp_path, monkeypatch, mode):
    registry, station, data, base = make_package(tmp_path, monkeypatch, mode)
    original = (station / "preset.json").read_bytes()
    task = add_impedance_task(data, base)
    plan = launcher.load_plan(registry, mode, task["name"])
    assert plan.preset == task
    for component in ("arm", "pico"):
        command = plan.command(component)
        assert command[command.index("--preset") + 1] == task["name"]
    assert (station / "preset.json").read_bytes() == original


def test_task_variant_cannot_rebind_devices_or_mapping(tmp_path, monkeypatch):
    registry, _, data, base = make_package(tmp_path, monkeypatch, "pico-right")
    task = add_impedance_task(data, base)
    policy = json.loads((data / "preset-policy.json").read_text())
    task["teleop"]["position_scale"] = 4.0
    policy["presets"][task["name"]] = task
    write_json(data / "preset-policy.json", policy)
    write_json(data / "presets.json", [base, task])
    with pytest.raises(launcher.PreflightError, match="only arm control"):
        launcher.load_plan(registry, "pico-right", task["name"])


@pytest.mark.parametrize(
    "marker",
    [
        "RCI/ServoJ 故障: reason=pico_callback_timeout detail=Independent impedance watchdog expired",
        "Hardware error contained: idle and power-off confirmed; explicit recovery required",
        "Deactivating following hardware components as their write cycle resulted in an error: [ RightArmSystem ]",
    ],
)
def test_arm_fault_latches_before_historical_spawner_success(marker):
    plan = SimpleNamespace(mode="pico-right", config={})
    child = launcher.Child("arm", SimpleNamespace())
    launcher.observe_line(plan, child, marker)
    launcher.observe_line(
        plan, child, "Configured and activated all the parsed controllers list: ['right_arm_controller']"
    )
    for now in (1.0, 1.5, 2.0):
        launcher.observe_health(child, {"ready": True}, now)
    assert child.fault == marker
    assert not child.ready


def test_health_requires_stable_samples_and_latches_runtime_loss():
    child = launcher.Child("arm", SimpleNamespace())
    launcher.observe_health(child, {"ready": True}, 0.0)
    launcher.observe_health(child, {"ready": True}, 0.1)
    launcher.observe_health(child, {"ready": True}, 0.2)
    assert not child.ready
    launcher.observe_health(child, {"ready": True}, 1.0)
    assert child.ready
    launcher.observe_health(child, {"ready": False, "detail": "hardware inactive"}, 1.5)
    assert not child.ready
    assert child.fault == "hardware inactive"
    for now in (2.0, 2.5, 3.0):
        launcher.observe_health(child, {"ready": True}, now)
    assert not child.ready


def test_sdk_handover_pause_is_not_runtime_loss():
    child = launcher.Child("arm", SimpleNamespace())
    for now in (0.0, 0.5, 1.0):
        launcher.observe_health(child, {"ready": True}, now)
    paused = health.classify_handover(
        {"ready": False, "detail": "controller right_arm_controller: inactive"}, True
    )
    launcher.observe_health(child, paused, 1.5)
    assert child.ready and not child.fault
    launcher.observe_health(child, {"ready": True}, 2.0)
    launcher.observe_health(child, {"ready": False, "detail": "hardware inactive"}, 2.5)
    assert child.fault == "hardware inactive"


def test_handover_classification_needs_goal_and_never_masks_fatal_identity():
    inactive = {"ready": False, "detail": "controller right_arm_controller: inactive"}
    assert "sdk_handover" not in health.classify_handover(inactive, False)
    assert health.classify_handover(inactive, True)["sdk_handover"]
    fatal = {"ready": False, "fatal": True, "detail": "mismatch"}
    assert health.classify_handover(fatal, True) is fatal


def test_inactive_hardware_process_alive_blocks_downstream_start():
    loop = FakeLoop()
    supervisor = loop.supervisor(("cameras", "arm", "pico", "web"))

    def observer(plan, child):
        child.ready = False
        launcher.observe_health(child, {"ready": False, "detail": "hardware RightArmSystem: inactive"}, 0)

    supervisor.health_spawn = observer
    with pytest.raises(RuntimeError, match="arm 启动等待超时: hardware RightArmSystem: inactive"):
        supervisor.run()
    assert [child.component for child in loop.created] == ["cameras", "arm"]
    assert loop.alive == {999}


def test_live_arm_fault_blocks_downstream_even_when_child_ready_flag_was_set():
    loop = FakeLoop()
    supervisor = loop.supervisor(("cameras", "arm", "pico", "web"))

    def observer(plan, child):
        child.fault = "pico_callback_timeout"

    supervisor.health_spawn = observer
    with pytest.raises(RuntimeError, match="arm 故障: pico_callback_timeout"):
        supervisor.run()
    assert [child.component for child in loop.created] == ["cameras", "arm"]
    assert loop.alive == {999}


def test_arm_observer_silence_does_not_leave_ready_service_running():
    loop = FakeLoop()
    supervisor = loop.supervisor(("arm",))
    child = loop.spawn(supervisor.plan, "arm")
    child.health_required = True
    child.health_received = 0.0
    supervisor.children = [child]
    loop.now = 3.1
    with pytest.raises(RuntimeError, match="健康监测超时"):
        supervisor.check_children()


HEALTH_SCRIPT = SCRIPT.with_name("teleop_arm_health.py")
health_spec = importlib.util.spec_from_file_location("teleop_arm_health_under_test", HEALTH_SCRIPT)
health = importlib.util.module_from_spec(health_spec)
health_spec.loader.exec_module(health)


def healthy_snapshot():
    expected = {
        "right_arm_controller": {
            "hardware": "RightArmSystem",
            "type": "linker_pico_servo/PicoServoController",
            "control_mode": "joint_impedance",
            "control_profile_fingerprint": "a" * 64,
            "protocol_version": 2,
        }
    }
    controllers = {
        "right_arm_controller": {"state": "active", "type": expected["right_arm_controller"]["type"]},
        "joint_state_broadcaster": {"state": "active"},
    }
    hardware = {"RightArmSystem": "active"}
    samples = {
        "right_arm_controller": {
            "received": 1.0,
            "protocol_version": 2,
            "control_mode": "joint_impedance",
            "control_profile_fingerprint": "a" * 64,
            "control_profile_applied": True,
            "ready": True,
            "status": "session_expired",
        }
    }
    return expected, controllers, hardware, samples


def test_read_only_health_needs_no_pico_input_or_session_lease():
    assert health.assess_health(*healthy_snapshot(), now=1.1)["ready"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("control_mode", "position"),
        ("control_profile_fingerprint", "b" * 64),
        ("protocol_version", 1),
    ],
)
def test_read_only_health_rejects_wrong_applied_identity(field, value):
    expected, controllers, hardware, samples = healthy_snapshot()
    samples["right_arm_controller"][field] = value
    result = health.assess_health(expected, controllers, hardware, samples, now=1.1)
    assert not result["ready"]
    assert result["fatal"]


@pytest.mark.parametrize("target", ["hardware", "controller", "stream", "profile", "stale"])
def test_read_only_health_needs_live_active_hardware_and_ready_stream(target):
    expected, controllers, hardware, samples = healthy_snapshot()
    if target == "hardware":
        hardware["RightArmSystem"] = "inactive"
    elif target == "controller":
        controllers["right_arm_controller"]["state"] = "inactive"
    elif target == "stream":
        samples["right_arm_controller"]["ready"] = False
    elif target == "profile":
        samples["right_arm_controller"]["control_profile_applied"] = False
    else:
        samples["right_arm_controller"]["received"] = 0
    assert not health.assess_health(expected, controllers, hardware, samples, now=1.1)["ready"]


def test_position_jtc_checks_lifecycle_without_native_state():
    expected, controllers, hardware, _ = healthy_snapshot()
    expected["right_arm_controller"] = {
        "hardware": "RightArmSystem",
        "type": "joint_trajectory_controller/JointTrajectoryController",
    }
    controllers["right_arm_controller"]["type"] = expected["right_arm_controller"]["type"]
    assert health.assess_health(expected, controllers, hardware, {}, now=1.1)["ready"]
    controllers["right_arm_controller"]["state"] = "inactive"
    assert not health.assess_health(expected, controllers, hardware, {}, now=1.1)["ready"]


@pytest.mark.parametrize("mode", ["gamepad-right", "pico-right", "pico-dual"])
def test_health_expected_contract_tracks_selected_preset(tmp_path, monkeypatch, mode):
    registry, _, data, base = make_package(tmp_path, monkeypatch, mode)
    name = None if mode == "gamepad-right" else add_impedance_task(data, base)["name"]
    plan = launcher.load_plan(registry, mode, name)
    contracts = launcher.arm_health_contract(plan)
    assert set(contracts) == (
        {"left_arm_controller", "right_arm_controller"} if mode == "pico-dual" else {"right_arm_controller"}
    )
    for controller, contract in contracts.items():
        assert contract["hardware"] == controller.split("_")[0].capitalize() + "ArmSystem"
        if mode == "gamepad-right":
            assert "control_mode" not in contract
        else:
            assert contract["control_mode"] == "joint_impedance"
            assert len(contract["control_profile_fingerprint"]) == 64


def test_arm_diagnostics_keep_last_angles_after_hardware_deactivates():
    expected, controllers, hardware, samples = healthy_snapshot()
    expected["right_arm_controller"]["joint_names"] = [f"r_joint_{i}" for i in range(1, 8)]
    sample = samples["right_arm_controller"]
    sample.update(
        positions=[0.1] * 7,
        requested_positions=[0.2] * 7,
        measured=[0.3] * 7,
        sent_reference=[0.4] * 7,
        velocities=[0.5] * 7,
        sequence=31,
        sent_reference_valid=True,
    )
    hardware["RightArmSystem"] = "inactive"
    controllers["right_arm_controller"]["state"] = "inactive"
    report = health.assess_health(expected, controllers, hardware, samples, now=2.0)
    result = health.diagnostic_report(expected, report, controllers, hardware, samples, 2.0, 1.9)
    assert not result["ready"]
    arm = result["arms"]["right_arm_controller"]
    assert arm["hardware_state"] == "inactive"
    assert arm["controller_state"] == "inactive"
    assert arm["sample_stale"]
    assert arm["sample_age_s"] == 1.0
    assert arm["joint_names"][-1] == "r_joint_7"
    assert arm["last_sample"]["sequence"] == 31
    for field in health.POSITION_FIELDS:
        assert arm["last_sample"][field] == sample[field]
    assert "not independent physical verification" in result["source"]


def test_arm_diagnostics_absent_sample_and_lifecycle_are_explicit():
    expected, _, _, _ = healthy_snapshot()
    result = health.diagnostic_report(expected, {"ready": False}, {}, {}, {}, 2.0, None)
    arm = result["arms"]["right_arm_controller"]
    assert result["lifecycle_age_s"] is None
    assert arm["sample_stale"]
    assert arm["last_sample"] is None
    assert arm["sample_age_s"] is None
    assert arm["hardware_state"] == "missing"


def test_arm_sample_retains_all_angles_and_encodes_invalid_values_explicitly():
    import array

    msg = SimpleNamespace(**dict.fromkeys(health.SAMPLE_FIELDS, 0))
    for field in health.POSITION_FIELDS:
        setattr(msg, field, array.array("d", range(7)))
    msg.measured[6] = float("nan")
    msg.requested_positions[6] = float("inf")
    msg.validation_ms = float("nan")
    sample = health.capture_sample(msg, 3.0)
    assert sample["received"] == 3.0
    assert sample["sent_reference"] == list(range(7))
    assert sample["measured"][-1] is None
    assert sample["requested_positions"][-1] is None
    assert sample["validation_ms"] is None
    assert json.loads(json.dumps(sample, allow_nan=False)) == sample


def test_arm_diagnostic_journal_flushes_and_rotates_bounded_recent_evidence(tmp_path):
    path = tmp_path / "health.jsonl"
    with health.DiagnosticJournal(path, max_bytes=50) as journal:
        for sequence in range(20):
            journal.append({"sequence": sequence})
            assert json.loads(path.read_text().splitlines()[-1])["sequence"] == sequence
    files = sorted(tmp_path.iterdir())
    assert files == [path, path.with_name(path.name + ".1")]
    assert all(item.stat().st_size <= 50 for item in files)
    assert journal.stream.closed
    with pytest.raises(FileExistsError), health.DiagnosticJournal(path):
        pass


def test_arm_diagnostic_journal_errors_close_the_handle_and_propagate(tmp_path):
    with (
        pytest.raises(ValueError, match="capacity"),
        health.DiagnosticJournal(tmp_path / "health.jsonl", max_bytes=5) as journal,
    ):
        journal.append({"ready": True})
    assert journal.stream.closed


def test_arm_health_launcher_passes_persistent_station_data_journal(tmp_path, monkeypatch, capsys):
    registry, _, data, _ = make_package(tmp_path, monkeypatch, "pico-right")
    plan = launcher.load_plan(registry, "pico-right")
    launches = []

    def popen(argv, **kwargs):
        launches.append((argv, kwargs))
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher.threading, "Thread", lambda **_: SimpleNamespace(start=lambda: None))
    child = launcher.Child("arm", SimpleNamespace(pid=1233))
    observer = launcher.spawn_arm_health(plan, child)
    assert observer.component == "arm-health"
    assert child.health_required
    assert len(launches) == 1
    command = launches[0][0][2]
    assert "--report-jsonl" in command
    directories = list((data / "runs").glob("*-arm-health"))
    assert len(directories) == 1
    assert str(directories[0] / "arm-health.jsonl") in command
    assert str(directories[0]) in capsys.readouterr().out


def test_diagnostic_evidence_does_not_preempt_existing_fault_containment():
    plan = SimpleNamespace(mode="pico-right", config={})
    child = launcher.Child("arm", SimpleNamespace())
    launcher.observe_line(plan, child, "SDK 关节阻抗会话启动失败: 请求被拒绝[FcStart]")
    launcher.observe_line(
        plan,
        child,
        '[impedance-diagnostic] {"event":"controller_log","phase":"fc_start_failure",'
        '"content":"RCI/ServoJ 故障: historical text"}',
    )
    assert not child.fault
    assert not child.ready
    launcher.observe_line(plan, child, "RCI/ServoJ 故障: reason=pico_impedance_start")
    assert child.fault
    assert not child.ready
