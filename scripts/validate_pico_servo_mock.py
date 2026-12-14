#!/usr/bin/env python3
"""End-to-end native Pico validation against isolated mock hardware only.

Source the built overlay and use a dedicated ROS_DOMAIN_ID before running.
Creates a 26-dimensional direct dataset; never loads the vendor hardware plugin.
"""

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rotation-kp", type=float, default=6.0)
    parser.add_argument("--angular-speed", type=float, default=0.06)
    parser.add_argument("--control-mode", choices=("position", "joint_impedance"), default="position")
    parser.add_argument("--external-wrench-stop", choices=("on", "off"), default="on")
    parser.add_argument(
        "--inherit-fc-threshold",
        action="store_true",
        help="Preserve controller threshold in the mock profile",
    )
    parser.add_argument(
        "--inject-mode-claim-mismatch",
        action="store_true",
        help="Expect mock hardware to reject a controller claiming the other mode; no session is started",
    )
    args = parser.parse_args()
    if os.environ.get("ROS_DOMAIN_ID") in (None, "", "0"):
        raise SystemExit("Set a dedicated nonzero ROS_DOMAIN_ID for this mock test")
    # Refuse an occupied local DDS domain before starting a controller manager.
    # This keeps synthetic Pico messages away from an existing workstation.
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    import rclpy

    probe_context = rclpy.context.Context()
    rclpy.init(args=[], context=probe_context)
    probe = rclpy.create_node("native_pico_mock_domain_probe", context=probe_context)
    try:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            others = [name for name in probe.get_node_names() if name != probe.get_name()]
            if others:
                raise RuntimeError(f"ROS domain is occupied: {others}; select an unused domain")
            time.sleep(0.05)
    finally:
        probe.destroy_node()
        probe_context.shutdown()
    checkout = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["HAND_GESTURE_POSE_DIR"] = str(output / "poses")
    (output / "poses").mkdir()
    spec = importlib.util.spec_from_file_location("run_arm", checkout / "scripts/run_arm.py")
    run_arm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_arm)
    config = {
        "urdf_path": str(checkout / "src/linker_lerobot/assets/ar507_dual_driver.urdf"),
        "update_rate": 100,
        "interpolate_from_desired_state": True,
        "arms": {"left": {}, "right": {}},
    }
    (output / "arm.json").write_text(json.dumps(config))
    preset = json.loads(
        (checkout / "configs/teleop/ar507_o6_dual_pico_no_camera_servo.json")
        .read_text()
        .replace("@PROJECT_ROOT@", str(checkout))
    )
    if args.control_mode == "joint_impedance":
        # Synthetic test parameters; these are not a real-hardware task profile.
        for side in ("left", "right"):
            preset["robot"][f"{side}_arm"].update(
                control_mode="joint_impedance",
                impedance_profile={
                    "name": "isolated-mock-only",
                    "joint_stiffness": [100.0] * 4 + [50.0] * 3,
                    "max_command_velocity": [0.3] * 7,
                    "max_external_force_n": 10.0,
                    "max_external_torque_nm": 2.0,
                    "fc_joint_position_safety_threshold_rad": float(np.deg2rad(3.0)),
                },
            )
    if args.control_mode == "joint_impedance" and args.external_wrench_stop == "off":
        for side in ("left", "right"):
            profile = preset["robot"][f"{side}_arm"]["impedance_profile"]
            profile["external_wrench_stop_enabled"] = False
            profile.pop("max_external_force_n")
            profile.pop("max_external_torque_nm")
    if args.control_mode == "joint_impedance" and args.inherit_fc_threshold:
        for side in ("left", "right"):
            preset["robot"][f"{side}_arm"]["impedance_profile"]["fc_joint_position_safety_threshold_rad"] = (
                None
            )
    (output / "preset.json").write_text(json.dumps(preset))
    xml, params = run_arm.build_spec(
        output / "arm.json",
        mock=True,
        pico_preset=output / "preset.json",
    )
    root = ET.fromstring(xml)
    controls = root.findall("ros2_control")
    assert controls and all(
        control.findtext("hardware/plugin") == "linker_pico_servo/MockSystem" for control in controls
    ), "Mock validation must never load a physical hardware plugin"
    q0 = [2.121544565, -1.170222411, -1.660752795, 0.926873137, -1.379814281, 0.316870097, 0.122649434]
    for control in root.findall("ros2_control"):
        for i, j in enumerate(control.findall("joint")):
            j.find("state_interface[@name='position']/param").text = str(q0[i])
    (output / "description.xml").write_text(ET.tostring(root, encoding="unicode"))
    (output / "params.json").write_text(json.dumps(params))
    # Rebuild params in the launch process, as production does. A JSON round trip
    # removes shared-container identity and used to hide invalid YAML aliases.
    launch_code = """
import importlib.util
import sys
from pathlib import Path
root, output = map(Path, sys.argv[1:3])
reject_mode = sys.argv[3] == "1"
spec = importlib.util.spec_from_file_location('run_arm', root / 'scripts/run_arm.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_, params = m.build_spec(output / 'arm.json', mock=True,
                        pico_preset=output / 'preset.json')
if reject_mode:
    for name, settings in params.items():
        if name.endswith('_arm_controller'):
            mode = settings['ros__parameters']['control_mode']
            settings['ros__parameters']['control_mode'] = 'position' if mode == 'joint_impedance' else 'joint_impedance'
            settings['ros__parameters']['control_profile_fingerprint'] = '' if mode == 'joint_impedance' else '0' * 64
raise SystemExit(m.run((output / 'description.xml').read_text(), params, mock=True))
"""
    log = (output / "mock-driver.log").open("w")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            launch_code,
            str(checkout),
            str(output),
            "1" if args.inject_mode_claim_mismatch else "0",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    ctx = None
    robot = None
    stop = threading.Event()
    thread = None
    session = None
    health_proc = None
    health_log = None
    records = []
    try:
        if args.inject_mode_claim_mismatch:
            deadline = time.monotonic() + 20
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            driver_log = (output / "mock-driver.log").read_text()
            assert proc.poll() not in (None, 0), driver_log[-6000:]
            assert "prepare command mode switch" in driver_log.lower(), driver_log[-6000:]
            report = {
                "mock_only": True,
                "mode_claim_mismatch_rejected": True,
                "control_mode": args.control_mode,
                "external_wrench_stop_enabled": args.external_wrench_stop == "on",
                "inherit_fc_threshold": args.inherit_fc_threshold,
            }
            (output / "smoke-result.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
            return
        from roboteleop_msgs.msg import PicoState
        from rokae_control_msgs.msg import PicoServoState
        from rosidl_runtime_py.convert import message_to_ordereddict
        from std_msgs.msg import String

        from linker_lerobot.robots import LinkerArmHandRobot
        from linker_lerobot.robots.config import LinkerArmHandRobotConfig
        from linker_lerobot.ros2.context import Ros2Context
        from linker_lerobot.teleoperators.pico.config import LinkerPicoTeleopConfig

        # Exercise the same read-only readiness protocol used by the real launcher,
        # before publishing Pico input or claiming a Session lease.
        health_spec = importlib.util.spec_from_file_location(
            "_native_mock_launcher", checkout / "scripts/teleop_station.py"
        )
        launcher = importlib.util.module_from_spec(health_spec)
        sys.modules[health_spec.name] = launcher
        health_spec.loader.exec_module(launcher)
        expected = launcher.arm_health_contract(SimpleNamespace(mode="pico-dual", preset=preset))
        health_path = output / "arm-health.log"
        health_log = health_path.open("w")
        health_proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(checkout / "scripts/teleop_arm_health.py"),
                "--expected",
                json.dumps(expected),
                "--report-jsonl",
                str(output / "arm-health.jsonl"),
            ],
            stdout=health_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        observed = launcher.Child("arm", proc)
        consumed = 0
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if proc.poll() is not None or health_proc.poll() is not None:
                raise RuntimeError(
                    "mock driver/observer exited: "
                    + (output / "mock-driver.log").read_text()[-6000:]
                    + health_path.read_text()
                )
            text = health_path.read_text()
            lines = text.splitlines()
            if text and not text.endswith("\n"):
                lines = lines[:-1]
            for line in lines[consumed:]:
                if line.startswith("ARM_HEALTH "):
                    launcher.observe_health(
                        observed, json.loads(line.removeprefix("ARM_HEALTH ")), time.monotonic()
                    )
            consumed = len(lines)
            if observed.fault:
                raise RuntimeError("Mock arm readiness failed: " + observed.fault)
            if observed.ready:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("Mock readiness observer timed out: " + health_path.read_text())
        ctx = Ros2Context.acquire(node_name="pico_servo_isolated_smoke")
        preset = json.loads((output / "preset.json").read_text())
        for side in ["left", "right"]:
            preset["robot"][f"{side}_arm"]["recovery_enabled"] = False
            preset["robot"][f"{side}_hand"] = {"type": "none"}
            preset["teleop"]["side_overrides"][side].update(
                rotation_kp=args.rotation_kp, angular_speed_rad_s=args.angular_speed
            )
        cfg = draccus.decode(
            LinkerArmHandRobotConfig, {k: v for k, v in preset["robot"].items() if k != "type"}
        )
        tele = draccus.decode(
            LinkerPicoTeleopConfig, {k: v for k, v in preset["teleop"].items() if k != "type"}
        )
        robot = LinkerArmHandRobot(cfg)
        robot.connect()
        from rokae_control_msgs.srv import ConfigurePicoServo

        for arm in robot.arms.values():
            try:
                arm._call(ConfigurePicoServo.Request(session_id="old-client", protocol_version=1))
            except RuntimeError as exc:
                assert "protocol version mismatch" in str(exc), exc
            else:
                raise AssertionError("old protocol unexpectedly configured the controller")
            for requested_mode, fingerprint in (
                ("position" if args.control_mode == "joint_impedance" else "joint_impedance", ""),
                (args.control_mode, "f" * 64),
            ):
                try:
                    arm._call(
                        ConfigurePicoServo.Request(
                            session_id="mismatched-client",
                            protocol_version=2,
                            control_mode=requested_mode,
                            control_profile_fingerprint=fingerprint,
                        )
                    )
                except RuntimeError as exc:
                    assert "mode/profile differs" in str(exc), exc
                else:
                    raise AssertionError(
                        "mismatched execution identity unexpectedly configured the controller"
                    )
            arm.configure_servo(tele, "isolated-smoke")
            arm.assert_control_ready()
            diagnostic = arm.diagnostics()
            assert diagnostic["control_mode"] == args.control_mode, diagnostic
            assert diagnostic["control_profile_applied"], diagnostic
            assert diagnostic["protocol_version"] == 2, diagnostic
        frames = ctx.publisher(PicoState, "/pico/state")
        diagnostics = ctx.publisher(String, "/pico/input_status")
        shared = SimpleNamespace(grip=False, x=0.0, angle=0.0, enabled=True, stream=True, heartbeats=True)
        _caches = [
            ctx.subscribe(
                PicoServoState,
                f"/{side}_arm_controller/accepted",
                transform=lambda m: records.append(dict(message_to_ordereddict(m))),
            )
            for side in ["left", "right"]
        ]

        def publish():
            i = 0
            while not stop.is_set():
                if shared.stream:
                    m = PicoState()
                    m.controller_timestamp_ns = time.time_ns()
                    for side in ["left", "right"]:
                        getattr(m, side + "_controller_pose").orientation.w = np.cos(shared.angle / 2)
                        getattr(m, side + "_controller_pose").orientation.y = np.sin(shared.angle / 2)
                        getattr(m, side + "_controller_pose").position.z = -shared.x
                        getattr(m, side + "_controller").grip = 1.0 if shared.grip else 0.0
                    frames.publish(m)
                    if i % 9 == 0:
                        diagnostics.publish(
                            String(
                                data=json.dumps(
                                    {
                                        "connection_epoch": "smoke:1",
                                        "device_connected": True,
                                        "tracking_valid": True,
                                        "tracking_fault": "",
                                        "controllers_present": {"left": True, "right": True},
                                        "controller_loss_seq": {"left": 0, "right": 0},
                                    }
                                )
                            )
                        )
                if i % 3 == 0 and shared.heartbeats:
                    for arm in robot.arms.values():
                        arm.heartbeat(enabled=shared.enabled)
                i += 1
                stop.wait(1 / 90)

        thread = threading.Thread(target=publish)
        thread.start()

        def wait_input_ack(engaged, timeout=3.0):
            # DDS discovery/callback scheduling is not a fixed-duration operation.
            # Never move the synthetic controller until BOTH arms acknowledge the
            # neutral baseline and then the clutch at that unchanged pose.
            deadline = time.monotonic() + timeout
            stable_since = None
            states = {}
            while time.monotonic() < deadline:
                states = {side: arm.diagnostics() for side, arm in robot.arms.items()}
                matches = all(
                    state.get("ready")
                    and state.get("enabled")
                    and state.get("engaged") is engaged
                    and state.get("status") == ("tracking" if engaged else "hold")
                    and state.get("age_s", float("inf")) < 0.1
                    for state in states.values()
                )
                if matches:
                    stable_since = stable_since or time.monotonic()
                    if time.monotonic() - stable_since >= 0.15:
                        return
                else:
                    stable_since = None
                time.sleep(0.01)
            raise AssertionError(f"Mock input acknowledgement timed out: {states}")

        wait_input_ack(False)
        initial = {s: robot._fk[s].fk(robot.arms[s].read_state().q)[0] for s in robot.sides}
        shared.grip = True
        wait_input_ack(True)
        for i in range(90):
            shared.x = 0.02 * (i + 1) / 90
            time.sleep(1 / 90)
        time.sleep(1.5)
        targets = robot.send_action({})
        displacement = {
            s: (robot._fk[s].fk(robot.arms[s].read_state().q)[0] - initial[s]).tolist() for s in robot.sides
        }
        assert len(targets) == 14
        for s, d in displacement.items():
            assert d[0] > 0.004, (s, d, robot.arms[s].diagnostics())
        # Exercise the new request, controller gain echo and accepted telemetry in ROS.
        # This mock plant follows targets immediately; feedback-lag timing is tested
        # separately by the production-core C++ replay, not by this smoke test.
        from scipy.spatial.transform import Rotation

        initial_rotation = {s: robot._fk[s].fk(robot.arms[s].read_state().q)[1] for s in robot.sides}
        for i in range(90):
            shared.angle = np.deg2rad(30) * (i + 1) / 90
            time.sleep(1 / 90)
        time.sleep(max(0.5, np.deg2rad(18) / args.angular_speed + 0.5))
        rotation_deg = {}
        for s in robot.sides:
            orientation = robot._fk[s].fk(robot.arms[s].read_state().q)[1]
            rotation_deg[s] = float(
                np.rad2deg(
                    (
                        Rotation.from_quat(orientation) * Rotation.from_quat(initial_rotation[s]).inv()
                    ).magnitude()
                )
            )
            assert abs(rotation_deg[s] - 30 * tele.side_config(s).rotation_scale) < 1, (s, rotation_deg)
            diag = robot.arms[s].diagnostics()
            assert diag["rotation_kp"] == args.rotation_kp, diag
            assert "requested_angular_speed_rad_s" in diag
            assert "rotation_speed_limited" in diag
        shared.grip = False
        time.sleep(0.2)
        before = {s: robot.arms[s].read_state().q.copy() for s in robot.sides}
        shared.x = 0.1
        time.sleep(0.3)
        for s in robot.sides:
            assert np.max(np.abs(robot.arms[s].read_state().q - before[s])) < 0.002
        shared.grip = True
        time.sleep(0.1)
        shared.x = 0.11
        time.sleep(0.1)
        shared.stream = False
        time.sleep(0.65)
        for s in robot.sides:
            assert not robot.arms[s].diagnostics()["engaged"]
        shared.stream = True
        time.sleep(0.3)
        for s in robot.sides:
            assert not robot.arms[s].diagnostics()["engaged"]
        shared.grip = False
        time.sleep(0.2)
        with (output / "accepted.jsonl").open("w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        shared.heartbeats = False
        robot.disconnect()
        robot = None
        from linker_lerobot.data.models import Task
        from linker_lerobot.data.recording import RecordingSelection
        from linker_lerobot.recording import Session, SessionConfig
        from linker_lerobot.robots.config import MockHandConfig

        cfg.left_hand = MockHandConfig(model="o6")
        cfg.right_hand = MockHandConfig(model="o6")
        session = Session(
            SessionConfig(
                robot=cfg,
                teleop=tele,
                fps=30,
                mode="direct",
                include_images=False,
                data_root=output / "data",
                dataset_root=output / "dataset",
                dataset_repo_id="local/native-pico-mock",
                recording=RecordingSelection(camera_names=[], ros_topics=[]),
            )
        )
        # This harness has launched MockSystem in an isolated DDS domain. Keep
        # the real compute lock throughout the test; Session normally requests
        # a control lease for this native backend, so adapt only that synchronous
        # test call to a nested compute lease. Production acquisition is unchanged.
        from unittest.mock import patch

        from linker_lerobot.runtime_resources import resources

        manager = resources()
        assert manager.status()["mode"] == "compute", "Mock validation must retain compute exclusion"
        acquire = manager.acquire
        with patch.object(manager, "acquire", lambda _mode, label: acquire("compute", label)):
            session.start()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            snap = session.snapshot()
            if snap["state"] == "error":
                raise RuntimeError(snap["error"])
            if (
                snap["state"] == "teleop"
                and snap.get("teleop", {}).get("fresh")
                and (not snap["teleop"].get("waiting_for_reengage"))
            ):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError("Native Session did not become ready")
        session.start_episode(
            Task(id="native-mock", name="native Pico mock", description="test independent control")
        ).result(timeout=10)
        shared.grip = True
        for i in range(60):
            shared.x = 0.11 + 0.01 * (i + 1) / 60
            time.sleep(1 / 60)
        shared.grip = False
        time.sleep(0.2)
        session.stop_episode(valid=True).result(timeout=10)
        session.stop()
        if session.failure:
            raise session.failure
        info = json.loads((output / "dataset/meta/info.json").read_text())
        assert info["fps"] == 30
        assert len(info["features"]["action"]["names"]) == 26
        from linker_lerobot.recording.control_stream import read_control_stream

        controls = list((output / "data/episodes").glob("*/control.mcap"))
        assert len(controls) == 1
        checked = 0
        for record, _ in read_control_stream(controls[0]):
            if not record["action_valid"]:
                continue
            for side in ("left", "right"):
                dispatch = record["dispatch"][f"{side}_arm"]
                assert dispatch["source"] == "native_pico_accepted"
                for index in range(7):
                    key = f"{side}_arm.{side[0]}_joint_{index + 1}.pos"
                    assert record["action"][key] == dispatch["sent"][index]
                    assert record["requested_action"][key] == dispatch["requested"][index]
                    assert record["pre_clamp_action"][key] == dispatch["requested"][index]
            checked += 1
        assert checked >= 25
        with (output / "accepted.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")
        dataset_info = {
            "fps": info["fps"],
            "action_dimensions": len(info["features"]["action"]["names"]),
            "total_frames": info["total_frames"],
        }
        journal_text = (output / "arm-health.jsonl").read_text()
        journal_lines = journal_text.splitlines()
        if journal_text and not journal_text.endswith("\n"):
            journal_lines = journal_lines[:-1]
        snapshots = [json.loads(line) for line in journal_lines]
        assert any(
            report.get("ready")
            and all(
                len(arm.get("joint_names", [])) == 7
                and len((arm.get("last_sample") or {}).get("measured", [])) == 7
                and len((arm.get("last_sample") or {}).get("sent_reference", [])) == 7
                for arm in report.get("arms", {}).values()
            )
            for report in snapshots
        ), "Readiness observer did not preserve complete joint diagnostics"
        report = {
            "displacement_m": displacement,
            "rotation_degrees": rotation_deg,
            "rotation_kp": args.rotation_kp,
            "angular_speed_rad_s": args.angular_speed,
            "records": len(records),
            "arm_action_dimensions": len(targets),
            "dataset": dataset_info,
            "driver_pid": proc.pid,
            "launcher_readiness_verified": True,
            "read_only_joint_journal_verified": True,
            "mock_only": True,
            "control_mode": args.control_mode,
            "external_wrench_stop_enabled": args.external_wrench_stop == "on",
            "inherit_fc_threshold": args.inherit_fc_threshold,
        }
        (output / "smoke-result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        if session:
            session.stop()
        stop.set()
        if thread:
            thread.join(2)
        if robot:
            try:
                robot.disconnect()
            except Exception as e:
                print("cleanup:", e)
        if ctx:
            ctx.release()
        # Retain matched execution telemetry even when an assertion fails.
        with (output / "accepted-diagnostics.jsonl").open("w") as diagnostic_file:
            for item in records:
                diagnostic_file.write(json.dumps(item) + "\n")
        if health_proc and health_proc.poll() is None:
            os.killpg(health_proc.pid, signal.SIGINT)
            try:
                health_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                health_proc.terminate()
                health_proc.wait(timeout=5)
        if health_log:
            health_log.close()
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
        log.close()


if __name__ == "__main__":
    from linker_lerobot.runtime_resources import compute_lease

    with compute_lease("isolated native Pico mock validation"):
        main()
