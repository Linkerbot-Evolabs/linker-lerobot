"""Migration contract tests; never open real camera devices."""

import json
from pathlib import Path

import pytest

from linker_lerobot.cameras.decxin import (
    camera_configs,
    driver_parameters,
    load_profile,
    transport_environment,
    workbench_preset,
)
from linker_lerobot.decxin_profile import bind_profile
from tests.fixtures.decxin import site_profile


def test_validated_role_serial_and_native_eye_geometry(tmp_path):
    path = tmp_path / "site.json"
    path.write_text(json.dumps(site_profile()))
    profile = load_profile(path)
    assert [c["role"] for c in profile["cameras"]] == ["head", "left", "right"]
    assert [(c["usb_width"], c["usb_height"]) for c in profile["cameras"]] == [
        (5184, 1600),
        (4000, 1200),
        (4000, 1200),
    ]
    cameras = camera_configs(profile)
    assert cameras["head_left"]["width"] == 2592 and cameras["head_left"]["height"] == 1600
    assert cameras["left_left"]["width"] == cameras["right_left"]["width"] == 1920
    assert cameras["left_left"]["height"] == cameras["right_left"]["height"] == 1200
    assert all(c["encoding"] == "compressed" and c["fps"] == 30 for c in cameras.values())


def test_packaged_geometry_is_never_a_site_config(tmp_path, monkeypatch):
    from linker_lerobot.cameras import decxin

    geometry = Path(decxin.__file__).with_name("decxin_native30.json")
    assert all(
        set(c) == {"role", "usb_width", "usb_height", "eye_width", "eye_height"}
        for c in json.loads(geometry.read_text())["cameras"]
    )
    with pytest.raises(ValueError, match="site camera profile"):
        load_profile()
    monkeypatch.setattr(decxin, "check_devices", lambda *_: pytest.fail("must not probe devices"))
    for extra in ([], ["--config", str(geometry)]):
        with pytest.raises(SystemExit) as stopped:
            decxin.main(["--output-dir", str(tmp_path / "run"), "--check", *extra])
        assert stopped.value.code == 2
        assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "mutation", ["serial", "geometry", "fps", "decoder", "duplicate", "partial", "device", "prefix"]
)
def test_wrong_profile_is_rejected_without_devices(tmp_path, mutation):
    config = bind_profile(site_profile())
    if mutation == "serial":
        config["cameras"][0]["serial"] = "60.00.TEST"
    elif mutation == "partial":
        del config["cameras"][-1]["device"]
    elif mutation == "device":
        config["cameras"][0]["device"] = "/dev/video0"
    elif mutation == "prefix":
        config["cameras"][0]["serial"] = "C0.00.TEST"
    elif mutation == "geometry":
        config["cameras"][0]["usb_height"] = 1944
    elif mutation == "fps":
        config["fps"] = 15
    elif mutation == "decoder":
        config["decoder"] = "native_hw"
    else:
        config["cameras"][2]["serial"] = config["cameras"][1]["serial"]
        config["cameras"][2]["device"] = config["cameras"][1]["device"]
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_profile(path)


def test_parameters_preserve_capture_and_explicit_calibration(tmp_path):
    camera = bind_profile(site_profile())["cameras"][0]
    parameters = driver_parameters(camera, None)
    assert parameters["image_width"] == 5184 and parameters["image_height"] == 1600
    assert parameters["framerate"] == 30 and parameters["pixel_format"] == "mjpeg2rgb"
    assert parameters["stereo_calibration_file"] == ""
    with pytest.raises(ValueError, match="calibration"):
        driver_parameters(camera, tmp_path)
    path = tmp_path / f"{camera['serial']}.yaml"
    path.write_text("calibration fixture")
    assert driver_parameters(camera, tmp_path)["stereo_calibration_file"] == str(path)


def test_dds_does_not_replace_operator_profile(monkeypatch):
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    monkeypatch.setenv("FASTDDS_DEFAULT_PROFILES_FILE", "/operator/ros.xml")
    with pytest.raises(ValueError, match="already"):
        transport_environment()


def test_commissioning_preset_cannot_move_real_arms_or_hands():
    import draccus

    import linker_lerobot.robots  # noqa: F401
    from lerobot.robots.config import RobotConfig

    preset = workbench_preset(bind_profile(site_profile()))
    robot = draccus.decode(RobotConfig, preset["robot"])
    assert robot.arm.type == "mock" and robot.hand.type == "none" and preset["teleop"] is None
    assert set(robot.cameras) == {"head_left", "left_left", "right_left"}
    assert preset["include_images"] and len(preset["recording"]["ros_topics"]) == 3


@pytest.mark.parametrize("fault", [None, "bytes", "size", "time", "missing"])
def test_mcap_audit_detects_payload_geometry_clock_and_drop_failures(tmp_path, fault):
    import hashlib
    import importlib.util
    import io

    from mcap_ros2.writer import Writer
    from PIL import Image

    path = Path(__file__).resolve().parents[2] / "scripts/decxin_short_regression.py"
    spec = importlib.util.spec_from_file_location("decxin_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    packet = io.BytesIO()
    Image.new("RGB", (8, 6)).save(packet, format="JPEG")
    payload = packet.getvalue()
    expected = {"front": {"topic": "/camera/compressed", "width": 8, "height": 6}}
    if fault == "size":
        expected["front"]["width"] = 16
    hashes, infos = {"front": {}}, {"front": set()}
    bag = tmp_path / "mcap" / "raw.mcap"
    bag.parent.mkdir()
    with bag.open("wb") as stream:
        writer = Writer(stream)
        schema = writer.register_msgdef(
            "sensor_msgs/msg/CompressedImage",
            """std_msgs/Header header
string format
uint8[] data
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
""",
        )
        for i in range(150):
            stamp = 1_000_000_000 + i * 33_333_333
            if fault == "time" and i == 50:
                stamp -= 33_333_333
            hashes["front"][stamp] = "wrong" if fault == "bytes" else hashlib.sha256(payload).hexdigest()
            infos["front"].add(stamp)
            if fault == "missing" and i == 75:
                continue
            writer.write_message(
                "/camera/compressed",
                schema,
                {
                    "header": {
                        "stamp": {"sec": stamp // 10**9, "nanosec": stamp % 10**9},
                        "frame_id": "front",
                    },
                    "format": "jpeg",
                    "data": payload,
                },
                log_time=1_000_000_000 + i * 33_333_333,
            )
        writer.finish()
    result = module.audit(bag, expected, hashes, infos, 5)
    if fault == "missing":
        # One dropped frame is measured rather than silently filled or duplicated.
        assert result["cameras"]["front"]["gaps_over_50ms"] == 1
        assert result["cameras"]["front"]["frames"] == 149
    else:
        assert result["passed"] is (fault is None)


def test_policy_camera_subset_preserves_full_profile_geometry(tmp_path):
    profile = bind_profile(site_profile())
    profile["cameras"] = [camera for camera in profile["cameras"] if camera["role"] in {"head", "right"}]
    path = tmp_path / "policy-cameras.json"
    path.write_text(json.dumps(profile))
    assert set(camera_configs(load_profile(path))) == {"head_left", "right_left"}
    for cameras in ([], [profile["cameras"][0], profile["cameras"][0]]):
        profile["cameras"] = cameras
        path.write_text(json.dumps(profile))
        with pytest.raises(ValueError, match="distinct camera roles"):
            load_profile(path)
