"""Regressions for message sources, isolation and actual package resources."""

from types import SimpleNamespace

import pytest

from linker_lerobot.abi_check import gpu_arch_supported
from linker_lerobot.scripts import build_ros_messages as builder
from tests.linker.conftest import requires_hand


def test_packaged_message_resources_are_complete():
    for source in builder.package_sources("core").values():
        assert (source / "CMakeLists.txt").is_file()
        assert (source / "package.xml").is_file()
        assert list((source / "msg").glob("*.msg"))


@requires_hand
def test_full_build_links_public_primitive_messages(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DISTRO", "jazzy")
    calls = []

    def capture(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(builder.subprocess, "run", capture)
    assert builder.main(["--profile", "full", "--workspace", str(tmp_path)]) == 0
    for name in ("hand_force_msg", "hand_gesture_primitives_msgs", "robot_perception_msgs"):
        source = builder.package_sources("full")[name]
        assert source.parent.parent.name == "primitive"
        assert (tmp_path / "src" / name).resolve() == source.resolve()
        assert name in calls[0]


def test_first_build_creates_links_and_repeated_build_reuses_them(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DISTRO", "jazzy")
    monkeypatch.setenv(
        "PYTHONPATH", "/unrelated/conda/site-packages:/opt/ros/jazzy/lib/python3.12/site-packages"
    )
    calls = []

    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(builder.subprocess, "run", capture)
    for _ in range(2):
        assert builder.main(["--profile", "core", "--workspace", str(tmp_path)]) == 0
    for name, path in builder.package_sources("core").items():
        assert (tmp_path / "src" / name).resolve() == path.resolve()
    command, kwargs = calls[-1]
    assert command[:3] == ["/usr/bin/python3.12", "-m", "colcon"]
    assert kwargs["env"]["PATH"] == "/usr/bin:/bin"
    assert "conda" not in kwargs["env"]["PYTHONPATH"]
    assert "-DPython3_EXECUTABLE=/usr/bin/python3.12" in command


def test_existing_user_source_is_never_overwritten(tmp_path):
    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "user.txt").write_text("keep")
    source = builder.package_sources("core")["roboteleop_msgs"]
    with pytest.raises(ValueError, match="Refusing"):
        builder.link_package(source, destination)
    assert (destination / "user.txt").read_text() == "keep"


def test_live_foreign_link_is_not_replaced(tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    target = tmp_path / "linked"
    target.symlink_to(foreign)
    with pytest.raises(ValueError, match="Different package"):
        builder.link_package(builder.package_sources("core")["roboteleop_msgs"], target)
    assert target.resolve() == foreign


def test_gpu_architecture_is_not_inferred_from_device_detection():
    assert not gpu_arch_supported((12, 0), ["sm_80", "sm_90"])
    assert gpu_arch_supported((8, 6), ["sm_80"])
    assert not gpu_arch_supported((8, 0), ["sm_86"])


def test_pico_help_and_port_validation_do_not_start_ros(monkeypatch):
    from linker_lerobot.scripts.pico_bridge import bridge_arguments

    with pytest.raises(SystemExit) as result:
        bridge_arguments(["--help"])
    assert result.value.code == 0
    with pytest.raises(SystemExit) as result:
        bridge_arguments(["--tcp-port", "65536"])
    assert result.value.code == 2
    monkeypatch.setenv("LINKER_PICO_TCP_PORT", "63001")
    args = bridge_arguments(["--grpc-port", "60062", "--ros-args", "-p", "pico.grpc_bind_host:=127.0.0.1"])
    assert "pico.device_tcp_port:=63001" in args
    assert "pico.grpc_port:=60062" in args
    assert "pico.device_udp_broadcast_port:=29888" in args
    assert args[-1] == "pico.grpc_bind_host:=127.0.0.1"
