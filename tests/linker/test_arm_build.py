"""Pico servo and message builds must use the selected workspace and the apt ROS ABI."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from linker_lerobot.scripts import build_arm as builder


@pytest.fixture
def build_context(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DISTRO", "jazzy")
    monkeypatch.setenv("LINKER_ROS_WORKSPACE", str(tmp_path / "configured-workspace"))
    calls = []

    def capture(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(builder.subprocess, "run", capture)
    return tmp_path, calls


def test_build_uses_configured_workspace_and_reuses_message_links(build_context):
    root, calls = build_context
    workspace = root / "configured-workspace"
    sources = builder.arm_package_sources()
    assert set(sources) == {"rokae_control_msgs", "roboteleop_msgs", "linker_pico_servo"}
    for _ in range(2):
        assert builder.main([]) == 0
    for name, source in sources.items():
        assert (workspace / "src" / name).resolve() == source.resolve()
    command, kwargs = calls[-1]
    assert kwargs["cwd"] == workspace
    selected = command[command.index("--packages-select") + 1 : command.index("--cmake-args")]
    assert selected == ["rokae_control_msgs", "roboteleop_msgs", "linker_pico_servo"]
    assert command[3] == "build"


def test_explicit_workspace_override_environment(build_context):
    root, calls = build_context
    destination = root / "explicit workspace"
    assert builder.main(["--workspace", str(destination)]) == 0
    assert calls[-1][1]["cwd"] == destination
    assert not (root / "configured-workspace").exists()


def test_arm_build_discards_conda_compilers_libraries_and_other_overlays(build_context, monkeypatch):
    _, calls = build_context
    poison = {
        "PATH": "/conda/bin:/usr/bin",
        "PYTHONPATH": "/conda/lib/python3.12/site-packages:/foreign/overlay",
        "PYTHONHOME": "/conda",
        "CONDA_PREFIX": "/conda",
        "CONDA_BUILD_SYSROOT": "/conda/sysroot",
        "CC": "/conda/bin/x86_64-conda-linux-gnu-cc",
        "CXX": "/conda/bin/x86_64-conda-linux-gnu-c++",
        "CFLAGS": "-I/conda/include",
        "LDFLAGS": "-L/conda/lib",
        "CPATH": "/conda/include",
        "LIBRARY_PATH": "/conda/lib",
        "PKG_CONFIG_PATH": "/conda/lib/pkgconfig",
        "CMAKE_TOOLCHAIN_FILE": "/conda/toolchain.cmake",
        "CMAKE_PREFIX_PATH": "/conda:/foreign/overlay",
        "AMENT_PREFIX_PATH": "/foreign/overlay",
        "COLCON_PREFIX_PATH": "/foreign/overlay",
        "LD_LIBRARY_PATH": "/conda/lib:/foreign/overlay/lib",
    }
    for name, value in poison.items():
        monkeypatch.setenv(name, value)
    assert builder.main([]) == 0
    command, kwargs = calls[-1]
    environment = kwargs["env"]
    assert command[:3] == ["/usr/bin/python3.12", "-m", "colcon"]
    assert environment["PATH"] == "/usr/bin:/bin"
    assert environment["PYTHONPATH"] == "/opt/ros/jazzy/lib/python3.12/site-packages"
    assert environment["CMAKE_PREFIX_PATH"] == environment["AMENT_PREFIX_PATH"] == "/opt/ros/jazzy"
    for name in poison:
        assert "/conda" not in environment.get(name, "")
        assert "/foreign" not in environment.get(name, "")
    assert "-DPython3_EXECUTABLE=/usr/bin/python3.12" in command
    assert "-DCMAKE_C_COMPILER=/usr/bin/cc" in command
    assert "-DCMAKE_CXX_COMPILER=/usr/bin/c++" in command
    assert "-DBUILD_TESTING=ON" in command


@pytest.mark.parametrize("foreign_link", [False, True])
def test_build_preserves_user_sources(build_context, foreign_link):
    root, calls = build_context
    destination = root / "configured-workspace/src/linker_pico_servo"
    destination.parent.mkdir(parents=True)
    if foreign_link:
        foreign = root / "foreign-source"
        foreign.mkdir()
        destination.symlink_to(foreign, target_is_directory=True)
    else:
        destination.mkdir()
    (destination / "user.txt").write_text("keep")
    with pytest.raises(SystemExit) as result:
        builder.main([])
    assert result.value.code == 2
    assert (destination / "user.txt").read_text() == "keep"
    assert destination.is_symlink() == foreign_link
    assert not calls


def test_wrong_ros_cannot_start_build(build_context, monkeypatch):
    _, calls = build_context
    monkeypatch.setenv("ROS_DISTRO", "humble")
    with pytest.raises(SystemExit):
        builder.main([])
    assert not calls


def test_build_propagates_colcon_failure(build_context, monkeypatch):
    monkeypatch.setattr(builder.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=42))
    assert builder.main([]) == 42
