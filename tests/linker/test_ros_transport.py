"""CLI transport opt-in must precede ROS startup and preserve custom DDS settings."""

import os
import xml.etree.ElementTree as ET

import pytest

from linker_lerobot.ros2.transport import PROFILE, configure_ros_transport

ENV_KEYS = (
    "RMW_IMPLEMENTATION",
    "FASTRTPS_DEFAULT_PROFILES_FILE",
    "FASTDDS_DEFAULT_PROFILES_FILE",
    "FASTDDS_BUILTIN_TRANSPORTS",
)


@pytest.fixture(autouse=True)
def clean_transport_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    yield
    for key in ENV_KEYS:
        os.environ.pop(key, None)


def test_ui_configures_image_transport_before_loading_server(monkeypatch):
    import uvicorn

    from linker_lerobot.scripts.ui import main

    started = []

    def run(*args, **kwargs):
        started.append(kwargs["factory"])
        assert os.environ["RMW_IMPLEMENTATION"] == "rmw_fastrtps_cpp"
        profile = ET.parse(os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"]).getroot()
        assert profile.find(".//{*}receiveBufferSize").text == "4194304"
        assert profile.find(".//{*}type").text == "UDPv4"
        assert profile.find(".//{*}useBuiltinTransports").text == "false"

    monkeypatch.setattr(uvicorn, "run", run)
    assert main(["--ros-transport", "udp"]) == 0
    configure_ros_transport("udp")  # A reload child may inherit our own profile.
    assert started == [True]


@pytest.mark.parametrize(
    "key,value",
    [
        ("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp"),
        ("FASTRTPS_DEFAULT_PROFILES_FILE", "/custom/network.xml"),
        ("FASTDDS_DEFAULT_PROFILES_FILE", "/custom/network.xml"),
        ("FASTDDS_BUILTIN_TRANSPORTS", "LARGE_DATA"),
    ],
)
def test_transport_preserves_existing_operator_settings(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    before = {k: os.environ.get(k) for k in ENV_KEYS}
    configure_ros_transport("system")
    with pytest.raises(ValueError, match="--ros-transport system"):
        configure_ros_transport("udp")
    assert {k: os.environ.get(k) for k in ENV_KEYS} == before
    assert PROFILE.is_file()
