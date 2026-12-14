"""Opt-in Fast DDS transport for raw images; configure before rclpy.init()."""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)
PROFILE = Path(__file__).with_name("udp_images.xml")
BUFFER_BYTES = 4 * 1024 * 1024


def configure_ros_transport(mode: str) -> None:
    if mode == "system":
        return
    if mode != "udp":
        raise ValueError(f"Unknown ROS transport: {mode!r}")
    rmw = os.environ.get("RMW_IMPLEMENTATION", "")
    if rmw and rmw not in ("rmw_fastrtps_cpp", "rmw_fastrtps_dynamic_cpp"):
        raise ValueError(f"--ros-transport udp requires Fast DDS; {rmw} needs --ros-transport system")
    # Keep the operator's own DDS profiles intact, including on a reload child.
    for key in ("FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE"):
        value = os.environ.get(key)
        if value and Path(value).expanduser().resolve() != PROFILE.resolve():
            raise ValueError(f"{key} is already set; use --ros-transport system for your custom profile")
    if os.environ.get("FASTDDS_BUILTIN_TRANSPORTS"):
        raise ValueError("FASTDDS_BUILTIN_TRANSPORTS is already set; use --ros-transport system")
    if not PROFILE.is_file():
        raise ValueError(f"ROS image transport profile is missing: {PROFILE}")
    os.environ["RMW_IMPLEMENTATION"] = rmw or "rmw_fastrtps_cpp"
    os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(PROFILE)
    os.environ["FASTDDS_DEFAULT_PROFILES_FILE"] = str(PROFILE)
    logger.info("ROS transport: UDPv4, requested socket buffers=4 MiB, profile=%s", PROFILE)
    for setting in ("rmem_max", "wmem_max"):
        path = Path("/proc/sys/net/core") / setting
        try:
            maximum = int(path.read_text().strip())
        except (OSError, ValueError):
            continue
        if maximum < BUFFER_BYTES:
            logger.warning(
                "net.core.%s=%d limits the requested %d-byte DDS buffer; "
                "check the host's socket limits before raw-image acceptance",
                setting,
                maximum,
                BUFFER_BYTES,
            )
