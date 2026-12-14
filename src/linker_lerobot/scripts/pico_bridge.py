"""Run the standalone Pico bridge, publishing /pico/state without an external workspace."""

from __future__ import annotations

import argparse
import os

DEFAULT_PORTS = {"grpc_port": 60061, "tcp_port": 63901, "udp_port": 29888}
ROS_PARAMETERS = {
    "grpc_port": "pico.grpc_port",
    "tcp_port": "pico.device_tcp_port",
    "udp_port": "pico.device_udp_broadcast_port",
}


def port(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if not 1 <= result <= 65535:
        raise argparse.ArgumentTypeError("port must be in 1..65535")
    return result


def bridge_arguments(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in DEFAULT_PORTS.items():
        environment = f"LINKER_PICO_{name.upper()}"
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=port,
            default=os.environ.get(environment, str(default)),
            help=f"default {default}; override with ${environment}",
        )
    args, ros_args = parser.parse_known_args(argv)
    if ros_args and ros_args[0] != "--ros-args":
        parser.error("unknown arguments: " + " ".join(ros_args))
    forwarded = ["linker-pico-bridge", "--ros-args"]
    for name, parameter in ROS_PARAMETERS.items():
        forwarded += ["-p", f"{parameter}:={getattr(args, name)}"]
    # Explicit ROS parameter overrides remain compatible with previous callers.
    return forwarded + (ros_args[1:] if ros_args else [])


def main(argv: list[str] | None = None) -> int:
    ros_args = bridge_arguments(argv)
    from linker_lerobot.pico.pico_teleop_pkg import pico_teleop_node

    pico_teleop_node.main(ros_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
