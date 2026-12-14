#!/usr/bin/env bash
# Build package resources with the active project interpreter and the host ROS toolchain.
set -euo pipefail
LINKER_CHECKOUT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINKER_BUILD_PYTHON="${LINKER_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$LINKER_CHECKOUT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$LINKER_BUILD_PYTHON" -m linker_lerobot.scripts.build_ros_messages \
  --workspace "${LINKER_ROS_WORKSPACE:-$LINKER_CHECKOUT/ros2_ws}" "$@"
