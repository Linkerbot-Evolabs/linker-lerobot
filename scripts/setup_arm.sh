#!/usr/bin/env bash
# Build rokae_control_msgs, roboteleop_msgs and linker_pico_servo in this checkout.
# The Rokae vendor arm driver/SDK is an optional external plugin; it is not built here.
# Does not start any nodes.
set -euo pipefail
LINKER_CHECKOUT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINKER_BUILD_PYTHON="${LINKER_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$LINKER_CHECKOUT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$LINKER_BUILD_PYTHON" -m linker_lerobot.scripts.build_arm "$@"
