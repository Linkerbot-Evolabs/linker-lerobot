#!/usr/bin/env bash
# Load project-owned JPEG components into a running native ROS component container.
set -eo pipefail
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  printf 'Run this script with bash; do not source it.\n' >&2
  return 2
fi
exec "${LINKER_PYTHON:-python}" -m linker_lerobot.cameras.native_capture "$@"
