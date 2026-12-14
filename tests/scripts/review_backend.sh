#!/usr/bin/env bash
# Test-only stdio bridge: no listening socket, ROS node or hardware connection.
set -e
REVIEW_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REVIEW_ROOT"
source "${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
ROS_WORKSPACE="${LINKER_ROS_WORKSPACE:-$PWD/ros2_ws}"
if [[ -f "$ROS_WORKSPACE/install/local_setup.bash" ]]; then source "$ROS_WORKSPACE/install/local_setup.bash"; fi
export ROS_DOMAIN_ID="${LINKER_TEST_ROS_DOMAIN_ID:-191}" ROS_LOCALHOST_ONLY=1
REVIEW_PYTHON="$(command -v "${LINKER_PYTHON:-python}")"
# The offline API helper owns the lease after exec, so decorated operations and
# Jobs reenter its own process. The Playwright parent must not hold compute.
exec "$REVIEW_PYTHON" "$REVIEW_ROOT/src/linker_lerobot/runtime_resources.py" compute -- \
  "$REVIEW_PYTHON" -u "$REVIEW_ROOT/tests/scripts/review_backend.py" "$@"
