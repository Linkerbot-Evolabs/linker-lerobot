#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$(command -v "${LINKER_PYTHON:-python}" || true)"
[[ -x "$PYTHON" ]] || { echo "[run_mock_workbench] python not found; source scripts/activate_linker.sh" >&2; exit 1; }
export LINKER_PYTHON="$PYTHON"
PORT=8899
for ((i = 1; i <= $#; i++)); do
  arg="${!i}"
  case "$arg" in
    --port)
      i=$((i + 1))
      [[ $i -le $# ]] && PORT="${!i}"
      ;;
    --port=*) PORT="${arg#*=}" ;;
  esac
done
if ! "$PYTHON" - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    # Match uvicorn: without SO_REUSEADDR a previous run's TIME_WAIT sockets
    # look like a live listener, and `ss -ltnp` shows nothing to blame.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        raise SystemExit(1)
PY
then
  echo "[run_mock_workbench] port $PORT is already in use; inspect it with: ss -ltnp 'sport = :$PORT'" >&2
  exit 98
fi
source "${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
ROS_WORKSPACE="${LINKER_ROS_WORKSPACE:-$ROOT/ros2_ws}"
if [[ -f "$ROS_WORKSPACE/install/setup.bash" ]]; then
  source "$ROS_WORKSPACE/install/setup.bash"
fi
export ROS_DOMAIN_ID="${LINKER_MOCK_ROS_DOMAIN_ID:-91}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/linker-mock-ros-logs}"
export HF_HOME="${HF_HOME:-/tmp/linker-mock-hf-cache}"
export PYTHONFAULTHANDLER=1
if [[ -n "${LINKER_CI_RUNTIME:-}" ]]; then
  # The UI must own this lease after exec: its in-process Jobs then reenter the
  # same manager, while any separate real controller still sees the global lock.
  exec "$PYTHON" "$ROOT/src/linker_lerobot/runtime_resources.py" compute -- \
    "$PYTHON" -m linker_lerobot.scripts.ui --mock "$@"
fi
exec "$PYTHON" -m linker_lerobot.scripts.ui --mock "$@"
