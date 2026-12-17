#!/usr/bin/env bash
# Linux x86_64 workstation launcher. All paths may be overridden for another site.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
subcommand="${1:-serve}"
if (($#)); then shift; fi
case "$subcommand" in
    setup|doctor|serve|station|headset|baseline|fast-rua) ;;
    *) echo "Usage: $0 [setup|doctor|serve|station|headset|baseline|fast-rua] [--config FILE] [--port PORT]" >&2; exit 2 ;;
esac
config="${LINKER_SIM_CONFIG:-$repo/configs/simulation/dual_o6_durian_in_box.toml}"
venv="${LINKER_SIM_VENV:-$HOME/.venvs/linker-sim}"
# A legacy standalone setup installs model dependencies in its own venv.
# Never run that installer against the activated ROS capture environment.
if [[ "$subcommand" != setup && -z "${LINKER_SIM_VENV:-}" && "${LINKER_REPO_ROOT:-}" == "$repo" && -n "${CONDA_PREFIX:-}" ]]; then
    venv="$CONDA_PREFIX"
fi
python_bin="$venv/bin/python"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$subcommand" == setup ]]; then
    if [[ ! -x "$python_bin" ]]; then
        python3.12 -m venv "$venv"
    fi
    if ! "$python_bin" -c 'import av, mujoco, aiohttp, httpx, scipy, torch, accelerate; from lerobot.datasets.lerobot_dataset import LeRobotDataset; from lerobot.policies.pi05.modeling_pi05 import PI05Policy' >/dev/null 2>&1; then
        "$python_bin" -m ensurepip --upgrade
        "$python_bin" -m pip install --constraint "$repo/constraints/pi05-py312-amd64.lock" --editable "$repo[sim_workbench]"
    fi
    subcommand=doctor
fi
if [[ ! -x "$python_bin" ]]; then
    echo "Missing $python_bin. Run $0 setup to provision this environment." >&2
    exit 1
fi
if [[ "$subcommand" == headset ]]; then
    exec "$python_bin" -m linker_lerobot.scripts.headset_gateway "$@"
fi
if [[ "$subcommand" == station || "$subcommand" == doctor ]]; then
    ros_setup="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
    if [[ -r "$ros_setup" ]]; then
        # Keep an active station overlay. A fresh shell needs Jazzy for the MCAP recorder.
        if [[ -z "${AMENT_PREFIX_PATH:-}" ]] || ! "$python_bin" -c 'from rclpy.node import Node' >/dev/null 2>&1; then
            set +u  # ament setup scripts inspect optional, unset variables
            source "$ros_setup"
            set -u
        fi
    fi
    # Use the same gesture implementation as the collection station.
    export PYTHONPATH="$repo/third_party/primitive/hand_gesture_primitives:$PYTHONPATH"
    if [[ "${1:-}" != --help && "${1:-}" != -h ]]; then
        "$python_bin" "$repo/scripts/check_sim_station.py"
    fi
fi
if [[ "$subcommand" == station ]]; then
    export LINKER_SIM_CONFIG="$config"
    export LINKER_DATA_ROOT="${LINKER_DATA_ROOT:-$HOME/linker-lerobot/data}"
    export LINKER_SIM_STATION=1
    exec "$python_bin" -m linker_lerobot.scripts.ui "$@"
fi
if [[ "$subcommand" == baseline ]]; then
    exec "$python_bin" -m linker_lerobot.sim_workbench.ball_baseline --config "$config" "$@"
fi
if [[ "$subcommand" == fast-rua ]]; then
    fast_rua_root="${FAST_RUA_ROOT:-$HOME/Fast-RUA}"
    if [[ ! -f "$fast_rua_root/harness/src/rua_harness/runtime/episode.py" ]]; then
        echo "Set FAST_RUA_ROOT to the Fast-RUA checkout containing harness/src." >&2
        exit 2
    fi
    export PYTHONPATH="$fast_rua_root/harness/src:$PYTHONPATH"
    exec "$python_bin" -m linker_lerobot.sim_workbench.fast_rua --config "$config" "$@"
fi
exec "$python_bin" -m linker_lerobot.sim_workbench.server "$subcommand" --config "$config" "$@"
