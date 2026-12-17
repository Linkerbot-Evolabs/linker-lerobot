#!/usr/bin/env bash
# Standalone installer for Ubuntu 24.04 + ROS 2 Jazzy + Conda.
# No Docker or internal-framework workspace is required.
#
# Usage: scripts/install.sh [--profile core|full|sim] [--with-sim] [--dry-run]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

die() { printf '[install] %s\n' "$*" >&2; exit 2; }
profile=
with_sim=false
dry_run=false
no_msgs=false
args=()
while (($#)); do
  case "$1" in
    --profile)
      (($# >= 2)) || die '--profile needs core, full or sim'
      [[ -z "$profile" ]] || die 'specify --profile only once'
      profile="$2"
      [[ "$profile" =~ ^(core|full|sim)$ ]] || die '--profile needs core, full or sim'
      shift 2 ;;
    --with-sim) with_sim=true; shift ;;
    --dry-run) dry_run=true; shift ;;
    --workspace|--hand-archive|--hand-url)
      (($# >= 2)) || die "$1 requires a value"
      args+=("$1" "$2"); shift 2 ;;
    --no-msgs) no_msgs=true; args+=("$1"); shift ;;
    --no-lock|--no-hardware-cameras) args+=("$1"); shift ;;
    -h|--help)
      cat <<'HELP'
Usage: bash scripts/install.sh [--profile core|full|sim] [--with-sim] [--dry-run]
  --profile sim              Create an isolated simulation capture environment.
  --profile full --with-sim  Install hardware and simulation in one environment.
  --with-sim                 Add simulation to an existing full environment.
  --dry-run                  Show commands without modifying any environments.
All simulation profiles require the ROS 2 Jazzy host setup and Conda.
LINKER_SIM_CONDA_ENV selects the isolated environment (default linker-lerobot-sim).
For other installation options:
HELP
      exec bash scripts/setup_conda.sh --help ;;
    *) die "unknown option: $1 (use --help)" ;;
  esac
done

if [[ "$profile" == sim ]]; then
  with_sim=true
  export LINKER_CONDA_ENV="${LINKER_SIM_CONDA_ENV:-linker-lerobot-sim}"
  export LINKER_ROS_WORKSPACE="${LINKER_SIM_ROS_WORKSPACE:-$ROOT/ros2_ws_sim}"
  # Reuse the full gesture and ROS message profile without building physical camera drivers.
  args=(--profile full --no-hardware-cameras "${args[@]}")
elif [[ -n "$profile" ]]; then
  args=(--profile "$profile" "${args[@]}")
fi
if $with_sim; then
  [[ "$profile" != core ]] || die 'simulation requires the full hand and ROS message profile'
  if $no_msgs; then die 'simulation requires ROS 2 messages'; fi
  [[ -n "$profile" || ${#args[@]} == 0 ]] || die 'use --profile full --with-sim for installation options'
fi
setup=true
if $with_sim && [[ -z "$profile" ]]; then setup=false; fi
if $dry_run; then
  printf '[install] Conda %s, ROS 2 Jazzy\n' "${LINKER_CONDA_ENV:-linker-lerobot}"
  if $setup; then printf '%q ' bash scripts/setup_conda.sh "${args[@]}"; printf '\n'; fi
  if $with_sim; then
    printf 'source scripts/activate_linker.sh\n'
    printf 'python -m pip install --no-deps -r constraints/sim-station-py312-amd64.lock\n'
    printf 'npm --prefix web ci\nnpm --prefix web run build\n'
    printf 'python scripts/check_sim_station.py\n'
  fi
  exit 0
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "[install] conda was not found; run bash scripts/bootstrap_conda.sh, then source its conda.sh" >&2
  echo "[install] host packages: bash scripts/install_host_dependencies.sh" >&2
  exit 1
fi

if $setup; then bash scripts/setup_conda.sh "${args[@]}"; fi
if $with_sim; then
  # Check ownership before activating: the project activator refreshes Conda hooks.
  export LINKER_CONDA_ENV="${LINKER_CONDA_ENV:-linker-lerobot}"
  base="$(PYTHONPATH= PYTHONHOME= conda info --base)"
  inventory="$(PYTHONPATH= PYTHONHOME= conda env list --json)"
  "$base/bin/python" -I - "$inventory" "$LINKER_CONDA_ENV" "$ROOT" <<'CHECK'
import json
import sys
from pathlib import Path

inventory, name, root = sys.argv[1:]
matches = [Path(env) for env in json.loads(inventory)["envs"] if Path(env).name == name]
marker = matches[0] / "linker-environment.json" if len(matches) == 1 else None
config = json.loads(marker.read_text()) if marker and marker.is_file() else {}
if not (config.get("complete") and config.get("profile") == "full"
        and Path(config["repo"]).resolve() == Path(root).resolve()):
    raise SystemExit("Select this checkout's full environment or use --profile full --with-sim")
CHECK
  # Use the workspace saved by setup_conda.sh, including an explicit --workspace.
  unset LINKER_PROFILE LINKER_ROS_WORKSPACE
  source scripts/activate_linker.sh
  # These wheels extend the existing locked ROS environment without replacing its NumPy or Torch.
  python -m pip install --no-deps -r constraints/sim-station-py312-amd64.lock
  npm --prefix web ci
  npm --prefix web run build
  MUJOCO_GL="${MUJOCO_GL:-egl}" python scripts/check_sim_station.py
  printf '[install] select environment: export LINKER_CONDA_ENV=%q\n' "$LINKER_CONDA_ENV"
fi
cat <<'MSG'
[install] done.
[install] activate with: source scripts/activate_linker.sh
MSG
