#!/usr/bin/env bash
# Install the standalone, locked Conda + host ROS environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$ROOT/environment.yml"
CONDA_ENV_NAME="${LINKER_CONDA_ENV:-linker-lerobot}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
USE_LOCK="${LINKER_USE_LOCK:-1}"
PROFILE="${LINKER_PROFILE:-}"
WORKSPACE="${LINKER_ROS_WORKSPACE:-}"
# Generated output from a parent activation is not installer input. Explicit
# values still win; otherwise resolve the target environment's saved config.
if [[ -v _LINKER_GENERATED_PROFILE && "$PROFILE" == "$_LINKER_GENERATED_PROFILE" ]]; then
  PROFILE="${_LINKER_OVERRIDE_PROFILE:-}"
fi
if [[ -v _LINKER_GENERATED_ROS_WORKSPACE && "$WORKSPACE" == "$_LINKER_GENERATED_ROS_WORKSPACE" ]]; then
  WORKSPACE="${_LINKER_OVERRIDE_ROS_WORKSPACE:-}"
fi
BUILD_MSGS=true
BUILD_CAMERAS=true
HAND_ARGS=()
usage() {
  cat <<'USAGE'
Usage: scripts/setup_conda.sh [options]
  --profile core|full   full: hand gestures and all ROS messages;
                        core: no hand dependency, base/Pico/arm messages
                        default: saved environment profile, otherwise core
  --no-msgs             Skip ROS message and native camera builds only
  --no-hardware-cameras Skip the native hardware camera build
  --workspace PATH      Select an independent ROS build/install workspace
  --hand-archive PATH   Restore checksummed offline hand source (full only)
  --hand-url URL        Override public primitive Git URL (mirror) (full only)
  --no-lock             Maintenance: resolve Conda specs from environment.yml;
                        Python versions still come from the checked-in lock
Environment: LINKER_CONDA_ENV, LINKER_PROFILE, LINKER_ROS_WORKSPACE, ROS_SETUP.
Use a new environment name when testing a clean installation.
USAGE
}
die() { printf '[conda-setup] error: %s\n' "$*" >&2; exit 1; }
while (($#)); do
  case "$1" in
    --profile|--workspace|--hand-archive|--hand-url)
      (($# >= 2)) || die "$1 requires a value"
      case "$1" in
        --profile) PROFILE="$2" ;;
        --workspace) WORKSPACE="$2" ;;
        *) HAND_ARGS+=("$1" "$2") ;;
      esac
      shift 2 ;;
    --no-msgs) BUILD_MSGS=false; shift ;;
    --no-hardware-cameras) BUILD_CAMERAS=false; shift ;;
    --no-lock) USE_LOCK=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (use --help)" ;;
  esac
done
[[ "$CONDA_ENV_NAME" =~ ^[A-Za-z0-9_-]+$ ]] || die 'LINKER_CONDA_ENV must be an environment name'
[[ -r /etc/os-release ]] || die 'cannot identify the host OS'
source /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(uname -m)" == x86_64 ]] ||
  die 'supported host: Ubuntu 24.04 amd64'
[[ -r "$ROS_SETUP" ]] || die "missing ROS setup: $ROS_SETUP; run scripts/install_host_dependencies.sh"
command -v conda >/dev/null 2>&1 || die 'Conda not found; run scripts/bootstrap_conda.sh or activate an existing installation'
# This installer may inherit Python paths from an older project activation.
# Its Conda/base-Python commands must never load the target environment's packages.
unset PYTHONPATH PYTHONHOME
CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
# Validate Jazzy before downloading or changing anything in the requested environment.
(
  set +u
  source "$ROS_SETUP"
  [[ "${ROS_DISTRO:-}" == jazzy ]] || die "requires ROS Jazzy; selected setup provides ${ROS_DISTRO:-unknown}"
)
CONDA_LOCK="$ROOT/constraints/conda-linux-64.lock"
if [[ "$USE_LOCK" != 0 ]]; then
  "$CONDA_BASE/bin/python" -I "$ROOT/scripts/conda_manifest.py" "$ENV_FILE" --check-lock "$CONDA_LOCK"
  CONDA_ARGS=(--file "$CONDA_LOCK")
else
  SPECS_TEXT="$("$CONDA_BASE/bin/python" -I "$ROOT/scripts/conda_manifest.py" "$ENV_FILE")"
  mapfile -t CONDA_ARGS <<< "$SPECS_TEXT"
fi
TARGET_PREFIX="$(conda env list --json | "$CONDA_BASE/bin/python" -I -c 'import json,sys; from pathlib import Path; print(next((p for p in json.load(sys.stdin)["envs"] if Path(p).name == sys.argv[1]), ""))' "$CONDA_ENV_NAME")"
if [[ -n "$TARGET_PREFIX" ]]; then
  CONDA_ACTION=install
  [[ -r "$TARGET_PREFIX/linker-environment.json" ]] || die 'existing environment has no project ownership marker; choose a new LINKER_CONDA_ENV'
  "$CONDA_BASE/bin/python" -I - "$TARGET_PREFIX/linker-environment.json" "$ROOT" <<'CHECK_REPO'
import json, sys
from pathlib import Path
try:
    config = json.loads(Path(sys.argv[1]).read_text())
    owner = config.get("repo") if isinstance(config, dict) else None
    owned = isinstance(owner, str) and bool(owner.strip()) and Path(owner).is_absolute() and Path(owner).resolve() == Path(sys.argv[2]).resolve()
except (OSError, ValueError, TypeError):
    owned = False
if not owned:
    raise SystemExit("This Conda environment belongs to another or unknown checkout; choose a new LINKER_CONDA_ENV before installation")
CHECK_REPO
  CONFIG_TEXT="$("$CONDA_BASE/bin/python" -I -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["workspace"]); print(c["profile"])' "$TARGET_PREFIX/linker-environment.json")"
  mapfile -t CONFIG_VALUES <<< "$CONFIG_TEXT"
  WORKSPACE="${WORKSPACE:-${CONFIG_VALUES[0]}}"
  PROFILE="${PROFILE:-${CONFIG_VALUES[1]}}"
else
  CONDA_ACTION=create
fi
PROFILE="${PROFILE:-core}"
WORKSPACE="${WORKSPACE:-$ROOT/ros2_ws}"
[[ "$PROFILE" == core || "$PROFILE" == full ]] || die '--profile must be core or full'
[[ "$PROFILE" == full || ${#HAND_ARGS[@]} == 0 ]] || die 'hand source options require --profile full'
printf '[conda-setup] environment: %s; profile: %s; workspace: %s\n' "$CONDA_ENV_NAME" "$PROFILE" "$WORKSPACE"
# Explicit URLs enforce the channel too; flags also constrain maintenance solving.
_LINKER_SKIP_CONDA_HOOK=1 conda "$CONDA_ACTION" --yes --override-channels --channel conda-forge --strict-channel-priority \
  --name "$CONDA_ENV_NAME" "${CONDA_ARGS[@]}"
# Record ownership before dependency installation so a failed first install can be
# resumed safely, while ordinary activation refuses the incomplete environment.
TARGET_PREFIX="$(conda env list --json | "$CONDA_BASE/bin/python" -I -c 'import json,sys; from pathlib import Path; print(next((p for p in json.load(sys.stdin)["envs"] if Path(p).name == sys.argv[1]), ""))' "$CONDA_ENV_NAME")"
[[ -n "$TARGET_PREFIX" ]] || die 'created environment was not found in Conda inventory'
WORKSPACE="$(realpath -m "$WORKSPACE")"
"$CONDA_BASE/bin/python" -I - "$TARGET_PREFIX/linker-environment.json" "$ROOT" "$PROFILE" "$WORKSPACE" <<'WRITE_PENDING'
import json, os, sys
from pathlib import Path
path = Path(sys.argv[1])
temporary = path.with_suffix(".json.pending")
temporary.write_text(json.dumps(dict(repo=sys.argv[2], profile=sys.argv[3], workspace=sys.argv[4], complete=False), indent=2) + "\n")
os.replace(temporary, path)
WRITE_PENDING
_LINKER_SKIP_CONDA_HOOK=1 conda activate "$CONDA_ENV_NAME"
set +u
source "$ROS_SETUP"
set -u
PY="$CONDA_PREFIX/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
# The lock excludes Conda-owned tools, system ROS packages and editable projects.
HASHED_LOCK="$ROOT/constraints/ros2-jazzy-py312-amd64.hashed.lock"
"$PY" - "$ROOT/constraints/ros2-jazzy-py312-amd64.lock" "$HASHED_LOCK" <<'CHECK'
import hashlib, sys
from pathlib import Path
versions, hashed = map(Path, sys.argv[1:])
if '# versions-sha256: ' + hashlib.sha256(versions.read_bytes()).hexdigest() not in hashed.read_text():
    raise SystemExit('Python artifact hashes are stale; regenerate and validate before installing')
CHECK
"$PY" -m pip install --no-deps --no-build-isolation --require-hashes --requirement "$HASHED_LOCK"
"$PY" -m pip install --no-deps --no-build-isolation --editable "$ROOT[linker,test]"
if [[ "$PROFILE" == full ]]; then
  bash "$ROOT/scripts/setup_submodules.sh" --python "$PY" "${HAND_ARGS[@]}"
fi
mkdir -p "$CONDA_PREFIX/etc/conda/deactivate.d"
cp "$ROOT/scripts/conda_deactivate_linker.sh" "$CONDA_PREFIX/etc/conda/deactivate.d/linker-paths.sh"
if [[ "$BUILD_MSGS" == true ]]; then
  bash "$ROOT/scripts/setup_ros2_msgs.sh" --profile "$PROFILE" --workspace "$WORKSPACE"
  if [[ "$PROFILE" == full && "$BUILD_CAMERAS" == true ]]; then
    bash "$ROOT/scripts/setup_decxin_cameras.sh" --workspace "$WORKSPACE"
  fi
fi
# Validate the selected runtime without bypassing the public activator's
# incomplete-installation guard. This subprocess does not modify the caller.
(
  set +u
  source "$ROS_SETUP"
  if [[ -r "$WORKSPACE/install/local_setup.bash" ]]; then
    source "$WORKSPACE/install/local_setup.bash"
  fi
  "$PY" -c 'import linker_lerobot, lerobot, numpy, torch, rclpy, cv_bridge, pinocchio; print("Conda + ROS imports: ok")'
)
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
printf '#!/usr/bin/env bash\n# Project-owned hook; upgraded by scripts/activate_linker.sh.\nif [[ ${_LINKER_SKIP_CONDA_HOOK:-0} != 1 ]]; then\n  _LINKER_CONDA_HOOK=1 source %q\nfi\n' \
  "$ROOT/scripts/activate_linker.sh" > "$CONDA_PREFIX/etc/conda/activate.d/linker-paths.sh"
"$CONDA_BASE/bin/python" -I - "$CONDA_PREFIX/linker-environment.json" <<'WRITE_COMPLETE'
import json, os, sys
from pathlib import Path
path = Path(sys.argv[1])
config = json.loads(path.read_text())
config["complete"] = True
temporary = path.with_suffix(".json.pending")
temporary.write_text(json.dumps(config, indent=2) + "\n")
os.replace(temporary, path)
WRITE_COMPLETE
printf '[conda-setup] complete (%s)\n' "$PROFILE"
printf '[conda-setup] select environment: export LINKER_CONDA_ENV=%q\n' "$CONDA_ENV_NAME"
printf '[conda-setup] activate: source %q/scripts/activate_linker.sh\n' "$ROOT"
