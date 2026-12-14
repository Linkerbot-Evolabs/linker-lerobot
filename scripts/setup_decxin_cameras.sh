#!/usr/bin/env bash
# Build the dedicated DECXIN stereo driver; does not open video devices.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ws="${LINKER_ROS_WORKSPACE:-$root/ros2_ws}"
while (($#)); do
  case "$1" in
    --workspace) ws="${2:?--workspace needs a directory}"; shift 2 ;;
    -h|--help) echo 'Usage: bash scripts/setup_decxin_cameras.sh [--workspace PATH]'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ "${ROS_DISTRO:-}" == jazzy ]] || { echo 'Activate the ROS Jazzy project environment first' >&2; exit 1; }
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
"${LINKER_PYTHON:-python3}" - "$ws" <<'PY'
import subprocess,sys
from pathlib import Path
from importlib.resources import files
from linker_lerobot.scripts.build_ros_messages import host_build_environment,link_package
ws=Path(sys.argv[1]).expanduser().resolve()
packages={'linker_decxin_camera':'decxin_driver','linker_native_camera':'native_jpeg'}
for name,directory in packages.items():
    link_package(Path(str(files('linker_lerobot.cameras')/directory)),ws/'src'/name)
subprocess.run(['/usr/bin/python3.12','-m','colcon','build','--symlink-install',
  '--base-paths',*[str(ws/'src'/name) for name in packages],
  '--packages-select',*packages,'--cmake-args','-DCMAKE_BUILD_TYPE=Release',
  '-DPython3_EXECUTABLE=/usr/bin/python3.12','-DBUILD_TESTING=OFF'],cwd=ws,env=host_build_environment(),check=True)
print(f'Built DECXIN + JPEG. Source {ws}/install/local_setup.bash')
PY
