#!/usr/bin/env bash
# Build the native JPEG publisher with the host ROS C++ toolchain.
set -euo pipefail
capture_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
capture_ws="${LINKER_ROS_WORKSPACE:-$capture_root/ros2_ws}"
while (( $# )); do
  case "$1" in
    --workspace) [[ $# -gt 1 ]] || { echo '--workspace requires a directory' >&2; exit 2; }; capture_ws="$2"; shift 2 ;;
    -h|--help) echo 'Usage: bash scripts/setup_native_camera.sh [--workspace DIR]'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ "${ROS_DISTRO:-}" == jazzy ]] || { echo 'Source ROS 2 Jazzy before building the native camera component.' >&2; exit 1; }
capture_source="$capture_root/src/linker_lerobot/cameras/native_jpeg"
[[ -f "$capture_source/package.xml" ]] || { echo "Missing source package: $capture_source" >&2; exit 1; }
mkdir -p "$capture_ws/src"
capture_ws="$(cd "$capture_ws" && pwd)"
capture_link="$capture_ws/src/linker_native_camera"
if [[ -e "$capture_link" || -L "$capture_link" ]]; then
  [[ "$(realpath "$capture_link")" == "$(realpath "$capture_source")" ]] || {
    echo "Refusing to replace different source at $capture_link" >&2; exit 1;
  }
else
  ln -s "$(realpath --relative-to="$capture_ws/src" "$capture_source")" "$capture_link"
fi
# Never mix Conda's CMake, OpenCV or Python with the apt-built ROS C++ ABI.
# Preserve the sourced ROS prefix, but discard user/Conda Python injection for colcon.
cd "$capture_ws"
env -u PYTHONHOME PYTHONNOUSERSITE=1 PATH="/usr/bin:/bin" \
  PYTHONPATH="/opt/ros/jazzy/lib/python3.12/site-packages" \
  CMAKE_PREFIX_PATH="/opt/ros/jazzy" AMENT_PREFIX_PATH="/opt/ros/jazzy" \
  LD_LIBRARY_PATH="/opt/ros/jazzy/lib:/opt/ros/jazzy/lib/x86_64-linux-gnu" \
  /usr/bin/python3 /usr/bin/colcon build --symlink-install \
    --packages-select linker_native_camera \
    --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 \
      -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4
printf 'Built native JPEG component. Source %s/install/setup.bash before starting the component container.\n' "$capture_ws"
