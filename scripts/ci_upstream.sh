#!/usr/bin/env bash
# Upstream LeRobot tests use a separate Conda environment with no ROS ABI overlay.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMAND="${1:-test}"
DEVICE="${2:-cpu}"
case "$DEVICE" in cpu|cuda) ;; *) echo 'Device must be cpu or cuda' >&2; exit 2 ;; esac
UPSTREAM_CONDA_ENV="${LEROBOT_CI_CONDA_ENV:-linker-lerobot-ci-upstream}"
if [[ -n "${CONDA_EXE:-}" ]]; then
  CONDA_BASE="$(env -u PYTHONPATH -u PYTHONHOME "$CONDA_EXE" info --base)"
else
  CONDA_BASE="$(env -u PYTHONPATH -u PYTHONHOME conda info --base)"
fi
# The test environment must never inherit rclpy/eigenpy or ROS NumPy constraints.
unset PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
source "$CONDA_BASE/etc/profile.d/conda.sh"
if [[ "$COMMAND" == install ]]; then
  python3 src/linker_lerobot/runtime_resources.py compute -- conda create --yes --name "$UPSTREAM_CONDA_ENV" --override-channels --channel conda-forge \
    --strict-channel-priority python=3.12 pip ffmpeg 'make' 'pkg-config'
  conda activate "$UPSTREAM_CONDA_ENV"
  unset PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH
  if [[ "$(uname -sm)" == "Linux x86_64" ]]; then
    python src/linker_lerobot/runtime_resources.py compute -- bash scripts/ci_decord.sh
  fi
  python src/linker_lerobot/runtime_resources.py compute -- python -m pip install --constraint constraints/upstream-ci.txt --editable '.[all]'
  python src/linker_lerobot/runtime_resources.py compute -- python -m pip check
  if [[ "$(uname -sm)" == "Linux x86_64" ]]; then
    python src/linker_lerobot/runtime_resources.py compute -- python -c \
      'import decord; video = decord.VideoReader("media/showcase/grasp-two.mp4", num_threads=1); assert video[0].asnumpy().size'
  fi
  exit 0
fi
[[ "$COMMAND" == test ]] || { echo 'Usage: ci_upstream.sh {install|test} [cpu|cuda]' >&2; exit 2; }
conda activate "$UPSTREAM_CONDA_ENV"
unset PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH LD_LIBRARY_PATH
export LEROBOT_TEST_DEVICE="$DEVICE" DEVICE
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
if [[ "$DEVICE" == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=""
else
  python -c 'import torch; assert torch.cuda.is_available(), "GPU regression requires CUDA"; torch.ones(1, device="cuda").add_(1); torch.cuda.synchronize()'
fi
# Linker is covered separately under the ROS ABI profile. Every original upstream
# test stays collected; hardware-only and multi-GPU skips remain test-controlled.
mkdir -p outputs/ci
python src/linker_lerobot/runtime_resources.py compute -- python scripts/fetch_upstream_fixtures.py
python src/linker_lerobot/runtime_resources.py compute -- python scripts/check_public_install.py --profile model > outputs/ci/upstream-install.json
python src/linker_lerobot/runtime_resources.py compute -- python -m pytest -p pytest_timeout --timeout=600 tests --ignore=tests/linker -vv --maxfail=10 \
  --junitxml=outputs/ci/upstream.xml
python src/linker_lerobot/runtime_resources.py compute -- make test-end-to-end DEVICE="$DEVICE" LINKER_PYTHON="$(command -v python)" \
  E2E_OUTPUT_DIR="${E2E_OUTPUT_DIR:?Run via scripts/ci_run.py for a fresh output directory}" \
  2>&1 | tee outputs/ci/upstream-end-to-end.log
