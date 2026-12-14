#!/usr/bin/env bash
# Standalone installer for Ubuntu 24.04 + ROS 2 Jazzy + Conda.
# No Docker or internal-framework workspace is required.
#
# Usage: scripts/install.sh [--profile core|full] [--no-msgs] [--workspace PATH]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v conda >/dev/null 2>&1; then
  echo "[install] conda was not found; run bash scripts/bootstrap_conda.sh, then source its conda.sh" >&2
  echo "[install] host packages: bash scripts/install_host_dependencies.sh" >&2
  exit 1
fi

bash scripts/setup_conda.sh "$@"
cat <<'MSG'
[install] done.
[install] activate with: source scripts/activate_linker.sh
MSG
