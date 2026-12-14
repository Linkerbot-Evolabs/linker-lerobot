#!/usr/bin/env bash
# Optional user-local Miniforge bootstrap. Existing Conda installations can be reused.
set -euo pipefail
PREFIX="${LINKER_CONDA_ROOT:-$HOME/miniforge3}"
while (($#)); do
  case "$1" in
    --prefix) (($# >= 2)) || { echo '--prefix requires a path' >&2; exit 2; }; PREFIX="$2"; shift 2 ;;
    -h|--help) echo 'Usage: scripts/bootstrap_conda.sh [--prefix PATH]'; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Requires Linux amd64' >&2; exit 1; }
if [[ -x "$PREFIX/bin/conda" ]]; then
  printf 'Existing Conda found. Activate: source %q/etc/profile.d/conda.sh\n' "$PREFIX"
  exit 0
fi
[[ ! -e "$PREFIX" ]] || { printf 'Refusing to overwrite existing path: %s\n' "$PREFIX" >&2; exit 1; }
INSTALLER="$(mktemp --suffix=.sh)"
trap 'rm -f "$INSTALLER"' EXIT
curl -fsSL --retry 3 -o "$INSTALLER" \
  https://github.com/conda-forge/miniforge/releases/download/25.3.1-0/Miniforge3-25.3.1-0-Linux-x86_64.sh
printf '376b160ed8130820db0ab0f3826ac1fc85923647f75c1b8231166e3d559ab768  %s\n' "$INSTALLER" | sha256sum --check --status
bash "$INSTALLER" -b -p "$PREFIX"
printf 'Conda installed. Activate: source %q/etc/profile.d/conda.sh\n' "$PREFIX"
