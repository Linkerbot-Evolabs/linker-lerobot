#!/usr/bin/env bash
# Install host tools and bootstrap the official ROS Jazzy apt source if needed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRY_RUN=false
SKIP_ROS=false
usage() {
  cat <<'USAGE'
Usage: scripts/install_host_dependencies.sh [--dry-run] [--skip-ros]
Install the package manifest for Ubuntu 24.04 amd64. If ROS packages are not
available, enable Universe and install the official ros2-apt-source package.
  --dry-run   Print selected package set without sudo, downloads or changes
  --skip-ros  Reuse an already-installed Jazzy; still install host build tools
Conda is a user installation: scripts/bootstrap_conda.sh --prefix PATH.
USAGE
}
die() { printf '[host-deps] error: %s\n' "$*" >&2; exit 1; }
while (($#)); do
  case "$1" in
    --dry-run) DRY_RUN=true; shift ;;
    --skip-ros) SKIP_ROS=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done
[[ -r /etc/os-release ]] || die 'cannot identify OS'
source /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(uname -m)" == x86_64 ]] || die 'requires Ubuntu 24.04 amd64'
if [[ "$SKIP_ROS" == true ]]; then
  [[ -r /opt/ros/jazzy/setup.bash ]] || die '--skip-ros requires an existing ROS 2 Jazzy installation'
fi
BOOTSTRAP=(); PACKAGES=(); SECTION=""
while IFS= read -r line || [[ -n "$line" ]]; do
  line="${line%%#*}"
  [[ -n "$line" ]] || continue
  case "$line" in
    '[bootstrap]'|'[host]'|'[ros]') SECTION="$line"; continue ;;
  esac
  [[ "$line" =~ ^[a-z0-9][a-z0-9.+:-]*(=[a-zA-Z0-9.+:~_-]+)?$ ]] || die "invalid manifest entry: $line"
  case "$SECTION" in
    '[bootstrap]') BOOTSTRAP+=("$line"); PACKAGES+=("$line") ;;
    '[host]') PACKAGES+=("$line") ;;
    '[ros]') [[ "$SKIP_ROS" == true ]] || PACKAGES+=("$line") ;;
    *) die 'manifest entry outside a section' ;;
  esac
done < "$ROOT/constraints/ubuntu-24.04-ros-jazzy-system-packages.txt"
printf '[host-deps] selected manifest packages:\n'
printf '  %s\n' "${PACKAGES[@]}"
[[ "$DRY_RUN" != true ]] || { printf '[host-deps] dry run; no changes\n'; exit 0; }
SUDO=()
if (( EUID != 0 )); then
  command -v sudo >/dev/null 2>&1 || die 'sudo is required'
  SUDO=(sudo)
fi
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y "${BOOTSTRAP[@]}"
if [[ "$SKIP_ROS" == false ]]; then
  "${SUDO[@]}" add-apt-repository -y universe
  if ! apt-cache policy ros-jazzy-ros-base | grep -Eq 'Candidate: [0-9]'; then
    # Fixed, checksummed bootstrap release; apt handles subsequent repository updates.
    SOURCE_DEB="$(mktemp --suffix=.deb)"
    trap 'rm -f "$SOURCE_DEB"' EXIT
    curl -fsSL --retry 3 -o "$SOURCE_DEB" \
      https://github.com/ros-infrastructure/ros-apt-source/releases/download/1.1.0/ros2-apt-source_1.1.0.noble_all.deb
    printf '35441f3092fd05773a3c397fab38661bec466584c7a1f1c05366579997cb5fe7  %s\n' "$SOURCE_DEB" | sha256sum --check --status
    "${SUDO[@]}" dpkg -i "$SOURCE_DEB"
  fi
fi
"${SUDO[@]}" apt-get update
"${SUDO[@]}" apt-get install -y "${PACKAGES[@]}"
[[ -r /opt/ros/jazzy/setup.bash ]] || die 'Jazzy setup is missing after installation'
printf '[host-deps] complete; next: bash scripts/install.sh\n'
