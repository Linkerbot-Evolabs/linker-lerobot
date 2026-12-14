#!/usr/bin/env bash
# Install the pinned optional hand source through a PEP 660 development adapter.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${LINKER_PYTHON:-${PYTHON:-python}}"
HAND_ARCHIVE=""
HAND_URL=""
die() { printf '[hand-setup] %s\n' "$*" >&2; exit 1; }
while (($#)); do
  case "$1" in
    --python|--hand-archive|--hand-url)
      (($# >= 2)) || die "$1 requires a value"
      case "$1" in
        --python) PY="$2" ;;
        --hand-archive) HAND_ARCHIVE="$2" ;;
        --hand-url) HAND_URL="$2" ;;
      esac
      shift 2 ;;
    -h|--help) printf 'Usage: %s [--python PATH] [--hand-archive PATH | --hand-url URL]\n' "$0"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done
[[ -z "$HAND_ARCHIVE" ]] || HAND_ARCHIVE="$(realpath -e "$HAND_ARCHIVE")"
[[ -z "$HAND_ARCHIVE" || -z "$HAND_URL" ]] || die 'choose archive or Git URL, not both'
[[ "${ROS_DISTRO:-}" == jazzy ]] || die 'source ROS 2 Jazzy before installing the hand package'
SUB="$ROOT/third_party/primitive"
cd "$ROOT"
if [[ -n "$HAND_ARCHIVE" ]]; then
  if [[ -f "$SUB/hand_gesture_primitives/package.xml" ]]; then
    # Repeated offline installations reuse the exact archive only; never overwrite source.
    "$PY" - "$SUB/.linker-archive.sha256" "$HAND_ARCHIVE" <<'PY'
import hashlib, sys
from pathlib import Path
marker, archive = map(Path, sys.argv[1:])
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
if not marker.exists() or marker.read_text().strip() != digest:
    raise SystemExit('Hand source already exists and is not this archive; use a fresh checkout instead of overwriting local changes')
PY
  else
    "$PY" "$ROOT/scripts/gesture_dependency.py" unpack --archive "$HAND_ARCHIVE"
    "$PY" - "$SUB/.linker-archive.sha256" "$HAND_ARCHIVE" <<'PY'
import hashlib, sys
from pathlib import Path
Path(sys.argv[1]).write_text(hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest() + '\n')
PY
  fi
elif [[ ! -f "$SUB/hand_gesture_primitives/package.xml" ]]; then
  if ! LINKER_PRIMITIVE_MIRROR="$HAND_URL" bash "$ROOT/scripts/setup_public_primitive.sh"; then
    die 'Cannot fetch the pinned public primitive dependency; provide a --hand-url mirror, a checksummed --hand-archive, or use --profile core'
  fi
fi
# The current thin adapters require the pinned upstream APIs. Preserve an existing
# legacy checkout; importing an old archive does not make it a new release.
if ! "$PY" "$ROOT/scripts/gesture_dependency.py" verify >/dev/null; then
  die 'This linker version requires the pinned formal hand release (format 3 archive or matching clean Git checkout). Existing legacy source and pose data were preserved; use a fresh checkout and matching release archive.'
fi
PREFIX="$("$PY" -c 'import sys; print(sys.prefix)')"
# Keep the adapter outside the upstream source and inside the selected environment.
ADAPTER="$PREFIX/share/linker-lerobot/hand-editable"
"$PY" "$ROOT/scripts/prepare_hand_editable.py" "$SUB/hand_gesture_primitives" "$ADAPTER"
"$PY" -m pip install --no-deps --no-build-isolation --editable "$ADAPTER"
printf '[hand-setup] editable source: %s\n' "$SUB/hand_gesture_primitives"
