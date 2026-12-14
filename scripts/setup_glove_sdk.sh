#!/usr/bin/env bash
# Install the Linker ETG glove SDK and the G7→O6 retargeting SDK outside the repo.
#
# Both products are proprietary ("licensed customers only ... may not reverse
# engineer, extract, or redistribute"), so they are never vendored into this
# repository. This script only extracts the vendor tarballs you were given.
#
#   bash scripts/setup_glove_sdk.sh [SOURCE_DIR] [DEST_DIR]
#
# SOURCE_DIR defaults to $LINKER_GLOVE_SDK_SOURCE or the current directory
# DEST_DIR   defaults to $LINKER_GLOVE_SDK_ROOT   or ~/.local/share/letg1
set -euo pipefail

SOURCE="${1:-${LINKER_GLOVE_SDK_SOURCE:-$PWD}}"
DEST="${2:-${LINKER_GLOVE_SDK_ROOT:-$HOME/.local/share/letg1}}"

die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ -d "$SOURCE" ] || die "source directory not found: $SOURCE"
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"

hand_tar="$(find "$SOURCE" -maxdepth 1 -name 'LETG1-01_sdk_*_linux_x86_64.tar.gz' | sort | head -1)"
ik_tar="$(find "$SOURCE" -maxdepth 1 -name 'g7_o6_ik_sdk-*x86_64.tar.gz' | sort | head -1)"
[ -n "$hand_tar" ] || die "no LETG1-01_sdk_*_linux_x86_64.tar.gz in $SOURCE"
[ -n "$ik_tar" ] || die "no g7_o6_ik_sdk-*x86_64.tar.gz in $SOURCE"

echo "source: $SOURCE"
echo "dest:   $DEST"

# The glob patterns below match the extracted roots; extracting in place keeps
# each SDK's relative layout (libtensorflowlite must sit beside libhand_runtime).
tar -xzf "$hand_tar" -C "$DEST"
tar -xzf "$ik_tar" -C "$DEST"

_header_root() {  # $1 = marker path fragment, prints the SDK root (the dir above include/)
  local marker="$1" hit
  hit="$(find "$DEST" -path "*/$marker" -printf '%h\n' 2>/dev/null | sort | head -1)"
  [ -n "$hit" ] || return 0
  # strip the trailing "include" (and anything after it on the marker path)
  printf '%s\n' "${hit%"/${marker%"/"*}"}"
}

hand_root="$(_header_root 'include/hand_sdk.h')"
ik_root="$(_header_root 'include/robot_ik_sdk/robot_ik_sdk.h')"

[ -n "$hand_root" ] || die "glove SDK extracted but include/hand_sdk.h not found under $DEST"
[ -n "$ik_root" ] || die "IK SDK extracted but include/robot_ik_sdk/robot_ik_sdk.h not found under $DEST"

for f in "$hand_root/lib/linux/x86_64/libhand_runtime.so" \
         "$hand_root/lib/linux/x86_64/libtensorflowlite_c.so.2.17.1"; do
  [ -f "$f" ] || die "missing $f"
done
[ -f "$ik_root/lib/libg7_o6_ik_sdk.so.4" ] || [ -f "$ik_root/lib/libg7_o6_ik_sdk.so" ] \
  || die "missing $ik_root/lib/libg7_o6_ik_sdk.so"

echo
echo "glove SDK: $hand_root"
echo "IK SDK:    $ik_root"
echo
echo "Add to your shell profile (or export before starting the workbench):"
echo "  export LINKER_GLOVE_SDK_ROOT=\"$DEST\""
echo
echo "Verify:"
echo "  python -c 'from linker_lerobot.glove.paths import check; print(check())'"
echo
echo "NOTE: the SDK unpacks its embedded models into a writable cache directory,"
echo "      which the workbench creates under \$LINKER_DATA_ROOT/glove. If the SDK"
echo "      tree is read-only that is fine, but \$LINKER_DATA_ROOT must be writable."
echo
if ! id -nG "$USER" | tr ' ' '\n' | grep -qx dialout; then
  echo "NOTE: $USER is not in the 'dialout' group; the serial port will be unreadable."
  echo "      sudo usermod -aG dialout $USER   (then log out and back in)"
fi
