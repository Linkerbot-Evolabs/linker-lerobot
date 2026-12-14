#!/usr/bin/env bash
# Fetch the pinned public runtime source without installing Python dependencies.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUB=third_party/primitive
cd "$ROOT"
if (($#)); then
  if [[ "$1" == --help && $# == 1 ]]; then
    echo 'Usage: bash scripts/setup_public_primitive.sh'
    echo 'Initializes only third_party/primitive at the parent gitlink; no recursive dependencies or pip installation.'
    exit 0
  fi
  echo 'Unknown option (use --help).' >&2
  exit 2
fi
PIN="$(git ls-files --stage -- "$SUB" | awk '$1 == "160000" && $3 == "0" {print $2}')"
[[ "$PIN" =~ ^[0-9a-f]{40}$ ]] || { echo 'Missing or conflicted primitive gitlink.' >&2; exit 1; }
if [[ -e "$SUB/.git" ]]; then
  [[ "$(git -C "$SUB" rev-parse HEAD)" == "$PIN" ]] || {
    echo 'Public primitive checkout differs from the parent pin; local work was preserved. Review it before updating.' >&2
    exit 1
  }
else
  git submodule init -- "$SUB"
  URL="$(git config --get submodule.primitive.url)"
  # No checkout before the sparse rules: the upstream tree also contains sensor SDKs.
  # Keep temporary mirror credentials out of both repositories' remote URLs.
  GIT_ARGS=()
  if [[ -n "${LINKER_PRIMITIVE_MIRROR:-}" ]]; then
    GIT_ARGS+=(-c "url.$LINKER_PRIMITIVE_MIRROR.insteadOf=$URL")
  fi
  export GIT_TERMINAL_PROMPT=0
  git "${GIT_ARGS[@]}" clone --no-checkout --no-local --no-tags --depth 1 --filter=blob:none -- "$URL" "$SUB"
  if ! git -C "$SUB" rev-parse --verify --quiet HEAD | grep -qx "$PIN"; then
    git "${GIT_ARGS[@]}" -C "$SUB" fetch --no-tags --depth 1 --filter=blob:none origin "$PIN"
  fi
  git "${GIT_ARGS[@]}" -C "$SUB" sparse-checkout set --cone hand_gesture_primitives messages data/urdf docs
  git "${GIT_ARGS[@]}" -C "$SUB" checkout --detach "$PIN"
  if [[ ! -d "$(git rev-parse --git-path modules/primitive)" ]]; then
    git submodule absorbgitdirs -- "$SUB"
  fi
fi
[[ "$(git -C "$SUB" rev-parse HEAD)" == "$PIN" ]] || { echo 'Public primitive pin mismatch.' >&2; exit 1; }
[[ -z "$(git -C "$SUB" status --porcelain --untracked-files=all)" ]] || {
  echo 'Public primitive source has local changes; local work was preserved.' >&2
  exit 1
}
printf '[primitive] source: %s/%s\n[primitive] commit: %s\n' "$ROOT" "$SUB" "$PIN"
printf '[primitive] Check: python scripts/check_public_primitive.py\n'
printf '[primitive] Install: bash scripts/setup_submodules.sh --python /path/to/python\n'
