#!/usr/bin/env bash
# Fetch the pinned Rokae URDF sources.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUB=third_party/rokae_description_source
NAME=rokae_description_source

die() { printf '[robot-models] %s\n' "$*" >&2; exit 1; }

cd "$ROOT"
if (($#)); then
  if [[ "$1" == --help && $# == 1 ]]; then
    echo 'Usage: bash scripts/setup_robot_models.sh'
    echo 'Fetches the pinned Rokae URDF sources; meshes, SDKs and ROS packages are not installed.'
    exit 0
  fi
  echo 'Usage: bash scripts/setup_robot_models.sh [--help]' >&2
  exit 2
fi

PIN="$(git ls-files --stage -- "$SUB" | awk '$1 == "160000" && $3 == "0" {print $2}')"
[[ "$PIN" =~ ^[0-9a-f]{40}$ ]] || die 'Missing or conflicted submodule entry; use a Git checkout.'

if [[ -e "$SUB/.git" ]]; then
  [[ "$(git -C "$SUB" rev-parse HEAD)" == "$PIN" ]] ||
    die 'Checkout differs from the pinned commit; check local changes before updating.'
else
  git submodule init -- "$SUB"
  MODULE_GIT_DIR="$(git rev-parse --git-path "modules/$NAME")"
  if [[ -d "$MODULE_GIT_DIR" ]]; then
    # deinit preserves this repository and its sparse-checkout settings.
    GIT_TERMINAL_PROMPT=0 git submodule update --init --depth 1 --filter=blob:none -- "$SUB"
  else
    URL="$(git config --get "submodule.$NAME.url")"
    # Configure sparse checkout before populating the worktree, avoiding mesh downloads.
    GIT_TERMINAL_PROMPT=0 git clone --depth 1 --filter=blob:none --no-checkout "$URL" "$SUB"
    if ! git -C "$SUB" cat-file -e "$PIN^{commit}" 2>/dev/null; then
      GIT_TERMINAL_PROMPT=0 git -C "$SUB" fetch --depth 1 origin "$PIN"
    fi
    git -C "$SUB" sparse-checkout set --cone rokae_description/urdf
    git -C "$SUB" checkout --detach "$PIN"
    git submodule absorbgitdirs -- "$SUB"
  fi
fi

[[ -z "$(git -C "$SUB" status --porcelain --untracked-files=all)" ]] ||
  die 'Submodule has local changes; commit or stash them before updating.'
[[ -f "$SUB/rokae_description/urdf/AR5-5_07R-W4C4A2.urdf.xacro" ]] ||
  die 'AR507 sources not found; check the submodule sparse-checkout settings.'

printf '[robot-models] source: %s/%s\n[robot-models] commit: %s\n' "$ROOT" "$SUB" "$PIN"
