#!/usr/bin/env bash
# Only for the isolated Linux x86_64 upstream test environment.
set -euo pipefail
workdir="$(mktemp -d)"
trap 'rm -rf -- "$workdir"' EXIT
cd "$workdir"

# PyPI's py3-none build loads libdecord through ctypes, not a CPython
# extension. Its internal WHEEL incorrectly says cp36-cp36m. Only repair
# this exact artifact; a different build needs a fresh compatibility check.
wheel=decord-0.6.0-py3-none-manylinux2010_x86_64.whl
sha=51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976
python -m pip download --only-binary=:all: --no-deps decord==0.6.0
printf '%s  %s\n' "$sha" "$wheel" | sha256sum --check
python -m pip install wheel==0.46.3

# The upstream RECORD also has a stale top_level.txt hash. Rebuild RECORD
# and derive the input filename from WHEEL before applying the published tags.
python -m zipfile -e "$wheel" decord-0.6.0
python -m wheel pack decord-0.6.0
original=decord-0.6.0-cp36-cp36m-manylinux2010_x86_64.whl
python -m wheel tags --python-tag=py3 --abi-tag=none --build=1 "$original"
python -m pip install --no-deps --force-reinstall ./decord-0.6.0-1-py3-none-manylinux2010_x86_64.whl
