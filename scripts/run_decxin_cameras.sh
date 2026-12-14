#!/usr/bin/env bash
# Native three-camera entrypoint; the calling shell must activate the project.
set -euo pipefail
exec "${LINKER_PYTHON:-python}" -m linker_lerobot.cameras.decxin "$@"
