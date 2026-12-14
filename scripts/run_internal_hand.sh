#!/usr/bin/env bash
set -euo pipefail
exec "${LINKER_PYTHON:-python}" -m linker_lerobot.scripts.run_hand "$@"
