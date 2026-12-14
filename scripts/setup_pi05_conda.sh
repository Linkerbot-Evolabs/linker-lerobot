#!/usr/bin/env bash
# Explicit installation; the model runtime never downloads an environment implicitly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/scripts/policy_environment.py" install "$@"
