#!/usr/bin/env bash
# Compatibility notice for the retired environment entry point.
set -euo pipefail
printf '%s\n' 'This helper is retired. Use: bash scripts/setup_conda.sh [--profile core|full]' >&2
printf '%s\n' 'Then: source scripts/activate_linker.sh' >&2
exit 2
