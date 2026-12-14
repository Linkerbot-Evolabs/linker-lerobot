"""Probe native Python modules without letting an ABI crash kill the caller."""

import subprocess
import sys


def probe_import(name: str) -> tuple[bool, str]:
    code = (
        "import importlib, sys; m = importlib.import_module(sys.argv[1]); "
        "print(getattr(m, '__version__', '') or getattr(m, '__file__', '') or 'OK')"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, name], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        return False, f"import exited {result.returncode}: {detail[-1] if detail else name}"
    return True, result.stdout.strip()
