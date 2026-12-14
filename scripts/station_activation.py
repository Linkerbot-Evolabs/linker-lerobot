#!/usr/bin/env python3
"""Re-exec a launcher inside its station's Conda environment.

Every entry point accepts ``--station`` or ``--profile`` but the station's Python
dependencies live in a Conda env that a fresh terminal is not in.  Instead of
requiring ``eval "$(deployment.py env --station ...)"`` in five terminals, the
wrappers call :func:`activate` before importing the launcher: if the current
interpreter is not the station's, the same script is exec'd through Bash after
sourcing ``conda.sh`` and ``activate_linker.sh``, exactly like the ``env`` output.

This module is stdlib-only and must stay importable from a bare system Python, so
it never imports ``deployment`` at module level.  It prints nothing on stdout and
does nothing when the station already matches or its environment is missing, which
keeps ``--dry-run`` JSON machine-readable.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = ROOT / "configs/tasks/durian/deploy.json"


def _option(argv, name):
    """Return the last ``--name value`` / ``--name=value`` in argv, else None."""
    value = None
    for index, item in enumerate(argv):
        if item == "--" + name and index + 1 < len(argv):
            value = argv[index + 1]
        elif item.startswith("--" + name + "="):
            value = item.split("=", 1)[1]
    return value


def station_directory(argv):
    """Resolve the station from ``--station`` or the profile's ``station`` key."""
    explicit = _option(argv, "station")
    if explicit:
        return Path(explicit).expanduser().resolve()
    profile = _option(argv, "profile")
    path = Path(profile).expanduser() if profile else DEFAULT_PROFILE
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        return Path(json.loads(path.read_text())["station"]).expanduser().resolve()
    except (OSError, ValueError, KeyError, TypeError):
        return None


def environment_prefix(station):
    """Return ``{conda_base}/envs/{environment}`` for a station, or None."""
    try:
        config = json.loads((station / "station.json").read_text())
        return Path(config["conda_base"]).expanduser() / "envs" / str(config["environment"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def activate(argv=None):
    """Exec into the station environment; a no-op when already there or unknown."""
    argv = list(sys.argv if argv is None else argv)
    station = station_directory(argv[1:])
    if station is None:
        return
    prefix = environment_prefix(station)
    if prefix is None:
        return
    python = prefix / "bin" / "python"
    if not python.is_file():
        return
    # A previous re-exec already selected this interpreter: sys.prefix becomes the
    # environment prefix, so stop instead of looping. Compare real paths because a
    # Conda env is often reached through a symlinked base.
    if os.path.realpath(sys.prefix) == os.path.realpath(prefix):
        return
    # Imported lazily so a bare system Python can run this module; deployment has
    # no station-independent heavy imports, but keeping it out of module import
    # preserves the "stdlib only until activation" contract.
    sys.path.insert(0, str(ROOT / "scripts"))
    import deployment

    config = json.loads((station / "station.json").read_text())
    environment = deployment.environment(config, station)
    # exec'd under Bash with a preserved cwd, but resolve the entry script anyway so
    # a relative or symlinked invocation keeps pointing at the same file.
    if Path(argv[0]).is_file():
        argv[0] = str(Path(argv[0]).resolve())
    command = "\n".join(
        [
            "set -eo pipefail",
            "source " + shlex.quote(str(Path(config["conda_base"]) / "etc/profile.d/conda.sh")),
            # Activation chat goes to stderr so `--dry-run` stdout stays JSON.
            "{ source " + shlex.quote(str(ROOT / "scripts/activate_linker.sh")) + "; } 1>&2",
            "exec " + shlex.join([str(python), *argv]),
        ]
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve("/bin/bash", ["bash", "-c", command], environment)
