"""Installed entrypoint for the source distribution's station supervisor."""

import runpy
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[3]
    source = root / "scripts/teleop_station.py"
    if not source.is_file():
        raise SystemExit("Station supervision requires a source checkout installed with pip install -e .")
    runpy.run_path(str(source), run_name="__main__")
