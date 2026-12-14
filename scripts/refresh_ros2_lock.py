#!/usr/bin/env python3
"""Export the validated Conda environment's pip and optional Conda artifact locks.

Run only after readiness checks and relevant tests pass:
  python scripts/refresh_ros2_lock.py --conda-output constraints/conda-linux-64.lock

Conda owns its build tools and packaging bootstrap. Apt owns ROS libraries.
Only the environment's pip-installed, non-local packages enter the Python lock.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = {"lerobot", "linker-lerobot", "hand-gesture-primitives"}


def normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def conda_owned(prefix: Path) -> set[str]:
    return {
        normalized(json.loads(meta.read_text())["name"]) for meta in (prefix / "conda-meta").glob("*.json")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "constraints/ros2-jazzy-py312-amd64.lock")
    parser.add_argument("--conda-output", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "environment.yml")
    args = parser.parse_args()
    prefix = Path(sys.prefix)
    if not (prefix / "conda-meta").is_dir():
        parser.error("activate the validated Conda environment before refreshing locks")
    if sys.version_info[:2] != (3, 12) or platform.machine() != "x86_64":
        parser.error("locks target CPython 3.12 on amd64")
    owned = conda_owned(prefix)
    site = Path(sysconfig.get_paths()["purelib"])
    rows: dict[str, tuple[str, str]] = {}
    for dist in distributions(path=[str(site)]):
        name = dist.metadata.get("Name")
        if not name or normalized(name) in owned | LOCAL_PACKAGES:
            continue
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
        if direct_url.get("dir_info", {}).get("editable"):
            continue
        if direct_url.get("url", "").startswith("file:"):
            parser.error(f"unregistered local package {name}; do not publish local sources into a pip lock")
        rows[normalized(name)] = (name, dist.version)
    header = f"""# Linker ROS 2 Jazzy Python lock
# Target: Ubuntu 24.04 amd64, CPython 3.12, ROS 2 Jazzy.
# Exported: {dt.date.today().isoformat()}.
#
# Exact pip package versions. Conda-owned tools (including pip/setuptools/wheel/
# packaging/CMake), ROS apt bindings and local editable projects are excluded.
# GPU stack is PyTorch 2.7.1 / CUDA 12.6; CPU execution uses this same lock.
# ROS ABI exception: rerun-sdk 0.26.2 declares NumPy >=2; the checked runtime
# profile uses numpy 1.26.4. All other metadata conflicts must fail readiness.
# Refresh only after readiness and relevant regression tests have passed.
#
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        header + "".join(f"{name}=={version}\n" for _, (name, version) in sorted(rows.items()))
    )
    print(f"wrote {args.output} ({len(rows)} pip packages)")
    if args.conda_output:
        from conda_manifest import specs, validate_lock

        specs(args.manifest)
        # Conda may run under a different Python version than this environment.
        conda_env = {
            key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}
        }
        output = subprocess.check_output(
            [
                shutil.which("conda") or str(prefix / "bin/conda"),
                "list",
                "--prefix",
                str(prefix),
                "--explicit",
                "--md5",
            ],
            text=True,
            env=conda_env,
        )
        digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        args.conda_output.parent.mkdir(parents=True, exist_ok=True)
        args.conda_output.write_text(f"# manifest-sha256: {digest}\n" + output)
        validate_lock(args.manifest, args.conda_output)
        print(f"wrote {args.conda_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
