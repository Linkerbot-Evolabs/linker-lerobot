#!/usr/bin/env python3
"""Read the deliberately flat Conda manifest without a bootstrap YAML dependency."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


def specs(manifest: Path) -> list[str]:
    section = ""
    channels: list[str] = []
    packages: list[str] = []
    for line in manifest.read_text().splitlines():
        line = line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if re.fullmatch(r"name: [A-Za-z0-9_-]+", line):
            continue
        if line in {"channels:", "dependencies:"}:
            section = line[:-1]
            continue
        if not line.startswith("  - ") or not section:
            raise ValueError(f"Unsupported manifest entry: {line!r}")
        item = line[4:].strip()
        if not re.fullmatch(r"[A-Za-z0-9_.*=<>!,-]+", item):
            raise ValueError(f"Invalid Conda spec: {item!r}")
        (channels if section == "channels" else packages).append(item)
    if channels != ["conda-forge", "nodefaults"]:
        raise ValueError("Only conda-forge + nodefaults channels are supported")
    if not packages:
        raise ValueError("Conda manifest has no dependencies")
    return packages


def validate_lock(manifest: Path, lock: Path) -> None:
    specs(manifest)
    text = lock.read_text()
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if f"# manifest-sha256: {digest}" not in text:
        raise ValueError("Conda lock is stale; resolve --no-lock, validate, then refresh both locks")
    if "@EXPLICIT" not in text:
        raise ValueError("Conda lock must contain explicit package URLs")
    for line in text.splitlines():
        if not line or line.startswith(("#", "@")):
            continue
        if not re.fullmatch(
            r"https://conda\.anaconda\.org/conda-forge/(linux-64|noarch)/[^#]+#[0-9a-f]{32,64}", line
        ):
            raise ValueError("Conda lock has a non-conda-forge URL or missing checksum")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--check-lock", type=Path)
    args = parser.parse_args()
    try:
        if args.check_lock:
            validate_lock(args.manifest, args.check_lock)
        else:
            print("\n".join(specs(args.manifest)))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
