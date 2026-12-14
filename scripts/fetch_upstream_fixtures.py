#!/usr/bin/env python3
"""Restore only the pinned LeRobot test inputs omitted from the public source tree."""

import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def restore(revision, name, digest):
    target = ROOT / "tests/artifacts" / name
    if not target.resolve().is_relative_to(ROOT / "tests/artifacts") or target.suffix not in {
        ".bag",
        ".png",
        ".safetensors",
        ".mp4",
    }:
        raise ValueError(f"Invalid upstream fixture: {name}")
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected local fixture, refusing to overwrite: {name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://media.githubusercontent.com/media/huggingface/lerobot/{revision}/tests/artifacts/{name}"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        data = Path(tmp) / "download"
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "120", "--retry", "2", "-o", str(data), url], check=True
        )
        if hashlib.sha256(data.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Upstream fixture hash mismatch: {name}")
        data.rename(target)


def main():
    lock = json.loads((ROOT / "constraints/upstream-fixtures.json").read_text())
    base = json.loads((ROOT / "provenance/upstream-changes.json").read_text())["baseline"]
    if lock["revision"] != base["commit"]:
        raise ValueError("Refresh the fixture hashes from the pinned upstream Git LFS pointers")
    with ThreadPoolExecutor(max_workers=5) as pool:
        tasks = [
            pool.submit(restore, lock["revision"], name, digest) for name, digest in lock["files"].items()
        ]
        for task in tasks:
            task.result()
    print(f"Verified {len(tasks)} upstream test inputs at {lock['revision']}")


if __name__ == "__main__":
    main()
