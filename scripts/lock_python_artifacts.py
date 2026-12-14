#!/usr/bin/env python3
"""Hash pip-downloaded artifacts for the supported CPython 3.12 Linux release."""

import argparse
import hashlib
from pathlib import Path
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_sdist_filename, parse_wheel_filename


def render(lock, directory):
    expected, urls = {}, {}
    for line in lock.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        name = canonicalize_name(requirement.name)
        if requirement.marker or requirement.extras:
            raise ValueError("Artifact locks require target-specific requirements without extras or markers")
        if requirement.url:
            urls[name] = requirement.url
            expected[name] = None
        else:
            pins = list(requirement.specifier)
            if len(pins) != 1 or pins[0].operator != "==" or "*" in pins[0].version:
                raise ValueError(f"An exact version or immutable source URL is required: {line}")
            expected[name] = pins[0].version
    found = {}
    for path in sorted(directory.iterdir()):
        direct = [name for name, url in urls.items() if path.name == Path(unquote(urlsplit(url).path)).name]
        if len(direct) > 1:
            raise ValueError(f"Ambiguous direct source artifact: {path.name}")
        if direct:
            name, version = direct[0], None
        elif path.suffix == ".whl":
            name, version, *_ = parse_wheel_filename(path.name)
        elif path.name.endswith((".tar.gz", ".zip")):
            name, version = parse_sdist_filename(path.name)
        else:
            continue
        name = canonicalize_name(name)
        if name not in expected or (name not in urls and expected[name] != str(version)):
            raise ValueError(f"Unexpected package/version: {path.name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        found.setdefault(name, []).append(digest)
    if found.keys() != expected.keys():
        raise ValueError(f"Missing artifacts: {expected.keys() - found.keys()}")
    lines = [
        "# Target: Ubuntu 24.04 amd64 / CPython 3.12; generated from downloaded release artifacts.",
        "# versions-sha256: " + hashlib.sha256(lock.read_bytes()).hexdigest(),
    ]
    for name, version in expected.items():
        requirement = f"{name} @ {urls[name]}" if name in urls else f"{name}=={version}"
        lines.append(requirement + " " + " ".join("--hash=sha256:" + digest for digest in found[name]))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(render(args.lock, args.artifacts))
