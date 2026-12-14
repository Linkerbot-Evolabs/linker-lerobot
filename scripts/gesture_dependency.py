#!/usr/bin/env python3
"""Verify pinned public gesture releases and transport them offline."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import ipaddress
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party/primitive"
LOCK = ROOT / "constraints/hand-gesture-release.json"
REPOSITORY = "https://github.com/linker-bot/primitive.git"
RELEASE_DIRECTORIES = ("hand_gesture_primitives", "messages", "data/urdf", "docs")
RELEASE_FILES = ("README.md", "pyproject.toml", "NOTICE")
EXCLUDE = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", "build", "install", "log", "dist"}
# The literal private host is intentionally not stored in this public file.
_PRIVATE_HOST_SHA256 = frozenset({"acc277ecb90e244632ed6fd6021bbb17b76c19e7670abd1e955b72d9dba02461"})


def _is_public_https_url(url: str) -> bool:
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host or parsed.username or parsed.password:
        return False
    if host in {"localhost", "localhost.localdomain"} or host.endswith(
        (".local", ".internal", ".lan", ".home")
    ):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if address.is_private or address.is_loopback or address.is_link_local:
            return False
    return hashlib.sha256(host.encode()).hexdigest() not in _PRIVATE_HOST_SHA256


def source_paths(source):
    paths = [
        p
        for name in RELEASE_DIRECTORIES
        for p in (source / name).rglob("*")
        if not EXCLUDE.intersection(p.relative_to(source).parts)
        and not p.name.endswith((".pyc", ".pyo", ".egg-info"))
        and not any(part.endswith(".egg-info") for part in p.parts)
    ]
    paths.extend(p for p in source.glob("LICENSE*") if p.is_file())
    paths.extend(source / name for name in RELEASE_FILES if (source / name).is_file())
    return sorted(paths)


def source_inventory(source):
    result = {}
    for path in source_paths(source):
        if path.is_symlink():
            raise ValueError(f"Gesture source must contain real files, not symlinks: {path}")
        if path.is_file():
            result[path.relative_to(source).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def inventory_digest(inventory):
    return hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()


def parent_pin():
    entry = git(ROOT, "ls-files", "--stage", "--", "third_party/primitive").split()
    if len(entry) != 4 or entry[0] != "160000" or entry[2] != "0":
        raise ValueError("Missing or conflicted hand dependency gitlink")
    return entry[1]


def release_lock():
    lock = json.loads(LOCK.read_text())
    if lock.get("format") != 1 or lock.get("upstream", {}).get("repository") != REPOSITORY:
        raise ValueError("Unsupported gesture release lock")
    commit = lock["upstream"].get("commit", "")
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError("Gesture release lock requires a full upstream commit")
    digest = lock.get("source_inventory_sha256", "")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Gesture release lock requires a SHA256 source inventory")
    # source.tar.gz deployments have no Git metadata. Their checked-in lock is
    # carried by the verified source bundle; never search an ancestor repository.
    if (ROOT / ".git").exists() and parent_pin() != commit:
        raise ValueError("Gesture release lock differs from the parent gitlink")
    return lock


def lock_release(source):
    """Maintainer action after committing upstream; never locks a modified checkout."""
    if not (source / ".git").exists() or git(source, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Lock generation requires a clean upstream Git checkout")
    for name in (*RELEASE_DIRECTORIES, *RELEASE_FILES, "LICENSE"):
        if not (source / name).exists():
            raise ValueError(f"Incomplete upstream release: {name}")
    lock = {
        "format": 1,
        "upstream": {"repository": REPOSITORY, "commit": git(source, "rev-parse", "HEAD")},
        "source_inventory_sha256": inventory_digest(source_inventory(source)),
    }
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    print(f"Locked upstream {lock['upstream']['commit']}; update the parent gitlink to this commit")
    return lock


def dependency_manifest(source):
    lock = release_lock()
    inventory = source_inventory(source)
    if inventory_digest(inventory) != lock["source_inventory_sha256"]:
        raise ValueError("Hand source differs from the locked release inventory")
    if (source / ".git").exists():
        if git(source, "rev-parse", "HEAD") != lock["upstream"]["commit"]:
            raise ValueError("Hand checkout differs from the locked upstream commit")
        if git(source, "status", "--porcelain", "--untracked-files=all"):
            raise ValueError("Hand release checkout has local changes; no files overwritten")
    return {"format": 3, "upstream": lock["upstream"], "source_files_sha256": inventory}


def apply(source):
    """Validate the pinned public release; never patch a legacy source tree."""
    manifest = dependency_manifest(source)
    print(f"Verified gesture release {manifest['upstream']['commit']}; no patch applied.")
    return manifest


def pack(source, output):
    if output.exists():
        raise FileExistsError(output)
    if not (source / "hand_gesture_primitives/package.xml").is_file():
        raise ValueError("Gesture source package is missing")
    manifest_data = dependency_manifest(source)
    # Deterministic archive; source inventory also covers installations without Git metadata.
    files = source_paths(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        output.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for path in files:
            info = archive.gettarinfo(str(path), str(path.relative_to(source)))
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            if path.is_file() and not path.is_symlink():
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
            else:
                archive.addfile(info)
        manifest = json.dumps(manifest_data, sort_keys=True).encode()
        info = tarfile.TarInfo("HAND_DEPENDENCY.json")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(f"{digest}  {output.name}\n")
    print(f"{digest}  {output}")


def unpack(archive, destination):
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    expected = checksum.read_text().split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Offline dependency checksum mismatch")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Destination must be empty: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        with tarfile.open(archive) as tar:
            if any(member.issym() or member.islnk() for member in tar.getmembers()):
                raise ValueError("Hand archives must contain real files, not links")
            if any(".git" in Path(member.name).parts for member in tar.getmembers()):
                raise ValueError("Hand archives must not contain Git metadata")
            tar.extractall(temporary, filter="data")
        extracted = Path(temporary)
        meta = json.loads((extracted / "HAND_DEPENDENCY.json").read_text())
        if meta.get("format") == 3:
            actual = dependency_manifest(extracted)
            if meta != actual:
                raise ValueError("Offline hand release identity or source inventory mismatch")
            allowed = set(actual["source_files_sha256"]) | {"HAND_DEPENDENCY.json"}
            unexpected = [
                p.relative_to(extracted).as_posix()
                for p in extracted.rglob("*")
                if p.is_file() and p.relative_to(extracted).as_posix() not in allowed
            ]
            if unexpected:
                raise ValueError(f"Unexpected files in hand release archive: {unexpected}")
        else:
            raise ValueError("Unsupported hand archive manifest; use a public release archive (format 3)")

        if destination.exists():
            destination.rmdir()  # empty only
        extracted.rename(destination)
    print(f"Restored offline dependency to {destination}")


def check_public():
    url = subprocess.check_output(
        ["git", "config", "-f", str(ROOT / ".gitmodules"), "--get", "submodule.primitive.url"],
        text=True,
    ).strip()
    if not _is_public_https_url(url):
        raise ValueError(
            "Public release blocked: hand_gesture_primitives still uses a private/SSH URL. Supply an authorized public HTTPS repository first. Offline bundles are available with the pack command."
        )

    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_ASKPASS": "/bin/false",
    }
    subprocess.run(
        ["git", "-c", "credential.helper=", "ls-remote", url, "HEAD"], env=env, check=True, timeout=30
    )
    print("Anonymous dependency lookup succeeded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["apply", "verify", "lock-release", "pack", "unpack", "check-public"]
    )
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.command in {"pack", "unpack"} and not args.archive:
        parser.error("--archive is required")
    try:
        if args.command == "apply":
            apply(args.source.resolve())
        elif args.command == "verify":
            print(json.dumps(dependency_manifest(args.source.resolve()), indent=2))
        elif args.command == "lock-release":
            lock_release(args.source.resolve())
        elif args.command == "pack":
            pack(args.source.resolve(), args.archive.resolve())
        elif args.command == "unpack":
            unpack(args.archive.resolve(), args.source.resolve())
        else:
            check_public()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
