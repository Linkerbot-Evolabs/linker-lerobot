#!/usr/bin/env python3
"""Create/verify an internal release. Does not publish, overwrite, or start devices."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

from deployment import ROOT, checked_copy, sha, tree_hashes, verify_files, write_json
from gesture_dependency import dependency_manifest, pack, source_inventory as hand_inventory
from validate_clean_install import source_files, stage


def tar_directory(source, output):
    # Internal deployment archives carry no credentials, Git remotes, or machine caches.
    with tarfile.open(output, "w:gz") as archive:
        for path in sorted(source.rglob("*")):
            if ".git" in path.relative_to(source).parts:
                continue
            archive.add(path, arcname=str(Path(source.name) / path.relative_to(source)), recursive=False)


def source_inventory(root):
    return {
        str(p): "symlink:" + os.readlink(root / p) if (root / p).is_symlink() else sha(root / p)
        for p in source_files(root)
    }


def create(args):
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    if not re.fullmatch(r"deployment-[0-9]{8}-rc[0-9]+", args.version):
        raise ValueError("Use an RC identifier; a second-machine acceptance is required for a final tag")
    # Inputs must have their original SDK inventory; verify before copying anything.
    for source in (args.arm_sdk, args.hand_sdk):
        verify_files(source, json.loads((source / "snapshot.json").read_text())["files"])
    validation = json.loads(args.validation.read_text())
    if validation.get("ok") is not True:
        raise ValueError("Release requires successful local acceptance evidence")
    hashes = source_inventory(ROOT)
    if validation.get("source_files_sha256") != hashes:
        raise ValueError("Source changed after acceptance; refresh validation before archiving")
    hand_dependency = dependency_manifest(ROOT / "third_party/primitive")
    if validation.get("hand_upstream") != hand_dependency["upstream"]:
        raise ValueError("Gesture upstream release differs from validated version")
    verify_files(args.station, json.loads((args.station / "assets.sha256.json").read_text()))
    hand_hashes = hand_inventory(ROOT / "third_party/primitive")
    if validation.get("hand_source_files_sha256") != hand_hashes:
        raise ValueError("Hand source differs from accepted inventory")
    station_hashes = tree_hashes(args.station)
    if validation.get("station_files_sha256") != station_hashes:
        raise ValueError("Station differs from accepted inventory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".release-", dir=output.parent) as temporary:
        directory = Path(temporary)
        deps = directory / "dependencies"
        deps.mkdir()
        pack(ROOT / "third_party/primitive", deps / "hand-source.tar.gz")
        checked_copy(args.arm_sdk, deps / "arm-sdk")
        checked_copy(args.hand_sdk, deps / "hand-sdk")
        write_json(deps / "dependencies.json", {"format": 1, "files": tree_hashes(deps)})
        source = directory / "source"
        snapshot = stage(ROOT, source)
        snapshot["snapshot"] = str(output / "source")
        # Commit is in an isolated release repository; never alter the development index.
        subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "-c",
                "user.name=Linker deployment",
                "-c",
                "user.email=deployment@localhost",
                "tag",
                "-a",
                args.version,
                "-m",
                f"Internal deployment candidate {args.version}; second-machine acceptance pending",
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "bundle", "create", str(directory / "source.git.bundle"), "--all"],
            check=True,
        )
        checked_copy(args.station, directory / "station")
        evidence = directory / "evidence"
        evidence.mkdir()
        checked_copy(args.validation, evidence / "acceptance.json")
        if args.evidence:
            for path in args.evidence:
                checked_copy(path, evidence / path.name)
        (evidence / "source-working-tree.txt").write_bytes(
            subprocess.check_output(["git", "-C", str(ROOT), "status", "--short"])
        )
        (evidence / "source-diff-stat.txt").write_bytes(
            subprocess.check_output(["git", "-C", str(ROOT), "diff", "HEAD", "--stat"])
        )
        (evidence / "source-changes.patch").write_bytes(
            subprocess.check_output(["git", "-C", str(ROOT), "diff", "HEAD", "--binary"])
        )
        (evidence / "host-packages.tsv").write_bytes(
            subprocess.check_output(["dpkg-query", "-W", "-f=${Package}\t${Version}\t${Architecture}\n"])
        )
        (evidence / "os-release.txt").write_bytes(Path("/etc/os-release").read_bytes())
        (evidence / "apt-policy.txt").write_bytes(subprocess.check_output(["apt-cache", "policy"]))
        write_json(evidence / "snapshot.json", snapshot)
        revisions = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "--stage"], text=True)
        links = {
            line.split("\t")[1]: line.split()[1]
            for line in revisions.splitlines()
            if line.startswith("160000 ")
        }
        manifest = {
            "format": 1,
            "version": args.version,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": "release-candidate",
            "second_machine_acceptance": "pending",
            "source_commit": snapshot["snapshot_head"],
            "development_base": snapshot["source_head"],
            "submodules": links,
            "station_files_sha256": station_hashes,
            "hand_source_files_sha256": hand_hashes,
            "acceptance_scope": validation.get("scope", "unspecified"),
            "hardware_acceptance": validation.get("hardware_acceptance", {"status": "not-repeated"}),
            "dependency_files_sha256": json.loads((deps / "dependencies.json").read_text())["files"],
            "validation_sha256": sha(args.validation),
            "hand_dependency_format": hand_dependency["format"],
            "hand_upstream": hand_dependency["upstream"],
            "supported_host": "Ubuntu 24.04 amd64 / ROS Jazzy / CPython 3.12",
            "distribution": "source snapshot; component licenses and provenance are recorded separately",
        }
        for name in ("source", "dependencies", "station", "evidence"):
            tar_directory(directory / name, directory / (name + ".tar.gz"))
        manifest["files"] = {p.name: sha(p) for p in sorted(directory.iterdir()) if p.is_file()}
        write_json(directory / "release.json", manifest)
        (directory / "SHA256SUMS").write_text(
            "".join(
                f"{sha(p)}  {p.name}\n"
                for p in sorted(directory.iterdir())
                if p.is_file() and p.name != "SHA256SUMS"
            )
        )
        if (
            source_inventory(ROOT) != hashes
            or dependency_manifest(ROOT / "third_party/primitive") != hand_dependency
            or hand_inventory(ROOT / "third_party/primitive") != hand_hashes
        ):
            raise ValueError("Source changed during packaging; no candidate published")
        if tree_hashes(args.station) != station_hashes:
            raise ValueError("Station changed during packaging; no candidate published")
        directory.rename(output)
    print(f"Internal candidate: {output}; source commit {snapshot['snapshot_head']}; no publication")


def verify(args):
    directory = args.directory.resolve()
    manifest = json.loads((directory / "release.json").read_text())
    verify_files(directory, manifest["files"])
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        verify_files(directory, {name: digest})
    print(f"Archive checksums passed: {manifest['version']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create_parser = sub.add_parser("create")
    create_parser.add_argument("--version", required=True)
    create_parser.add_argument("--validation", type=Path, required=True)
    for name in ("output", "arm-sdk", "hand-sdk", "station"):
        create_parser.add_argument("--" + name, type=Path, required=True)
    create_parser.add_argument("--evidence", type=Path, action="append")
    sub.add_parser("verify").add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        {"create": create, "verify": verify}[args.command](args)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"[release] {exc}\n")


if __name__ == "__main__":
    main()
