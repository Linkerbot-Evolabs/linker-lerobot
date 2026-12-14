#!/usr/bin/env python3
"""Scan reachable Git objects in a dedicated, full release clone, not just HEAD."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from prepare_open_source import MAX_FILE_BYTES, excluded_reason, git, scan_bytes, sha256


def check(root: Path) -> dict:
    if git(root, "rev-parse", "--is-shallow-repository").strip() != "false":
        raise ValueError("History verification requires a full clone")
    head = git(root, "rev-parse", "HEAD").strip()
    reviews = root / "provenance/technical-reviews.json"
    approved = set()
    if reviews.exists():
        for item in json.loads(reviews.read_text())["reviews"]:
            if item["category"] == "model_data_or_binary_candidate":
                approved.add((item["path"], item["file_sha256"], item["finding_fingerprint"]))
    commits = git(root, "rev-list", "--all", "HEAD").splitlines()
    seen = set()
    failures = Counter()

    def inspect(path, data):
        matches = []
        scan_bytes(path, data, matches, [])
        for match in matches:
            if match["category"] == "model_data_or_binary_candidate":
                match["file_sha256"] = sha256(data)
                fingerprint = sha256(json.dumps(match, sort_keys=True, separators=(",", ":")).encode())
                if (match["path"], match["file_sha256"], fingerprint) in approved:
                    continue
            failures[match["category"]] += 1

    for ref in git(root, "for-each-ref", "--format=%(refname) %(objecttype) %(objectname)").splitlines():
        name, kind, oid = ref.split()
        inspect("ref", name.encode())
        while kind == "tag":
            body = git(root, "cat-file", "tag", oid)
            inspect("tag", body.encode())
            first, second, *_ = body.splitlines()
            oid, kind = first.removeprefix("object "), second.removeprefix("type ")
        if kind != "commit":
            failures["non_commit_ref"] += 1

    # Scan each (path, blob) once. A rename can change the publication rules
    # even if Git reuses an already inspected blob. Never print matched values.
    with subprocess.Popen(
        ["git", "-C", str(root), "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as reader:
        try:
            for commit in commits:
                inspect(
                    "commit", git(root, "show", "-s", "--format=%an <%ae>%n%cn <%ce>%n%B", commit).encode()
                )
                for record in git(root, "ls-tree", "-r", "-z", commit).split("\0"):
                    if not record:
                        continue
                    header, path = record.split("\t", 1)
                    mode, _, oid = header.split()
                    key = (path, oid)
                    if key in seen:
                        continue
                    seen.add(key)
                    if mode == "160000":
                        if excluded_reason(path):
                            failures["withheld_gitlink"] += 1
                        continue
                    reader.stdin.write(oid.encode() + b"\n")
                    reader.stdin.flush()
                    identity, kind, size = reader.stdout.readline().split()
                    if identity.decode() != oid or kind != b"blob" or int(size) > MAX_FILE_BYTES:
                        raise ValueError("Invalid or oversized history object")
                    data = reader.stdout.read(int(size))
                    if reader.stdout.read(1) != b"\n":
                        raise ValueError("Incomplete Git object")
                    inspect(path, data)
        finally:
            reader.stdin.close()
            reader.stdout.close()
    if reader.returncode:
        raise ValueError("Could not read complete Git history")
    return {"head": head, "commits": len(commits), "path_objects": len(seen), "findings": dict(failures)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    report = check(parser.parse_args().root)
    print(json.dumps(report, indent=2))
    raise SystemExit(int(bool(report["findings"])))
