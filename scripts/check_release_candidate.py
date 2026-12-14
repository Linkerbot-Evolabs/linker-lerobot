#!/usr/bin/env python3
# Copyright 2026 Linker contributors.
# SPDX-License-Identifier: Apache-2.0
"""Require the exact project tag and successful main-push CI for the checked-out commit."""

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlencode

import tomllib

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {"linker.yml": "Linker LeRobot", "quality.yml": "Quality", "security.yml": "Security"}


def git_commit(ref):
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=ROOT, text=True
    ).strip()


def candidate(sha, version, tag, env):
    """Manual runs are preflight only. A tag event must identify the exact checkout."""
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", version):
        raise ValueError("Expected a stable MAJOR.MINOR.PATCH project.version")
    expected = f"v{version}"
    if tag is not None and tag != expected:
        raise ValueError(f"Candidate tag must match pyproject.toml: {expected}")
    if env.get("GITHUB_ACTIONS") == "true":
        if env.get("GITHUB_SHA") != sha:
            raise ValueError("Checkout does not match GITHUB_SHA")
        event, ref = env.get("GITHUB_EVENT_NAME"), env.get("GITHUB_REF")
        if event == "push" and ref == f"refs/tags/{expected}":
            if git_commit(ref) != sha:
                raise ValueError("Tag does not resolve to the checked-out commit")
        elif event != "workflow_dispatch" or ref != "refs/heads/main":
            raise ValueError(f"Expected a push of {expected} or manual preflight on main")
    return expected


def fetch_runs(repo, workflow, sha):
    # Do not filter by success: a more recent failed or in-progress run must block upload.
    query = urlencode({"head_sha": sha, "branch": "main", "event": "push", "per_page": 100})
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "linker-lerobot-release-check",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    client = http.client.HTTPSConnection("api.github.com", timeout=20)
    try:
        client.request("GET", f"/repos/{repo}/actions/workflows/{workflow}/runs?{query}", headers=headers)
        response = client.getresponse()
        if response.status != 200:
            raise ValueError(f"{workflow}: GitHub Actions API returned HTTP {response.status}")
        return json.load(response)
    finally:
        client.close()


def require_success(repo, workflow, sha, result):
    name = REQUIRED[workflow]
    runs = result["workflow_runs"]
    if not runs or result["total_count"] != len(runs):
        raise ValueError(f"{name}: missing or incomplete main push history for {sha}")
    for run in runs:
        if (
            run["head_sha"] != sha
            or run["head_branch"] != "main"
            or run["event"] != "push"
            or run["head_repository"]["full_name"].lower() != repo.lower()
            or run["path"] != f".github/workflows/{workflow}"
            or run["name"] != name
        ):
            raise ValueError(f"{name}: unexpected source for workflow run")
    # A rerun increments run_attempt but keeps its original run_number.
    latest = max(runs, key=lambda run: (run["run_number"], run["run_attempt"]))
    if latest["status"] != "completed" or latest["conclusion"] != "success":
        raise ValueError(f"{name}: run {latest['id']} is {latest['status']}/{latest['conclusion']}")
    return latest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--tag", help="Proposed tag for local preflight, before creating it")
    args = parser.parse_args(argv)
    repo = args.repository
    if not repo or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", repo):
        parser.error("Supply --repository OWNER/REPO or GITHUB_REPOSITORY")
    try:
        sha = git_commit("HEAD")
        with (ROOT / "pyproject.toml").open("rb") as file:
            version = tomllib.load(file)["project"]["version"]
        tag = candidate(sha, version, args.tag, os.environ)
        print(f"Checking {repo} {tag} at {sha}")
        for workflow, name in REQUIRED.items():
            run = require_success(repo, workflow, sha, fetch_runs(repo, workflow, sha))
            print(f"{name}: https://github.com/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}")
    except (
        OSError,
        http.client.HTTPException,
        subprocess.CalledProcessError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"Release blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
