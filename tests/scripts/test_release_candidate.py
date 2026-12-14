"""Exercise release eligibility offline, without creating tags or publishing artifacts."""

import io
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest
import tomllib
import yaml

from scripts import check_release_candidate as release

REPO = "example/robot"
SHA = "1" * 40
VERSION = tomllib.loads((release.ROOT / "pyproject.toml").read_text())["project"]["version"]


def run(workflow="linker.yml", **overrides):
    return {
        "id": 100,
        "name": release.REQUIRED[workflow],
        "path": f".github/workflows/{workflow}",
        "head_sha": SHA,
        "head_branch": "main",
        "head_repository": {"full_name": REPO},
        "event": "push",
        "run_number": 5,
        "run_attempt": 1,
        "status": "completed",
        "conclusion": "success",
        **overrides,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"event": "pull_request"},
        {"event": "workflow_dispatch"},
        {"head_branch": "feature"},
        {"head_sha": "2" * 40},
        {"head_repository": {"full_name": "fork/robot"}},
        {"path": ".github/workflows/other.yml"},
        {"name": "Unrelated"},
    ],
)
def test_unrelated_success_cannot_qualify(change):
    with pytest.raises(ValueError, match="unexpected source"):
        release.require_success(REPO, "linker.yml", SHA, {"workflow_runs": [run(**change)], "total_count": 1})


@pytest.mark.parametrize(
    "state, conclusion",
    [("queued", None), ("in_progress", None), ("completed", "cancelled"), ("completed", "failure")],
)
def test_older_rerun_cannot_hide_newer_unsuccessful_run(state, conclusion):
    older = run(run_number=4, run_attempt=20)
    latest = run(status=state, conclusion=conclusion)
    for runs in ([older, latest], [latest, older]):
        with pytest.raises(ValueError, match="run 100"):
            release.require_success(REPO, "linker.yml", SHA, {"workflow_runs": runs, "total_count": 2})


def test_incomplete_or_absent_run_history_blocks_upload():
    for runs, count in [([], 0), ([run()], 101)]:
        with pytest.raises(ValueError, match="missing or incomplete"):
            release.require_success(REPO, "linker.yml", SHA, {"workflow_runs": runs, "total_count": count})


def test_rest_query_filters_push_sha_without_hiding_non_success(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr(release.http.client, "HTTPSConnection", constructor)
    connection = constructor.return_value
    reply = io.BytesIO(b'{"workflow_runs":[],"total_count":0}')
    reply.status = 200
    connection.getresponse.return_value = reply
    assert release.fetch_runs(REPO, "security.yml", SHA)["total_count"] == 0
    method, url = connection.request.call_args.args
    assert method == "GET"
    assert urlsplit(url).path == f"/repos/{REPO}/actions/workflows/security.yml/runs"
    assert parse_qs(urlsplit(url).query) == {
        "head_sha": [SHA],
        "event": ["push"],
        "branch": ["main"],
        "per_page": ["100"],
    }
    reply.status = 403
    with pytest.raises(ValueError, match="HTTP 403"):
        release.fetch_runs(REPO, "security.yml", SHA)


@pytest.mark.parametrize(
    "event, ref, checkout, expected",
    [
        ("push", f"refs/tags/v{VERSION}", SHA, 0),
        ("workflow_dispatch", "refs/heads/main", SHA, 0),
        ("workflow_dispatch", "refs/heads/feature", SHA, 1),
        ("pull_request", "refs/heads/main", SHA, 1),
        ("push", "refs/heads/main", SHA, 1),
        ("push", "refs/tags/v1.2.3-rc1", SHA, 1),
        ("push", f"refs/tags/v{VERSION}", "2" * 40, 1),
    ],
)
def test_release_event_and_checked_out_commit(monkeypatch, event, ref, checkout, expected):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("GITHUB_REF", ref)
    monkeypatch.setenv("GITHUB_SHA", SHA)
    monkeypatch.setattr(release, "git_commit", lambda ref: checkout)
    queried = []

    def fetch(repo, workflow, sha):
        queried.append((repo, workflow, sha))
        return {"workflow_runs": [run(workflow)], "total_count": 1}

    monkeypatch.setattr(release, "fetch_runs", fetch)
    assert release.main(["--repository", REPO]) == expected
    assert queried == (
        [(REPO, name, SHA) for name in ("linker.yml", "quality.yml", "security.yml")] if not expected else []
    )


def test_version_mismatch_and_api_failure_return_nonzero(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(release, "git_commit", lambda ref: SHA)
    fetch = Mock(side_effect=TimeoutError("offline"))
    monkeypatch.setattr(release, "fetch_runs", fetch)
    assert release.main(["--repository", REPO, "--tag", "v0.0.0-wrong"]) != 0
    fetch.assert_not_called()
    assert release.main(["--repository", REPO, "--tag", f"v{VERSION}"]) != 0
    fetch.assert_called_once()


def test_upload_requires_all_gates_and_never_runs_for_manual_preflight():
    workflow = yaml.load((release.ROOT / ".github/workflows/release.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"push", "workflow_dispatch"}
    assert workflow["permissions"] == {"actions": "read", "contents": "read"}
    steps = workflow["jobs"]["build"]["steps"]
    assert steps[0]["with"]["fetch-depth"] == "0"
    assert steps[-1]["uses"].startswith("actions/upload-artifact@")
    assert steps[-1]["if"] == "success() && github.event_name == 'push' && github.ref_type == 'tag'"
    commands = [step.get("run", "").strip() for step in steps[:-1]]
    assert "python scripts/check_public_history.py" in commands
    assert "python scripts/check_release_candidate.py" in commands
    audit = next(cmd for cmd in commands if "--verify-public" in cmd)
    assert audit.split(" > ")[0] == (
        "python scripts/prepare_open_source.py --technical-reviews provenance/technical-reviews.json "
        "--dist-dir dist --verify-public"
    )
    assert not any("continue-on-error" in step for step in steps)
