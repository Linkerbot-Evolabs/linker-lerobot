"""Source identity must follow installed code even when launched in another checkout."""

import subprocess
from pathlib import Path

from lerobot.__version__ import UPSTREAM_COMMIT, UPSTREAM_VERSION
from linker_lerobot import provenance


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, text=True, capture_output=True
    ).stdout.strip()


def _repository(root):
    root.mkdir()
    _git(root, "init", "--quiet")
    (root / "source.txt").write_text(root.name)
    _git(root, "add", "source.txt")
    _git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "source")
    return _git(root, "rev-parse", "HEAD")


def test_other_working_directory_and_git_environment_cannot_change_source_identity(tmp_path, monkeypatch):
    source, foreign = tmp_path / "installed", tmp_path / "foreign"
    expected = _repository(source)
    other = _repository(foreign)
    assert other != expected
    monkeypatch.chdir(foreign)
    monkeypatch.setenv("GIT_DIR", str(foreign / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(foreign))
    monkeypatch.setenv("GIT_INDEX_FILE", str(foreign / ".git/index"))
    assert provenance._git_identity(source) == (expected, False)
    (source / "source.txt").write_text("changed")
    assert provenance._git_identity(source) == (expected, True)


def test_source_archive_does_not_inherit_enclosing_repository(tmp_path):
    enclosing = tmp_path / "outer"
    _repository(enclosing)
    archive = enclosing / "source-archive"
    archive.mkdir()
    assert provenance._git_identity(archive) == (None, None)


def test_missing_git_is_supported(tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git is not installed")

    monkeypatch.setattr(provenance.subprocess, "run", unavailable)
    assert provenance._git_identity(tmp_path) == (None, None)


def test_public_provenance_uses_installed_source_and_preserves_episode_fields(tmp_path, monkeypatch):
    caller = tmp_path / "unrelated"
    caller.mkdir()
    monkeypatch.chdir(caller)
    seen = []

    def identity(root):
        seen.append(root)
        return "a" * 40, True

    monkeypatch.setattr(provenance, "_git_identity", identity)
    result = provenance.software_provenance()
    assert seen == [Path(provenance.__file__).resolve().parents[2]]
    assert result == {
        "linker-lerobot": provenance.__version__,
        "lerobot_upstream": UPSTREAM_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "git_commit": "a" * 40,
        "git_dirty": True,
    }
