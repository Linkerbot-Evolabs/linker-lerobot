"""Optional robot-model setup preserves Git submodule state and local edits."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUBMODULE = "third_party/rokae_description_source"
MODEL = "rokae_description/urdf/AR5-5_07R-W4C4A2.urdf.xacro"


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def commit(root):
    git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "Fixture")


@pytest.fixture
def source(tmp_path, monkeypatch):
    # Use local remotes and ignore user-specific Git configuration.
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "protocol.file.allow")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "always")
    upstream = tmp_path / "upstream"
    parent = tmp_path / "parent"
    for repository in (upstream, parent):
        repository.mkdir()
        git(repository, "init", "-q")
    for name in (
        "LICENSE",
        MODEL,
        "rokae_description/meshes/example.stl",
        "rokae_hardware/package.xml",
    ):
        path = upstream / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Fixture source\n")
    git(upstream, "add", ".")
    commit(upstream)
    pin = git(upstream, "rev-parse", "HEAD")
    (parent / "scripts").mkdir()
    shutil.copyfile(ROOT / "scripts/setup_robot_models.sh", parent / "scripts/setup_robot_models.sh")
    (parent / ".gitmodules").write_text(
        f'[submodule "rokae_description_source"]\n\tpath = {SUBMODULE}\n\turl = {upstream.as_uri()}\n'
    )
    git(parent, "add", ".")
    git(parent, "update-index", "--add", "--cacheinfo", f"160000,{pin},{SUBMODULE}")
    commit(parent)
    return parent, pin


def setup(parent, *, check=True):
    return subprocess.run(
        ["bash", "scripts/setup_robot_models.sh"],
        cwd=parent,
        check=check,
        capture_output=True,
        text=True,
    )


def test_fresh_setup_fetches_only_model_sources_and_can_repeat(source):
    parent, pin = source
    setup(parent)
    checkout = parent / SUBMODULE
    assert git(checkout, "rev-parse", "HEAD") == pin
    assert (checkout / MODEL).is_file()
    assert (checkout / "LICENSE").is_file()
    assert not (checkout / "rokae_description/meshes").exists()
    assert not (checkout / "rokae_hardware").exists()
    assert (checkout / ".git").is_file()
    setup(parent)
    assert git(parent, "status", "--porcelain") == ""


def test_setup_reuses_cached_repository_after_deinit(source):
    parent, pin = source
    setup(parent)
    checkout = parent / SUBMODULE
    git(parent, "submodule", "deinit", "--", SUBMODULE)
    assert not (checkout / ".git").exists()
    assert (parent / ".git/modules/rokae_description_source").is_dir()
    setup(parent)
    assert git(checkout, "rev-parse", "HEAD") == pin
    assert (checkout / MODEL).is_file()
    assert (checkout / ".git").is_file()
    assert not (checkout / "rokae_description/meshes").exists()
    assert git(parent, "status", "--porcelain") == ""


def test_existing_standard_submodule_checkout_is_reused(source):
    parent, pin = source
    git(parent, "submodule", "update", "--init", "--", SUBMODULE)
    checkout = parent / SUBMODULE
    setup(parent)
    assert git(checkout, "rev-parse", "HEAD") == pin
    assert (checkout / "rokae_description/meshes/example.stl").is_file()
    assert git(parent, "status", "--porcelain") == ""


@pytest.mark.parametrize("path", [MODEL, "local-note.txt"])
def test_local_edits_are_rejected_without_overwriting(source, path):
    parent, pin = source
    setup(parent)
    checkout = parent / SUBMODULE
    changed = checkout / path
    changed.write_text("Local work\n")
    result = setup(parent, check=False)
    assert result.returncode != 0
    assert "local changes" in result.stderr
    assert changed.read_text() == "Local work\n"
    assert git(checkout, "rev-parse", "HEAD") == pin


def test_local_commit_is_rejected_without_resetting(source):
    parent, pin = source
    setup(parent)
    checkout = parent / SUBMODULE
    (checkout / MODEL).write_text("Local model revision\n")
    git(checkout, "add", MODEL)
    commit(checkout)
    local_commit = git(checkout, "rev-parse", "HEAD")
    assert local_commit != pin
    result = setup(parent, check=False)
    assert result.returncode != 0
    assert "differs from the pinned commit" in result.stderr
    assert git(checkout, "rev-parse", "HEAD") == local_commit
    assert (checkout / MODEL).read_text() == "Local model revision\n"
