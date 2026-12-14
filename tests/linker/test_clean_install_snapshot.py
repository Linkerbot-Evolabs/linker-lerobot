"""Ensure clean validation cannot silently reuse local generated dependencies."""

import hashlib
import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("clean_snapshot", ROOT / "scripts/validate_clean_install.py")
HELPER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HELPER)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def fixture_repo(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    git(root, "init", "--quiet")
    git(root, "config", "user.name", "Snapshot test")
    git(root, "config", "user.email", "test@localhost")
    (root / ".gitignore").write_text("*.xml\nlog/\n__pycache__/\nnode_modules/\n")
    (root / "README.md").write_text("original")
    (root / "deleted.txt").write_text("deleted")
    (root / ".gitmodules").write_text(
        '[submodule "hand"]\npath = third_party/primitive\nurl = https://example.invalid/hand.git\n'
    )
    git(root, "add", ".")
    git(root, "commit", "--quiet", "-m", "original")
    commit = git(root, "rev-parse", "HEAD").decode().strip()
    git(root, "update-index", "--add", "--cacheinfo", f"160000,{commit},third_party/primitive")
    (root / "README.md").write_text("working tree modification")
    (root / "deleted.txt").unlink()
    return root


def test_snapshot_keeps_new_messages_and_internal_links_without_artifacts(tmp_path):
    root = fixture_repo(tmp_path)
    for name in (
        "src/linker_lerobot/new_msgs/package.xml",
        "third_party/linker_pico_servo/package.xml",
        "third_party/linker_pico_servo/controller_plugin.xml",
        "third_party/linker_pico_servo/mock_plugin.xml",
        "src/linker_lerobot/new_module.py",
        "scripts/new_setup.sh",
        "docs/new-install.md",
        "constraints/new.lock",
        "environment.yml",
        "log/current.log",
        "src/linker_lerobot/__pycache__/generated.pyc",
        "web/node_modules/generated.js",
        "third_party/primitive/private.py",
        "third_party/hand_gesture_primitives/legacy.py",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("new content")
    link = root / "third_party/linker_pico_servo/linked_msgs"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to("../../src/linker_lerobot/new_msgs", target_is_directory=True)
    index_before = (root / ".git/index").read_bytes()
    destination = tmp_path / "snapshot"
    manifest = HELPER.stage(root, destination)
    assert (root / ".git/index").read_bytes() == index_before
    assert (destination / "README.md").read_text() == "working tree modification"
    assert (destination / "src/linker_lerobot/new_msgs/package.xml").exists()
    assert (destination / link.relative_to(root)).is_symlink()
    assert (destination / link.relative_to(root) / "package.xml").exists()
    for name in ("deleted.txt", "log", "web/node_modules", "src/linker_lerobot/__pycache__"):
        assert not (destination / name).exists()
    assert not list((destination / "third_party/primitive").iterdir())
    assert not (destination / "third_party/hand_gesture_primitives").exists()
    assert (root / "third_party/hand_gesture_primitives/legacy.py").read_text() == "new content"
    assert git(destination, "status", "--porcelain") == b""
    assert "--profile core" in HELPER.commands(manifest)
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "--quiet", "--no-local", str(destination), str(clone)], check=True)
    assert (clone / link.relative_to(root) / "package.xml").exists()
    for name in ("package.xml", "controller_plugin.xml", "mock_plugin.xml"):
        assert (clone / "third_party/linker_pico_servo" / name).read_text() == "new content"


def test_hand_archive_checksums_are_validated_and_archive_stays_outside_git(tmp_path):
    root = fixture_repo(tmp_path)
    archive = tmp_path / "hand.tar.gz"
    archive.write_bytes(b"separately supplied offline archive")
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    checksum.write_text("incorrect")
    destination = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="checksum"):
        HELPER.stage(root, destination, archive)
    assert not destination.exists()
    checksum.write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
    manifest = HELPER.stage(root, destination, archive)
    assert Path(manifest["hand_archive"]).read_bytes() == archive.read_bytes()
    assert git(destination, "status", "--porcelain") == b""
    assert ".clean-validation" not in git(destination, "ls-files").decode()
    assert "--profile full --hand-archive" in HELPER.commands(manifest)


def test_snapshot_refuses_external_symlinks_and_existing_files(tmp_path):
    root = fixture_repo(tmp_path)
    source = root / "src"
    source.mkdir()
    (source / "external.py").symlink_to("/etc/os-release")
    with pytest.raises(ValueError, match="external"):
        HELPER.stage(root, tmp_path / "snapshot")
    with pytest.raises(ValueError, match="outside"):
        HELPER.stage(root, root / "snapshot")
