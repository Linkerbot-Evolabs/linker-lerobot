"""Exercise public gesture release packing, locking and offline transport."""

import hashlib
import importlib.util
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("dependency_upgrade", ROOT / "scripts/gesture_dependency.py")
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)


@pytest.fixture
def release_source(tmp_path, monkeypatch):
    source = tmp_path / "release"
    for name, content in {
        "hand_gesture_primitives/package.xml": "<package><version>0.2.0</version></package>\n",
        "hand_gesture_primitives/hand_gesture_primitives/runtime.py": "VERSION = 2\n",
        "messages/example/package.xml": "<package/>\n",
        "data/urdf/o6/right/hand.urdf": "<robot name='test'/>\n",
        "data/urdf/o6/meshes/finger.stl": "solid test\n",
        "README.md": "Release usage\n",
        "docs/workbench.md": "Standalone workbench upgrade and acceptance guide\n",
        "LICENSE": "MIT\n",
        "NOTICE": "Source provenance\n",
        "pyproject.toml": "[tool.ruff]\nline-length = 99\n",
    }.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@localhost",
            "commit",
            "-qm",
            "Synthetic release",
        ],
        check=True,
    )
    parent = tmp_path / "parent-checkout"
    (parent / ".git").mkdir(parents=True)
    monkeypatch.setattr(helper, "ROOT", parent)
    monkeypatch.setattr(helper, "LOCK", tmp_path / "release-lock.json")
    lock = helper.lock_release(source)
    monkeypatch.setattr(helper, "parent_pin", lambda: lock["upstream"]["commit"])
    return source


def test_release_validation_does_not_modify_checkout(release_source):
    before = helper.source_inventory(release_source)

    manifest = helper.apply(release_source)
    assert manifest["format"] == 3 and manifest["upstream"]["repository"] == helper.REPOSITORY
    assert helper.source_inventory(release_source) == before
    assert not (release_source / "HAND_DEPENDENCY.json").exists()
    assert not helper.git(release_source, "status", "--porcelain")


def test_release_archive_roundtrip_is_deterministic_and_carries_urdf(release_source, tmp_path):
    first, second = tmp_path / "first.tar.gz", tmp_path / "second.tar.gz"
    helper.pack(release_source, first)
    helper.pack(release_source, second)
    assert first.read_bytes() == second.read_bytes()
    destination = tmp_path / "restored"
    helper.unpack(first, destination)
    assert (destination / "data/urdf/o6/meshes/finger.stl").is_file()
    assert (destination / "docs/workbench.md").read_bytes() == (
        release_source / "docs/workbench.md"
    ).read_bytes()
    assert helper.dependency_manifest(destination) == helper.dependency_manifest(release_source)
    assert json.loads((destination / "HAND_DEPENDENCY.json").read_text())["format"] == 3


@pytest.mark.parametrize("change", ["source", "head", "parent", "untracked"])
def test_release_identity_rejects_unaccepted_changes(release_source, monkeypatch, change):
    if change == "source":
        (release_source / "data/urdf/o6/right/hand.urdf").write_text("changed")
    elif change == "head":
        subprocess.run(
            [
                "git",
                "-C",
                str(release_source),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@localhost",
                "commit",
                "--allow-empty",
                "-qm",
                "Other commit",
            ],
            check=True,
        )
    elif change == "parent":
        monkeypatch.setattr(helper, "parent_pin", lambda: "f" * 40)
    else:
        (release_source / "unexpected.txt").write_text("local work")
    with pytest.raises(ValueError):
        helper.dependency_manifest(release_source)


@pytest.mark.parametrize("change", ["upstream", "inventory", "extra", "link", "git-metadata"])
def test_release_rejects_tampered_archive_even_with_updated_transport_hash(release_source, tmp_path, change):

    meta = helper.dependency_manifest(release_source)
    if change == "upstream":
        meta["upstream"]["commit"] = "e" * 40
    elif change == "inventory":
        meta["source_files_sha256"]["README.md"] = "e" * 64
    archive = tmp_path / "tampered.tar.gz"
    with tarfile.open(archive, "w:gz") as out:
        for path in helper.source_paths(release_source):
            out.add(path, arcname=path.relative_to(release_source).as_posix(), recursive=False)
        data = json.dumps(meta).encode()
        info = tarfile.TarInfo("HAND_DEPENDENCY.json")
        info.size = len(data)
        out.addfile(info, io.BytesIO(data))
        if change == "extra":
            info = tarfile.TarInfo("unexpected.txt")
            out.addfile(info, io.BytesIO())
        elif change == "git-metadata":
            out.addfile(tarfile.TarInfo(".git/config"), io.BytesIO())
        elif change == "link":
            info = tarfile.TarInfo("extra-link")
            info.type, info.linkname = tarfile.SYMTYPE, "README.md"
            out.addfile(info)
    archive.with_suffix(".gz.sha256").write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        helper.unpack(archive, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_lock_generation_rejects_modified_upstream(release_source):
    (release_source / "README.md").write_text("uncommitted")
    before = helper.LOCK.read_bytes()
    with pytest.raises(ValueError, match="clean upstream"):
        helper.lock_release(release_source)
    assert helper.LOCK.read_bytes() == before


def test_release_lock_supports_verified_gitless_source_deployment(release_source, tmp_path, monkeypatch):
    monkeypatch.setattr(helper, "ROOT", tmp_path / "gitless-deployment")

    def no_parent_git():
        pytest.fail("A source archive must not fall back to an ancestor Git repository")

    monkeypatch.setattr(helper, "parent_pin", no_parent_git)
    assert helper.dependency_manifest(release_source)["format"] == 3
