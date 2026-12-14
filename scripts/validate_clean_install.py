#!/usr/bin/env python3
"""Stage a clean, locally committed source snapshot and print installation commands.

No installation runs automatically. The source checkout/index, existing Conda
installation, ROS overlays and public primitive submodule are never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

GIT = shutil.which("git") or "/usr/bin/git"

SOURCE_ROOTS = (
    "config",
    "configs",
    "src",
    "scripts",
    "docs",
    "constraints",
    "tests",
    "web",
    ".github",
    "patches",
    "third_party/linker_pico_servo",
)
ROOT_ADDITIONS = {"environment.yml", "environment-pi05.yml", "NOTICE"}
GENERATED_PARTS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".cache",
    ".hypothesis",
    "build",
    "install",
    "dist",
    "log",
    "logs",
    "outputs",
    "test-results",
    "playwright-report",
    ".clean-validation",
}
GENERATED_PREFIXES = (
    "ros2_ws",
    "third_party/primitive",
    # Switching from the internal submodule can leave an untracked checkout.
    # Preserve it locally, but never copy that private source into a release.
    "third_party/hand_gesture_primitives",
    "src/linker_lerobot/web/static",
)
SOURCE_SUFFIXES = {
    ".py",
    ".sh",
    ".json",
    ".yaml",
    ".yml",
    ".md",
    ".mdx",
    ".toml",
    ".lock",
    ".txt",
    ".xml",
    ".msg",
    ".srv",
    ".action",
    ".cpp",
    ".hpp",
    ".h",
    ".cmake",
    ".proto",
    ".in",
    ".ts",
    ".tsx",
    ".vue",
    ".html",
    ".css",
    ".svg",
    ".patch",
    ".urdf",
}


def _git(root: Path, *arguments: str) -> bytes:
    return subprocess.check_output([GIT, "-C", str(root), *arguments])


def _excluded(relative: Path) -> bool:
    text = relative.as_posix()
    return (
        bool(GENERATED_PARTS.intersection(relative.parts))
        or any(text == prefix or text.startswith(prefix + "/") for prefix in GENERATED_PREFIXES)
        or any(part.endswith(".egg-info") for part in relative.parts)
        or relative.suffix in {".pyc", ".pyo", ".log", ".orig"}
    )


def source_files(root: Path) -> list[Path]:
    """Include tracked changes/deletions plus new source, even ignored ROS XML."""
    tracked_paths = {
        Path(os.fsdecode(name)) for name in _git(root, "ls-files", "-z", "--cached").split(b"\0") if name
    }
    candidates = {
        Path(os.fsdecode(name))
        for name in _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split(b"\0")
        if name
    }
    # Some broad inherited ignore patterns hide ROS package.xml and other source.
    # Enumerate only explicit project source roots, never arbitrary local folders.
    for name in SOURCE_ROOTS:
        source = root / name
        if not source.is_dir():
            continue
        for directory, subdirectories, filenames in os.walk(source, followlinks=False):
            parent = Path(directory)
            for child in list(subdirectories):
                path = parent / child
                relative = path.relative_to(root)
                if _excluded(relative):
                    subdirectories.remove(child)
                elif path.is_symlink():
                    candidates.add(relative)
                    subdirectories.remove(child)
            for name in filenames:
                path = parent / name
                if path.suffix in SOURCE_SUFFIXES or name in {"LICENSE", "NOTICE", "CMakeLists.txt"}:
                    candidates.add(path.relative_to(root))
    candidates.update(Path(name) for name in ROOT_ADDITIONS if (root / name).exists())
    selected: set[Path] = set()
    for relative in candidates:
        if _excluded(relative):
            continue
        # Unknown top-level user files are not part of a clean deliverable.
        if (
            relative not in {Path(name) for name in ROOT_ADDITIONS}
            and not any(relative == Path(name) or Path(name) in relative.parents for name in SOURCE_ROOTS)
            and relative not in tracked_paths
        ):
            continue
        path = root / relative
        # A directory moved to a symlink can still have old children in Git's
        # index. Copy the symlink itself, never dereference/copy those children.
        for parent in reversed(relative.parents):
            if parent != Path(".") and (root / parent).is_symlink():
                relative, path = parent, root / parent
                break
        if path.is_symlink():
            target = path.resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise ValueError(f"Snapshot cannot depend on external/missing symlink: {relative}")
            selected.add(relative)
        elif path.is_file():
            selected.add(relative)
        # Missing tracked files are deletions in the current working tree.
    return sorted(selected)


def stage(root: Path, destination: Path, hand_archive: Path | None = None) -> dict:
    root, destination = root.resolve(), destination.resolve()
    if destination == root or destination.is_relative_to(root):
        raise ValueError("Snapshot must be outside the source checkout")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"Snapshot destination must be empty: {destination}")
    archive_digest = None
    if hand_archive:
        hand_archive = hand_archive.resolve()
        checksum = hand_archive.with_suffix(hand_archive.suffix + ".sha256")
        expected = checksum.read_text().split()[0]
        archive_digest = hashlib.sha256(hand_archive.read_bytes()).hexdigest()
        if archive_digest != expected:
            raise ValueError("Hand archive checksum mismatch")
    selected = source_files(root)
    destination.mkdir(parents=True, exist_ok=True)
    for relative in selected:
        source, target = root / relative, destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            target.symlink_to(os.readlink(source), target_is_directory=source.is_dir())
        else:
            shutil.copy2(source, target)
    for relative in selected:
        target = destination / relative
        if target.is_symlink() and (not target.resolve().is_relative_to(destination) or not target.exists()):
            raise ValueError(f"Snapshot has unresolved internal symlink: {relative}")
    subprocess.run([GIT, "init", "--quiet", str(destination)], check=True)
    # Force-add only the reviewed list: broad inherited ignores must not omit
    # newly migrated ROS package files. The original index is never touched.
    subprocess.run([GIT, "-C", str(destination), "add", "--force", "--", *map(str, selected)], check=True)
    for record in _git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        metadata, path = record.split(b"\t", 1)
        mode, commit, _ = metadata.decode().split()
        if mode == "160000":
            (destination / os.fsdecode(path)).mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    GIT,
                    "-C",
                    str(destination),
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    f"{mode},{commit},{os.fsdecode(path)}",
                ],
                check=True,
            )
    subprocess.run(
        [
            GIT,
            "-C",
            str(destination),
            "-c",
            "user.name=Clean install validation",
            "-c",
            "user.email=validation@localhost",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "Local clean installation snapshot",
        ],
        check=True,
    )
    archived = None
    if hand_archive:
        archive_dir = destination / ".clean-validation"
        archive_dir.mkdir()
        archived = archive_dir / hand_archive.name
        shutil.copy2(hand_archive, archived)
        archived.with_suffix(archived.suffix + ".sha256").write_text(f"{archive_digest}  {archived.name}\n")
        with (destination / ".git/info/exclude").open("a") as stream:
            stream.write("\n/.clean-validation/\n")
    manifest = {
        "source": str(root),
        "snapshot": str(destination),
        "file_count": len(selected),
        "source_head": _git(root, "rev-parse", "HEAD").decode().strip(),
        "snapshot_head": _git(destination, "rev-parse", "HEAD").decode().strip(),
        "hand_archive": str(archived) if archived else None,
        "hand_sha256": archive_digest,
        "files": [str(path) for path in selected],
    }
    (destination / ".git/clean-install-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def commands(manifest: dict) -> str:
    snapshot = Path(manifest["snapshot"])
    clone = snapshot.with_name(snapshot.name + "-checkout")
    environment = "linker-clean-" + hashlib.sha256(str(snapshot).encode()).hexdigest()[:8]
    profile = "full" if manifest["hand_archive"] else "core"
    archive_option = (
        " --hand-archive " + shlex.quote(manifest["hand_archive"]) if manifest["hand_archive"] else ""
    )
    q = shlex.quote
    return "\n".join(
        [
            "# The following commands are printed only; no installation has run.",
            f"git clone --no-local {q(str(snapshot))} {q(str(clone))}",
            f"cd {q(str(clone))}",
            "unset PYTHONPATH AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH LD_LIBRARY_PATH",
            f"export LINKER_CONDA_ENV={q(environment)}",
            f"bash scripts/setup_conda.sh --profile {profile}{archive_option}",
            "source scripts/activate_linker.sh",
            "python scripts/check_standalone.py",
            "linker-lerobot-check --strict --ros",
            "# Follow the profile-specific test commands in the installation guide.",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Empty snapshot directory outside the current checkout")
    parser.add_argument("--stage-only", action="store_true", help="Explicitly stage only (also the default)")
    parser.add_argument(
        "--hand-archive", type=Path, help="Optional offline archive with adjacent .sha256 checksum"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output or Path(tempfile.mkdtemp(prefix="linker-clean-source-"))
    try:
        manifest = stage(root, output, args.hand_archive)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Clean snapshot failed: {error}\n")
    print(f"Staged {manifest['file_count']} files at {manifest['snapshot']}")
    print(f"Manifest: {Path(manifest['snapshot']) / '.git/clean-install-manifest.json'}")
    print(commands(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
