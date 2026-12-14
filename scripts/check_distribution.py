#!/usr/bin/env python3
"""Verify exact resources, source notices and documentation in built distributions."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

import tomllib

PACKAGE_ROOT = Path("src/linker_lerobot")
RESOURCE_TREES = (
    "ros2/rokae_control_msgs",
    "pico/roboteleop_msgs",
    "cameras/native_jpeg",
    "cameras/decxin_driver",
    "ros2/hand_driver",
    "ros2/hand_sdk_vendor",
    "assets",
)
REQUIRED_FILES = (
    "pico/pico_teleop_pkg/proto/PXREAService.proto",
    "recording/record_config.yaml",
    "cameras/native_capture.json",
    "cameras/decxin_native30.json",
    "cameras/decxin_udp.xml",
    "web/static/index.html",
)
SDIST_ROOT_DOCUMENTS = (
    "README.md",
    "README.zh-CN.md",
    "CONTRIBUTING.md",
    "MAINTAINERS.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "CHANGELOG.md",
)
WHEEL_PROVENANCE = {
    "provenance/spatial-forcing/LICENSE": "share/linker_lerobot/provenance/spatial-forcing/LICENSE",
    "provenance/first-party.md": "share/linker_lerobot/provenance/first-party.md",
    "provenance/components.json": "share/linker_lerobot/provenance/components.json",
    "provenance/evo-rl/LICENSE": "share/linker_lerobot/provenance/evo-rl/LICENSE",
    "provenance/evo-rl/README.md": "share/linker_lerobot/provenance/evo-rl/README.md",
    "provenance/hxdoit-lerobot/README.md": "share/linker_lerobot/provenance/hxdoit-lerobot/README.md",
}


def read_artifact(path: Path) -> dict[str, bytes]:
    """Read regular files only; reject ambiguous or escaping archive names."""
    members: dict[str, bytes] = {}

    def add(name: str, data: bytes) -> None:
        parts = PurePosixPath(name)
        if (
            parts.is_absolute()
            or ".." in parts.parts
            or "\\" in name
            or name in members
            or parts.as_posix() != name
        ):
            raise ValueError("Unsafe or duplicate archive member")
        members[name] = data

    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("Distribution contains a symbolic link")
                if not member.is_dir():
                    add(member.filename, archive.read(member))
    else:
        with tarfile.open(path, "r:gz") as archive:
            for member in archive.getmembers():
                if member.isfile():
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise ValueError("Unreadable archive member")
                    add(member.name, stream.read())
                elif not member.isdir():
                    raise ValueError("Distribution contains a non-regular archive member")
    return members


def check_artifact(path: Path, root: Path) -> list[str]:
    wheel = path.suffix == ".whl"
    try:
        members = read_artifact(path)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        return [f"{path.name}: invalid archive ({type(error).__name__})"]
    problems = []
    if wheel:
        metadata_roots = {name.split("/", 1)[0] for name in members if name.endswith(".dist-info/METADATA")}
        if len(metadata_roots) != 1:
            return [f"{path.name}: expected exactly one wheel metadata directory"]
        metadata_root = next(iter(metadata_roots))
        data_root = metadata_root.removesuffix(".dist-info") + ".data/data/"
        prefix = ""
    else:
        roots = {name.split("/", 1)[0] for name in members}
        if len(roots) != 1 or any("/" not in name for name in members):
            return [f"{path.name}: expected exactly one sdist root directory"]
        prefix = next(iter(roots)) + "/"

    def require(target: str, source: Path) -> None:
        if not source.is_file() or not source.stat().st_size:
            problems.append(f"{path.name}: missing or empty source {source.relative_to(root)}")
        elif not members.get(target):
            problems.append(f"{path.name}: missing or empty {target}")
        elif hashlib.sha256(members[target]).digest() != hashlib.sha256(source.read_bytes()).digest():
            problems.append(f"{path.name}: content differs from source: {target}")

    # Only the backend metadata and the compiled frontend may lack a tracked source.
    if (root / "pyproject.toml").is_file():
        project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
        version = project["version"]
        entry_name = (
            f"{metadata_root}/entry_points.txt"
            if wheel
            else prefix + "src/linker_lerobot.egg-info/entry_points.txt"
        )
        entries = configparser.ConfigParser(interpolation=None)
        entries.optionxform = str
        try:
            entries.read_string(members.get(entry_name, b"").decode())
            expected_entries = {"console_scripts": project["scripts"], **project.get("entry-points", {})}
            if {section: dict(entries[section]) for section in entries.sections()} != expected_entries:
                problems.append(f"{path.name}: commands or plugins differ from pyproject.toml")
        except (configparser.Error, UnicodeError):
            problems.append(f"{path.name}: invalid entry points")
        if (
            not wheel
            and members.get(prefix + "setup.cfg", b"").split()
            != b"[egg_info] tag_build = tag_date = 0".split()
        ):
            problems.append(f"{path.name}: unexpected generated setup.cfg")
        dist_name = f"linker_lerobot-{version}"
        metadata_name = f"{dist_name}.dist-info/METADATA" if wheel else prefix + "PKG-INFO"
        metadata = BytesParser().parsebytes(members.get(metadata_name, b""), headersonly=True)
        if metadata.get("Version") != version or metadata.get("Name") != "linker-lerobot":
            problems.append(f"{path.name}: project name or version differs from source")
        if (
            wheel and (metadata_root != dist_name + ".dist-info" or not path.name.startswith(dist_name + "-"))
        ) or (not wheel and (prefix != dist_name + "/" or path.name != dist_name + ".tar.gz")):
            problems.append(f"{path.name}: distribution filename or root differs from project version")
    if (root / ".git").exists():
        tracked = set(
            subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"], text=True).split("\0")
        )
    else:
        tracked = None
    # Reuse the source scanner for generated files, which are not in the index.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from prepare_open_source import excluded_reason, scan_bytes
    finally:
        sys.path.pop(0)
    generated = {"PKG-INFO", "setup.cfg"} | {
        f"src/linker_lerobot.egg-info/{name}"
        for name in (
            "PKG-INFO",
            "SOURCES.txt",
            "dependency_links.txt",
            "entry_points.txt",
            "requires.txt",
            "top_level.txt",
        )
    }
    if wheel:
        generated = {
            f"{metadata_root}/{name}"
            for name in ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD")
        }
    for name, contents in members.items():
        relative = name.removeprefix(prefix)
        source_name = relative
        if wheel:
            if relative.startswith(metadata_root + "/"):
                source_name = relative.removeprefix(metadata_root + "/").removeprefix("licenses/")
                if relative not in generated and source_name not in {"LICENSE", "NOTICE"}:
                    problems.append(f"{path.name}: unexpected wheel metadata member")
                    continue
            elif relative.startswith(data_root + "share/linker_lerobot/provenance/"):
                source_name = relative.removeprefix(data_root + "share/linker_lerobot/")
            else:
                source_name = "src/" + relative
        if excluded_reason(source_name) or source_name.startswith(
            ("third_party/primitive/", "third_party/rokae_description_source/")
        ):
            problems.append(f"{path.name}: withheld source in archive")
            continue
        compiled = source_name.startswith("src/linker_lerobot/web/static/")
        if compiled or relative in generated:
            matches = []
            scan_bytes(relative, contents, matches, [])
            if matches:
                problems.append(f"{path.name}: unreviewed generated content ({matches[0]['category']})")
            if relative in generated:
                continue
        source = root / source_name
        if (
            (not compiled and tracked is not None and source_name not in tracked)
            or source.is_symlink()
            or not source.is_file()
            or source.read_bytes() != contents
        ):
            problems.append(f"{path.name}: unexpected or changed archive member: {relative}")

    # A nested component LICENSE must never satisfy the distribution's root license.
    for notice in ("LICENSE", "NOTICE"):
        if notice != "LICENSE" and not (root / notice).exists():
            continue
        if wheel:
            candidates = [f"{metadata_root}/licenses/{notice}", f"{metadata_root}/{notice}"]
            target = next((name for name in candidates if name in members), candidates[0])
        else:
            target = prefix + notice
        require(target, root / notice)

    required = set(REQUIRED_FILES)
    for tree in RESOURCE_TREES:
        source = root / PACKAGE_ROOT / tree
        if not source.is_dir():
            problems.append(f"{path.name}: missing source resource directory: {PACKAGE_ROOT / tree}")
            continue
        for item in source.rglob("*"):
            if item.is_file() and "__pycache__" not in item.parts:
                required.add(item.relative_to(root / PACKAGE_ROOT).as_posix())
    package_prefix = "linker_lerobot/" if wheel else prefix + "src/linker_lerobot/"
    for relative in sorted(required):
        require(package_prefix + relative, root / PACKAGE_ROOT / relative)
    require(
        package_prefix + "web/static/THIRD_PARTY_NOTICES.txt", root / "web/public/THIRD_PARTY_NOTICES.txt"
    )

    if wheel:
        for source, target in WHEEL_PROVENANCE.items():
            require(data_root + target, root / source)
    else:
        for source in (*SDIST_ROOT_DOCUMENTS, *WHEEL_PROVENANCE):
            require(prefix + source, root / source)
        for directory in (
            "docs",
            "provenance",
            "examples/linker",
            "examples/training",
            "third_party/linker_pico_servo",
        ):
            for source in sorted((root / directory).rglob("*")):
                if source.is_file() and (
                    source.suffix in {".md", ".json", ".py", ".sh"}
                    or directory.startswith("third_party/")
                    or source.name.startswith(("LICENSE", "NOTICE"))
                ):
                    require(prefix + source.relative_to(root).as_posix(), source)
    inventory = root / "provenance/components.json"
    if inventory.is_file():
        components = json.loads(inventory.read_text()).get("components", [])
        for component in components:
            if component["id"] not in {"linker_pico_servo", "rokae_control_msgs", "ar507_assets"}:
                continue
            expected = ("wheel" if wheel else "sdist") in component["distributions"]
            for location in component["paths"]:
                member = prefix + (location.removeprefix("src/") if wheel else location)
                present = any(k == member or k.startswith(member + "/") for k in members)
                if expected != present:
                    problems.append(f"{path.name}: component inventory mismatch: {location}")
    if not any(
        name.startswith(package_prefix + "web/static/assets/") and name.endswith(".js") and data
        for name, data in members.items()
    ):
        problems.append(f"{path.name}: missing compiled frontend JavaScript")
    if not wheel:
        # Check the shipped documentation against shipped files, not just the checkout.
        # read_artifact has already rejected traversal, symlinks and duplicate names.
        with tempfile.TemporaryDirectory(prefix="linker-sdist-docs-") as temporary:
            directory = Path(temporary)
            for name, contents in members.items():
                target = directory / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents)
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("check_docs.py")),
                        "--root",
                        str(directory / prefix),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                if result.returncode:
                    details = (result.stdout + result.stderr).splitlines() or [
                        f"checker exited {result.returncode} without output"
                    ]
                    problems.extend(f"{path.name}: source documentation: {line}" for line in details)
            except (OSError, subprocess.TimeoutExpired) as error:
                problems.append(f"{path.name}: source documentation check failed: {type(error).__name__}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    wheels = sorted(args.dist_dir.glob("*.whl"))
    sources = sorted(args.dist_dir.glob("*.tar.gz"))
    if not wheels or not sources:
        parser.error("Both wheel and sdist are required")
    problems = [
        problem for path in [*wheels, *sources] for problem in check_artifact(path, args.root.resolve())
    ]
    if problems:
        print("\n".join(problems))
        return 1
    print(f"Distribution resources passed: {len(wheels)} wheel(s), {len(sources)} sdist(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
