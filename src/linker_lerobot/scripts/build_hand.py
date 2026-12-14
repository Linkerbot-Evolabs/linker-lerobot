"""Build the independent O6 driver from an explicit SDK snapshot; never start hardware."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from importlib.resources import files
from pathlib import Path

from linker_lerobot.scripts.build_ros_messages import host_build_environment, link_package, package_sources


def sdk_snapshot(source: Path, workspace: Path) -> Path:
    source = source.expanduser().resolve()
    required = [
        "LICENSE",
        "include/api/LinkerHandApi.h",
        "include/communication/CanBus.h",
        "lib/linux/x86_64/linkerhand_cpp_sdk.so",
        "lib/linux/x86_64/linkerhand_cpp_sdk.so.2",
        "third_party/libcanbus/linux/ubuntu22/libcanbus.so",
        "third_party/libcanbus/include/linux/Hcanbus.h",
    ]
    for name in required:
        if not (source / name).is_file():
            raise ValueError(f"Missing validated x86_64 SDK resource: {source / name}")
    selected = [source / "LICENSE"]
    selected += sorted((source / "include").rglob("*.h"))
    selected += sorted((source / "lib/linux/x86_64").glob("*.so*"))
    selected += [source / required[-2], source / required[-1]]
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    target = workspace / "vendor" / ("linkerhand-" + digest[:16])
    if target.exists():
        for name, expected in hashes.items():
            file = target / name
            if (
                not file.is_file()
                or file.is_symlink()
                or hashlib.sha256(file.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(f"SDK snapshot changed: {file}; not overwritten")
        if not (target / "snapshot.json").is_file():
            raise ValueError(f"SDK snapshot manifest missing: {target}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hand-sdk-", dir=target.parent) as temporary:
        stage = Path(temporary)
        for name in hashes:
            dst = stage / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, dst)  # Dereference, never link back to the old workspace.
        (stage / "snapshot.json").write_text(json.dumps({"sha256": digest, "files": hashes}, indent=2) + "\n")
        stage.rename(target)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=os.environ.get("LINKER_ROS_WORKSPACE", "ros2_ws"))
    parser.add_argument("--hand-source", type=Path)
    args = parser.parse_args(argv)
    if os.environ.get("ROS_DISTRO") != "jazzy":
        parser.error("Activate the ROS Jazzy project environment before building")
    workspace = args.workspace.expanduser().resolve()
    resources = files("linker_lerobot.ros2")
    sources = {
        "hand_force_msg": package_sources("full", args.hand_source)["hand_force_msg"],
        "linker_hand_sdk_vendor": Path(str(resources / "hand_sdk_vendor")),
        "linker_hand_driver": Path(str(resources / "hand_driver")),
    }
    try:
        for source in sources.values():
            if not (source / "package.xml").is_file():
                raise ValueError(f"Missing package source: {source}")
        snapshot = sdk_snapshot(args.sdk_dir, workspace)
        for name, source in sources.items():
            link_package(source, workspace / "src" / name)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    environment = host_build_environment()
    environment["LINKER_HAND_SDK_ROOT"] = str(snapshot)
    command = [
        "/usr/bin/python3.12",
        "-m",
        "colcon",
        "build",
        "--symlink-install",
        "--base-paths",
        *[str(workspace / "src" / name) for name in sources],
        "--packages-select",
        *sources,
        "--cmake-args",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=ON",
        f"-DLH_SDK_DIR={snapshot}",
        "-DPython3_EXECUTABLE=/usr/bin/python3.12",
        "-DCMAKE_C_COMPILER=/usr/bin/cc",
        "-DCMAKE_CXX_COMPILER=/usr/bin/c++",
    ]
    result = subprocess.run(command, cwd=workspace, env=environment, check=False)
    if result.returncode == 0:
        print(f"SDK snapshot: {snapshot}")
        print(f"Built standalone O6 driver. Source {workspace}/install/local_setup.bash; no devices opened.")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
