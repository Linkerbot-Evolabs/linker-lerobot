#!/usr/bin/env python3
"""Read-only source-install identity audit in the selected isolated Python interpreter.

This does not install packages, modify environments, connect devices or load weights.
Run capture/model audits separately to verify the actual environments being used.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

import tomllib

ROOT = Path(__file__).resolve().parents[1]
PROBE = r"""
import importlib, importlib.abc, importlib.metadata as metadata, json, re, sys
from pathlib import Path
from urllib.parse import urlsplit
profile = sys.argv[1]
blocked = []
forbidden = ("rclpy", "pinocchio", "hand_gesture_primitives", "linker_hand_ros2_sdk",
             "linker_hand_sdk", "linker_hand_api", "rokae", "rokae_control_msgs",
             "linker_lerobot.robots", "linker_lerobot.ros2", "linker_lerobot.hands")
class ModelImportBoundary(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in forbidden):
            blocked.append(fullname)
            raise ImportError("Model import attempted a hardware dependency: " + fullname)
if profile == "model":
    sys.meta_path.insert(0, ModelImportBoundary())
normalize = lambda name: re.sub(r"[-_.]+", "-", name).lower()
distributions = []
for distribution in metadata.distributions():
    if normalize(distribution.metadata.get("Name", "")) not in {"lerobot", "linker-lerobot"}:
        continue
    # PathDistribution identifies the actual metadata directory. Unknown providers
    # remain unverified and cannot qualify for source-build metadata collapsing.
    metadata_path = getattr(distribution, "_path", None)
    item = {"name": distribution.metadata.get("Name", ""), "version": distribution.version,
            "location": str(Path(distribution.locate_file("")).resolve()),
            "metadata_path": str(Path(metadata_path).resolve()) if metadata_path is not None else None,
            "direct_url": None}
    raw = distribution.read_text("direct_url.json")
    if raw is not None:
        try:
            direct = json.loads(raw)
            url = urlsplit(direct.get("url", ""))
            # Only local directory provenance is useful here. Never copy credentials
            # or query strings from a foreign/remote installation into audit logs.
            if url.scheme == "file" and url.netloc in {"", "localhost"} and not url.query and not url.fragment:
                item["direct_url"] = {"url": direct["url"], "dir_info": direct.get("dir_info", {}),
                                      "subdirectory": direct.get("subdirectory", "")}
            else:
                item["direct_url"] = {"url_scheme": url.scheme}
        except (ValueError, AttributeError, TypeError):
            item["direct_url_invalid"] = True
    distributions.append(item)
modules = {}
errors = []
for name in ("lerobot", "linker_lerobot") + (("hand_gesture_primitives",) if profile == "capture" else ()):
    try:
        module = importlib.import_module(name)
        modules[name] = {"file": str(Path(module.__file__).resolve()),
                         "version": getattr(module, "__version__", None)}
    except Exception as exc:
        errors.append(name + ": " + type(exc).__name__ + ": " + str(exc))
if profile == "model":
    for name in ("linker_lerobot.hardware_contract", "lerobot.policies.pi05.configuration_pi05",
                 "lerobot.policies.pi05.modeling_pi05", "lerobot.policies.pi05.capacity"):
        try:
            importlib.import_module(name)
        except Exception as exc:
            errors.append(name + ": " + type(exc).__name__ + ": " + str(exc))
print(json.dumps({"python": sys.executable, "prefix": sys.prefix, "distributions": distributions,
                  "modules": modules, "blocked_hardware_imports": blocked, "errors": errors}))
"""


def source_identity(root: Path, profile: str) -> dict:
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    if project["name"] != "linker-lerobot":
        raise ValueError("Project distribution must be named linker-lerobot")
    result = {"name": project["name"], "version": project["version"], "root": str(root)}
    if profile != "capture":
        return result
    helper = root / "scripts/gesture_dependency.py"
    spec = importlib.util.spec_from_file_location("_public_install_dependency", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = root / "third_party/primitive"
    manifest = module.dependency_manifest(source)
    lock = module.release_lock()
    result["primitive"] = {
        "source": str(source),
        "repository": manifest["upstream"]["repository"],
        "commit": manifest["upstream"]["commit"],
        "source_inventory_sha256": lock["source_inventory_sha256"],
        "gitlink_verified": (root / ".git").exists(),
        "inventory_verified": True,
    }
    if (root / ".git").exists():
        public_url = module.git(root, "config", "-f", ".gitmodules", "--get", "submodule.primitive.url")
        if public_url != module.REPOSITORY:
            raise ValueError("Submodule registration does not use the locked public repository")
    return result


def probe_environment(python: str, profile: str, *, runner=subprocess.run) -> dict:
    environment = dict(os.environ)
    # -I ignores Python search overrides; clear native overlays too for a model audit.
    environment.update(
        PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    for name in ("PYTHONPATH", "PYTHONHOME"):
        environment.pop(name, None)
    if profile == "model":
        for name in (
            "LD_LIBRARY_PATH",
            "LD_PRELOAD",
            "AMENT_PREFIX_PATH",
            "COLCON_PREFIX_PATH",
            "CMAKE_PREFIX_PATH",
        ):
            environment.pop(name, None)
    with tempfile.TemporaryDirectory(prefix="linker-install-probe-") as directory:
        completed = runner(
            [python, "-I", "-c", PROBE, profile],
            cwd=directory,
            env=environment,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    if completed.returncode:
        raise RuntimeError(f"Isolated import probe exited {completed.returncode}: {completed.stderr[-4000:]}")
    try:
        return json.loads(completed.stdout.splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError("Isolated interpreter did not return an installation report") from exc


def installed_distributions(source: dict, probe: dict) -> tuple[list[dict], list[dict]]:
    """Collapse only one proven source-build egg-info alongside its PEP660 install.

    Names/versions alone are insufficient: a foreign checkout or two installed
    dist-info directories remain separate and fail the normal uniqueness check.
    """
    own = [
        item
        for item in probe.get("distributions", [])
        if item["name"].lower().replace("_", "-").replace(".", "-") == "linker-lerobot"
    ]
    root = Path(source["root"]).resolve()
    expected_egg = root / "src/linker_lerobot.egg-info"
    prefix = Path(probe["prefix"]).resolve() if probe.get("prefix") else None

    def matching_editable(item):
        path = item.get("metadata_path")
        direct = item.get("direct_url")
        if not path or prefix is None or not isinstance(direct, dict):
            return False
        path = Path(path).resolve()
        directory = direct.get("dir_info")
        if (
            path.suffix != ".dist-info"
            or not path.is_relative_to(prefix)
            or not isinstance(directory, dict)
            or directory.get("editable") is not True
        ):
            return False
        url = urlsplit(direct.get("url", ""))
        if (
            url.scheme != "file"
            or url.netloc not in {"", "localhost"}
            or url.query
            or url.fragment
            or direct.get("subdirectory")
        ):
            return False
        location = Path(unquote(url.path))
        return location.is_absolute() and location.resolve() == root and item["version"] == source["version"]

    installed = [item for item in own if matching_editable(item)]
    if len(installed) != 1:
        return own, []
    generated = [
        item
        for item in own
        if item.get("metadata_path")
        and Path(item["metadata_path"]).resolve() == expected_egg
        and Path(item["location"]).resolve() == root / "src"
        and item["version"] == source["version"]
    ]
    if len(generated) != 1:
        return own, []
    generated_entry = generated[0]
    return [item for item in own if item is not generated_entry], [
        {
            "metadata_path": generated_entry["metadata_path"],
            "installed_metadata_path": installed[0]["metadata_path"],
            "reason": "matching-source-egg-info-for-verified-editable-install",
        }
    ]


def validate_probe(source: dict, probe: dict, profile: str) -> list[str]:
    errors = list(probe.get("errors", []))
    distributions = probe.get("distributions", [])

    def normalize(name):
        return name.lower().replace("_", "-").replace(".", "-")

    own, _collapsed = installed_distributions(source, probe)
    if len(own) != 1 or own[0]["version"] != source["version"]:
        errors.append("Expected exactly one linker-lerobot distribution with the source project version")
    elif str(own[0].get("metadata_path", "")).endswith(".egg-info"):
        errors.append("Source egg-info alone does not verify an installed editable distribution")
    if any(normalize(item["name"]) == "lerobot" for item in distributions):
        errors.append(
            "Conflicting upstream lerobot distribution is installed; use a clean project environment"
        )
    root = Path(source["root"])
    for name in ("lerobot", "linker_lerobot"):
        module = probe.get("modules", {}).get(name)
        if module is None or not Path(module["file"]).is_relative_to(root / "src" / name):
            errors.append(f"{name} import does not come from this checkout's installed source")
        elif module["version"] != source["version"]:
            errors.append(f"{name} module version differs from project distribution")
    if profile == "capture":
        module = probe.get("modules", {}).get("hand_gesture_primitives")
        expected = root / "third_party/primitive/hand_gesture_primitives"
        if module is None or not Path(module["file"]).is_relative_to(expected):
            errors.append(
                "Gesture runtime imports a different/private source instead of the locked public primitive"
            )
    if probe.get("blocked_hardware_imports"):
        errors.append("Model interfaces attempted to import ROS, IK or hardware SDK code")
    return errors


def audit(root: Path, python: str, profile: str) -> dict:
    report = {"schema": "public_install_v1", "profile": profile, "ok": False, "errors": []}
    try:
        report["source"] = source_identity(root.resolve(), profile)
        report["environment"] = probe_environment(python, profile)
        report["errors"] = validate_probe(report["source"], report["environment"], profile)
        _installed, report["collapsed_source_metadata"] = installed_distributions(
            report["source"], report["environment"]
        )
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        subprocess.SubprocessError,
    ) as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    report["ok"] = not report["errors"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--python", default=sys.executable, help="Interpreter of the environment to inspect")
    parser.add_argument("--profile", choices=("capture", "model", "core"), default="capture")
    args = parser.parse_args(argv)
    report = audit(args.root, args.python, args.profile)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
