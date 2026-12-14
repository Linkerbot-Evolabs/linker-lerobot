#!/usr/bin/env python3
"""Install explicit Conda model environments and optional capture test dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ENV = "linker-lerobot-policy"
MARKER = "linker-policy-environment.json"


def model_environment_name(explicit=None):
    """CLI wins; contradictory compatibility aliases must never silently select an environment."""
    if explicit:
        return explicit
    current = os.environ.get("LINKER_POLICY_CONDA_ENV")
    legacy = os.environ.get("LINKER_PI05_CONDA_ENV")
    if current and legacy and current != legacy:
        raise ValueError("LINKER_POLICY_CONDA_ENV and LINKER_PI05_CONDA_ENV disagree; use --env")
    return current or legacy or DEFAULT_MODEL_ENV


def clean_environment():
    """A model subprocess must not inherit capture/ROS native libraries or Python paths."""
    removed = {
        "PYTHONPATH",
        "PYTHONHOME",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "AMENT_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
        "CMAKE_PREFIX_PATH",
        "PKG_CONFIG_PATH",
        "CPATH",
        "LIBRARY_PATH",
        "CPLUS_INCLUDE_PATH",
        "ROS_DISTRO",
        "ROS_VERSION",
        "ROS_PYTHON_VERSION",
        "RMW_IMPLEMENTATION",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "FASTDDS_DEFAULT_PROFILES_FILE",
        "CYCLONEDDS_URI",
        "VIRTUAL_ENV",
        "ROKAE_SDK_ROOT",
    }
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in removed
        and not key.startswith(("CONDA_", "_CONDA", "_CE_", "_LINKER_", "HAND_GESTURE_"))
        and (not key.startswith("LINKER_") or key in {"LINKER_POLICY_CONDA_ENV", "LINKER_PI05_CONDA_ENV"})
    }
    env.update(PATH=os.defpath, PYTHONNOUSERSITE="1")
    return env


def conda_executable():
    executable = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not executable or not Path(executable).is_file():
        raise RuntimeError("Conda not found. Initialize Conda before running this command.")
    return str(Path(executable).resolve())


def environment_prefix(conda, name, env):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Conda environment name must contain only letters, digits, '_' and '-'")
    result = subprocess.check_output([conda, "env", "list", "--json"], env=env, text=True)
    return next((Path(p) for p in json.loads(result)["envs"] if Path(p).name == name), None)


def checked_lock(stem):
    versions = ROOT / "constraints" / f"{stem}.lock"
    hashed = ROOT / "constraints" / f"{stem}.hashed.lock"
    expected = "# versions-sha256: " + hashlib.sha256(versions.read_bytes()).hexdigest()
    if not hashed.is_file() or expected not in hashed.read_text().splitlines():
        raise RuntimeError(f"Missing/stale artifact hashes for {versions.name}; regenerate before installing")
    return hashed


def model_fingerprint():
    names = (
        "environment-pi05.yml",
        "constraints/pi05-conda-linux-64.lock",
        "constraints/pi05-py312-amd64.lock",
        "constraints/pi05-py312-amd64.hashed.lock",
        "pyproject.toml",
    )
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode() + b"\0" + (ROOT / name).read_bytes())
    return digest.hexdigest()


def install_model(name):
    conda = conda_executable()
    env = clean_environment()
    prefix = environment_prefix(conda, name, env)
    if prefix and not (prefix / MARKER).is_file():
        raise RuntimeError(f"Refusing to change an unrelated existing environment: {name}")
    if prefix and (prefix / "linker-environment.json").exists():
        raise RuntimeError("Choose a separate model environment, not a capture environment")
    if prefix:
        try:
            previous = json.loads((prefix / MARKER).read_text())
            owner = previous.get("repo") if isinstance(previous, dict) else None
            owned = (
                isinstance(owner, str)
                and bool(owner.strip())
                and Path(owner).is_absolute()
                and Path(owner).resolve() == ROOT.resolve()
            )
        except (OSError, ValueError, TypeError):
            owned = False
        if not owned:
            raise RuntimeError(
                "Model environment belongs to another or unknown checkout; choose a new environment name. "
                "The existing environment was not changed."
            )
    from conda_manifest import specs, validate_lock

    manifest = ROOT / "environment-pi05.yml"
    conda_lock = ROOT / "constraints/pi05-conda-linux-64.lock"
    specs(manifest)
    validate_lock(manifest, conda_lock)
    hashed = checked_lock("pi05-py312-amd64")
    subprocess.run(
        [
            conda,
            "install" if prefix else "create",
            "--yes",
            "--name",
            name,
            "--override-channels",
            "--channel",
            "conda-forge",
            "--strict-channel-priority",
            "--file",
            str(conda_lock),
        ],
        env=env,
        check=True,
    )
    prefix = environment_prefix(conda, name, env)
    assert prefix is not None
    # A failed installation is resumable, but never usable until every check passes.
    marker = prefix / MARKER
    marker.write_text(json.dumps({"repo": str(ROOT), "complete": False}) + "\n")
    command = [conda, "run", "--no-capture-output", "--name", name, "python", "-m", "pip"]
    subprocess.run(
        [*command, "install", "--no-deps", "--no-build-isolation", "--require-hashes", "-r", str(hashed)],
        env=env,
        check=True,
    )
    subprocess.run(
        [*command, "install", "--no-deps", "--no-build-isolation", "--editable", str(ROOT)],
        env=env,
        check=True,
    )
    subprocess.run([*command, "check"], env=env, check=True)
    subprocess.run(
        [
            conda,
            "run",
            "--no-capture-output",
            "--name",
            name,
            "python",
            str(ROOT / "scripts/check_public_install.py"),
            "--profile",
            "model",
        ],
        env=env,
        check=True,
    )
    marker.write_text(
        json.dumps(
            {
                "repo": str(ROOT),
                "complete": True,
                "fingerprint": model_fingerprint(),
                "software_verified": True,
                "gpu_verified": False,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Model Conda environment ready: {name}; no model weights downloaded. "
        "GPU readiness is checked separately by run_pi05.py check."
    )


def run_model_command(arguments, *, name=None, offline=False, cpu_only=False):
    name = model_environment_name(name)
    conda = conda_executable()
    env = clean_environment()
    prefix = environment_prefix(conda, name, env)
    instruction = f"Run bash scripts/setup_pi05_conda.sh --env {name} first."
    if prefix is None or not (prefix / MARKER).is_file():
        raise RuntimeError(f"Model Conda environment is missing. {instruction}")
    marker = json.loads((prefix / MARKER).read_text())
    if (
        not marker.get("complete")
        or marker.get("repo") != str(ROOT)
        or marker.get("fingerprint") != model_fingerprint()
    ):
        raise RuntimeError(
            f"Model environment source/lock changed or installation is incomplete. {instruction}"
        )
    env["HF_HUB_CACHE"] = str(ROOT / ".cache/pi05/huggingface")
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.call(
        [
            conda,
            "run",
            "--no-capture-output",
            "--name",
            name,
            *arguments,
        ],
        env=env,
    )


def run_model(arguments):
    return run_model_command(
        ["python", "-m", "linker_lerobot.scripts.pi05_inference", *arguments],
        offline="--offline" in arguments,
    )


def install_test_dependencies():
    prefix = Path(sys.prefix)
    if not (prefix / "conda-meta").is_dir() or not (prefix / "linker-environment.json").is_file():
        raise RuntimeError("Activate the selected capture Conda environment first")
    manifest = json.loads((prefix / "linker-environment.json").read_text())
    if Path(manifest["repo"]).resolve() != ROOT:
        raise RuntimeError(
            "Capture environment belongs to another checkout; activate this checkout's environment"
        )
    # Install the resolved add-on closure without changing the capture stack.
    lock = checked_lock("policy-tests-py312-amd64")
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    from importlib.metadata import distribution, version

    from packaging.utils import canonicalize_name

    base = {}
    for line in (ROOT / "constraints/ros2-jazzy-py312-amd64.lock").read_text().splitlines():
        if line and not line.startswith("#"):
            package, expected = line.split("==", 1)
            base[package] = expected
            if version(package) != expected:
                raise RuntimeError(f"Capture lock mismatch before optional install: {package}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-build-isolation",
            "--require-hashes",
            "-r",
            str(lock),
        ],
        env=env,
        check=True,
    )
    for package, expected in base.items():
        if version(package) != expected:
            raise RuntimeError(f"Optional installation changed capture dependency {package}")
    # Validate declared add-on requirements without rejecting the established rerun/NumPy ABI exception.
    from packaging.requirements import Requirement

    additions = (ROOT / "constraints/policy-tests-py312-amd64.lock").read_text().splitlines()
    for line in additions:
        if not line or line.startswith("#"):
            continue
        package = Requirement(line).name
        for item in distribution(package).requires or []:
            requirement = Requirement(item)
            if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                continue
            if version(requirement.name) not in requirement.specifier:
                raise RuntimeError(
                    f"Unsatisfied optional dependency: {canonicalize_name(package)} requires {item}"
                )
    print("Policy test dependencies installed; capture lock versions unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    model = commands.add_parser("install")
    model.add_argument("--env", default=None)
    commands.add_parser("test-deps")
    tests = commands.add_parser("test", help="Run CPU model regressions without inherited ROS paths")
    tests.add_argument("--env", default=None)
    args = parser.parse_args()
    if args.command == "install":
        install_model(model_environment_name(args.env))
    elif args.command == "test":
        sys.exit(
            run_model_command(
                [
                    "python",
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    str(ROOT / "tests/linker"),
                    "-p",
                    "test_pi05*.py",
                    "-v",
                ],
                name=args.env,
                offline=True,
                cpu_only=True,
            )
        )
    else:
        install_test_dependencies()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
