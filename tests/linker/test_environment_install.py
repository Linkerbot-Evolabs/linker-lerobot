"""Regression checks for first-install configuration and shell environment isolation."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_sim_station_loads_ros_in_clean_shell(tmp_path):
    setup = tmp_path / "setup.bash"
    # Jazzy setup hooks read optional variables under the caller's shell options.
    setup.write_text('echo "loaded station ROS$AMENT_TRACE_SETUP_FILES"\n')
    result = subprocess.run(
        [str(ROOT / "scripts/sim_workbench.sh"), "station", "--help"],
        env={"HOME": str(tmp_path), "PATH": os.defpath, "ROS_SETUP": str(setup), "LINKER_SIM_VENV": sys.prefix},
        check=True,
        capture_output=True,
        text=True,
    )
    assert "loaded station ROS" in result.stdout
    assert "--data-root" in result.stdout


def load_helper(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_conda_lock_matches_single_manifest_and_rejects_drift(tmp_path):
    helper = load_helper("conda_manifest")
    manifest = ROOT / "environment.yml"
    lock = ROOT / "constraints/conda-linux-64.lock"
    helper.validate_lock(manifest, lock)
    changed = tmp_path / "environment.yml"
    changed.write_text(manifest.read_text().replace("nodejs=22", "nodejs=24"))
    with pytest.raises(ValueError, match="stale"):
        helper.validate_lock(changed, lock)
    invalid = tmp_path / "invalid.yml"
    invalid.write_text(manifest.read_text().replace("conda-forge", "defaults"))
    with pytest.raises(ValueError, match="channels"):
        helper.specs(invalid)


def test_pip_lock_excludes_conda_and_local_packages_and_has_closed_metadata():
    """Catch accidental re-introduction of the formerly unpinned install tail."""
    lines = (ROOT / "constraints/ros2-jazzy-py312-amd64.lock").read_text().splitlines()
    packages = {}
    for line in lines:
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==")
        assert version and not any(char in version for char in "*<>")
        packages[name.lower().replace("_", "-")] = version
    assert (
        not {"cmake", "pip", "packaging", "setuptools", "wheel", "hand-gesture-primitives", "lerobot"}
        & packages.keys()
    )
    assert {"pyyaml", "pillow", "lark", "pyserial", "markupsafe", "zipp", "pytest-timeout"} <= packages.keys()


def test_hand_adapter_preserves_source_and_removes_only_pypi_pin(tmp_path):
    helper = load_helper("prepare_hand_editable")
    source = tmp_path / "source"
    source.mkdir()
    setup = 'from setuptools import setup\nsetup(name="hand_gesture_primitives", install_requires=["numpy", "pin", "scipy"], packages=["hand_gesture_primitives"])\n'
    (source / "setup.py").write_text(setup)
    (source / "setup.cfg").write_text("[develop]\nscript_dir=$base/lib/hand_gesture_primitives\n")
    package = source / "hand_gesture_primitives"
    package.mkdir()
    (package / "__init__.py").write_text("LOCAL_CHANGE = True\n")
    adapter = helper.prepare(source, tmp_path / "adapter")
    assert (source / "setup.py").read_text() == setup
    assert "script_dir" in (source / "setup.cfg").read_text()
    assert not (adapter / "setup.cfg").exists()
    assert "'pin'" not in (adapter / "setup.py").read_text()
    assert (adapter / "hand_gesture_primitives").resolve() == package
    assert helper.prepare(source, adapter) == adapter


@pytest.mark.parametrize("layout", ["checkout", "sdist"])
def test_hand_adapter_wheel_includes_release_models_without_changing_source(tmp_path, layout):
    helper = load_helper("prepare_hand_editable")
    source = tmp_path / "release" / "hand_gesture_primitives"
    source.mkdir(parents=True)
    package = source / "hand_gesture_primitives"
    package.mkdir()
    (package / "__init__.py").write_text("")
    model_root = (source.parent if layout == "checkout" else source) / "data" / "urdf"
    model = model_root / "o6" / "right" / "linkerhand_o6_right.urdf"
    model.parent.mkdir(parents=True)
    model.write_text('<robot name="o6"/>')
    mesh = model.parent / "meshes" / "palm.stl"
    mesh.parent.mkdir()
    mesh.write_bytes(b"fixture mesh")
    setup = """from pathlib import Path
from setuptools import setup
root = Path(__file__).parent / "data" / "urdf"
if not root.is_dir():
    root = Path(__file__).parent.parent / "data" / "urdf"
files = list(root.rglob("*"))
assert not any(path.is_symlink() for path in files)
setup(name="hand_gesture_primitives", version="0.2.2",
      packages=["hand_gesture_primitives"], install_requires=["numpy"],
      data_files=[("share/hand_gesture_primitives/urdf/" + str(path.relative_to(root).parent),
                   [str(path.relative_to(Path(__file__).parent))])
                  for path in files if path.is_file()])
"""
    (source / "setup.py").write_text(setup)
    adapter = helper.prepare(source, tmp_path / "adapter")
    assert helper.prepare(source, adapter) == adapter
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(tmp_path / "wheels"),
            str(adapter),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    with ZipFile(next((tmp_path / "wheels").glob("*.whl"))) as wheel:
        for suffix, expected in (
            ("urdf/o6/right/linkerhand_o6_right.urdf", model.read_bytes()),
            ("urdf/o6/right/meshes/palm.stl", mesh.read_bytes()),
        ):
            filename = next(name for name in wheel.namelist() if name.endswith(suffix))
            assert wheel.read(filename) == expected
    assert (source / "setup.py").read_text() == setup
    assert not model.is_symlink() and not mesh.is_symlink()


def mock_activation_environment(tmp_path, ros_distro="jazzy"):
    base = tmp_path / "base"
    (base / "etc/profile.d").mkdir(parents=True)
    (base / "bin").mkdir()
    environments = tmp_path / "envs"
    for name in ("linker-lerobot", "core", "full"):
        prefix = environments / name
        (prefix / "bin").mkdir(parents=True)
        (prefix / "bin/python").symlink_to("/usr/bin/python3.12")
        profile = "core" if name == "core" else "full"
        workspace = tmp_path / f"{name}-ws"
        (workspace / "install").mkdir(parents=True)
        (workspace / "install/local_setup.bash").write_text(
            f'export PYTHONPATH="{workspace}/python:${{PYTHONPATH:-}}"\nexport PATH="{workspace}/bin:$PATH"\n'
        )
        (prefix / "linker-environment.json").write_text(
            json.dumps({"repo": str(ROOT), "profile": profile, "workspace": str(workspace)})
        )
    conda = base / "bin/conda"
    conda.write_text("""#!/bin/bash
# Conda base must not inherit the project's native Python 3.12 packages.
[[ -z "${PYTHONPATH:-}" ]] || { echo "polluted Conda base" >&2; exit 41; }
case "$1" in
  info) printf '%s\\n' "$TEST_CONDA_BASE" ;;
  shell.bash)
    target="$TEST_CONDA_ENVS/$3"
    [[ -d "$target" ]] || { echo "environment not found" >&2; exit 42; }
    printf '[[ ${_LINKER_ENV_SAVED:-0} != 1 ]] || source "$TEST_DEACTIVATE"\\n'
    printf 'PATH="${PATH#${CONDA_PREFIX:-/missing}/bin:}"\\n'
    printf 'export CONDA_PREFIX=%q CONDA_DEFAULT_ENV=%q CONDA_SHLVL=1\\n' "$target" "$3"
    printf 'export PATH="$CONDA_PREFIX/bin:$PATH"\\n'
    printf '[[ ! -r "$CONDA_PREFIX/etc/conda/activate.d/linker-paths.sh" ]] || source "$CONDA_PREFIX/etc/conda/activate.d/linker-paths.sh"\\n'
    ;;
esac
""")
    conda.chmod(0o755)
    (base / "etc/profile.d/conda.sh").write_text("""
conda() {
  case "$1" in
    activate)
      eval "$(PYTHONPATH= "$TEST_CONDA_BASE/bin/conda" shell.bash activate "$2")"
      ;;
    install)
      # Conda install (including a dry-run targeting base) reactivates the current
      # environment and re-exports PATH computed before deactivate.d runs.
      local computed_path="$PATH"
      source "$CONDA_PREFIX/etc/conda/deactivate.d/linker-paths.sh"
      export PATH="$computed_path"
      source "$CONDA_PREFIX/etc/conda/activate.d/linker-paths.sh"
      ;;
    deactivate)
      source "$TEST_DEACTIVATE"
      export PATH="${PATH#${CONDA_PREFIX:-/missing}/bin:}"
      unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL
      ;;
    *) "$TEST_CONDA_BASE/bin/conda" "$@" ;;
  esac
}
""")
    ros = tmp_path / "ros.bash"
    ros.write_text(f"""export ROS_DISTRO={ros_distro}
export ROS_VERSION=2
export PYTHONPATH="/mock/ros/python${{PYTHONPATH:+:$PYTHONPATH}}"
export LD_LIBRARY_PATH="/mock/ros/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
export AMENT_PREFIX_PATH=/mock/ros
export PATH="/mock/ros/bin:$PATH"
""")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("LINKER_", "_LINKER_", "CONDA_", "_CONDA_"))
    }
    env.update(
        PATH=f"{base}/bin:/usr/bin:/bin",
        TEST_CONDA_BASE=str(base),
        TEST_CONDA_ENVS=str(environments),
        ROS_SETUP=str(ros),
        TEST_DEACTIVATE=str(ROOT / "scripts/conda_deactivate_linker.sh"),
        ACTIVATE=str(ROOT / "scripts/activate_linker.sh"),
    )
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "LD_LIBRARY_PATH",
        "AMENT_PREFIX_PATH",
        "ROS_DISTRO",
        "ROS_VERSION",
    ):
        env.pop(name, None)
    return env


@pytest.mark.parametrize("flags", ["", "set -euo pipefail"])
def test_activation_preserves_shell_flags_and_restores_paths(tmp_path, flags):
    env = mock_activation_environment(tmp_path)
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            f"""
{flags}
before_flags="$-"; before_path="$PATH"
source "$ACTIVATE"
[[ "$-" == "$before_flags" ]] || exit 20
first_pythonpath="$PYTHONPATH"; first_path="$PATH"
source "$ACTIVATE"
[[ "$-" == "$before_flags" ]] || exit 21
[[ "$PYTHONPATH" == "$first_pythonpath" && "$PATH" == "$first_path" ]] || exit 22
conda deactivate
[[ "$PATH" == "$before_path" ]] || exit 23
[[ ! -v PYTHONPATH && ! -v LD_LIBRARY_PATH && ! -v AMENT_PREFIX_PATH && ! -v ROS_DISTRO ]] || exit 24
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_activation_rejects_wrong_ros_and_restores_flags(tmp_path):
    env = mock_activation_environment(tmp_path, "humble")
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            """
set -u
before="$-"; before_path="$PATH"
if source "$ACTIVATE"; then exit 20; fi
[[ "$-" == "$before" ]] || exit 21
[[ "$PATH" == "$before_path" && ! -v ROS_DISTRO && ! -v PYTHONPATH ]] || exit 22
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "requires ROS Jazzy" in result.stderr


@pytest.mark.parametrize("flags", ["", "set -euo pipefail"])
def test_activation_reloads_target_config_without_retaining_generated_overrides(tmp_path, flags):
    env = mock_activation_environment(tmp_path)
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            f"""
{flags}
export LINKER_CONDA_ENV=core
source "$ACTIVATE"
[[ "$LINKER_PROFILE" == core && "$LINKER_ROS_WORKSPACE" == */core-ws ]] || exit 20
export LINKER_CONDA_ENV=full
source "$ACTIVATE"
[[ "$LINKER_PROFILE" == full && "$LINKER_ROS_WORKSPACE" == */full-ws ]] || exit 21
[[ "$PYTHONPATH" != *core-ws* && "$PATH" != *core-ws* ]] || exit 22
# Reinstalling an environment changes its config while the shell is still active.
python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); c=json.loads(p.read_text()); c.update(profile="core", workspace=c["workspace"].replace("full-ws", "core-ws")); p.write_text(json.dumps(c))' "$CONDA_PREFIX/linker-environment.json"
source "$ACTIVATE"
[[ "$LINKER_PROFILE" == core && "$LINKER_ROS_WORKSPACE" == */core-ws ]] || exit 23
[[ "$PYTHONPATH" != *full-ws* && "$PATH" != *full-ws* ]] || exit 24
export LINKER_CONDA_ENV=core
source "$ACTIVATE"
[[ "$LINKER_PROFILE" == core && "$LINKER_ROS_WORKSPACE" == */core-ws ]] || exit 25
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_activation_keeps_explicit_config_overrides_and_allows_clearing_them(tmp_path):
    env = mock_activation_environment(tmp_path)
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            """
set -euo pipefail
export LINKER_PROFILE=core LINKER_ROS_WORKSPACE=/user/overlay LINKER_CONDA_ENV=full
source "$ACTIVATE"
source "$ACTIVATE"
[[ "$LINKER_PROFILE" == core && "$LINKER_ROS_WORKSPACE" == /user/overlay ]] || exit 20
export LINKER_CONDA_ENV=core
export LINKER_ROS_WORKSPACE=/changed/overlay
source "$ACTIVATE"
[[ "$LINKER_PROFILE" == core && "$LINKER_ROS_WORKSPACE" == /changed/overlay ]] || exit 21
conda deactivate
[[ "$LINKER_PROFILE" == core && "$LINKER_ROS_WORKSPACE" == /changed/overlay ]] || exit 22
source "$ACTIVATE"
unset LINKER_PROFILE LINKER_ROS_WORKSPACE
export LINKER_CONDA_ENV=full
source "$ACTIVATE"
[[ "$LINKER_PROFILE" == full && "$LINKER_ROS_WORKSPACE" == */full-ws ]] || exit 23
conda deactivate
[[ ! -v LINKER_PROFILE && ! -v LINKER_ROS_WORKSPACE ]] || exit 24
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_activation_recovers_old_injected_pythonpath_before_running_conda(tmp_path):
    env = mock_activation_environment(tmp_path)
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            """
set -euo pipefail
export LINKER_CONDA_ENV=core
source "$ACTIVATE"
# Simulate the previous activator's bookkeeping and global injection.
unset _LINKER_GENERATED_PROFILE _LINKER_GENERATED_ROS_WORKSPACE _LINKER_ADDED_PATH_VALUE
unset _LINKER_OVERRIDE_PROFILE _LINKER_OVERRIDE_PROFILE_SET
unset _LINKER_OVERRIDE_ROS_WORKSPACE _LINKER_OVERRIDE_ROS_WORKSPACE_SET
export PYTHONPATH="$CONDA_PREFIX/lib/python3.12/site-packages:$PYTHONPATH"
export LINKER_CONDA_ENV=full
source "$ACTIVATE"
[[ "$LINKER_PROFILE" == full && "$LINKER_ROS_WORKSPACE" == */full-ws ]] || exit 20
[[ "$PYTHONPATH" != *"/envs/"* ]] || exit 21
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("failure", ["missing", "config", "ros", "overlay"])
def test_failed_activation_restores_existing_interpreter_environment_and_bookkeeping(tmp_path, failure):
    env = mock_activation_environment(tmp_path)
    env["TEST_FAILURE"] = failure
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            """
set -euo pipefail
export LINKER_CONDA_ENV=core
source "$ACTIVATE"
export LINKER_CONDA_ENV=full
case "$TEST_FAILURE" in
  missing) export LINKER_CONDA_ENV=missing ;;
  config) printf '{' > "$TEST_CONDA_ENVS/full/linker-environment.json" ;;
  ros) printf 'export ROS_DISTRO=humble\n' > "$ROS_SETUP" ;;
  overlay) printf 'export PATH="/broken:$PATH"\nexport BROKEN_SETUP=1\nreturn 1\n' > "$TEST_CONDA_ENVS/../full-ws/install/local_setup.bash" ;;
esac
PS1="caller prompt> "
before_flags="$-"
before_env="$(export -p)"
before_saved="$(declare -p _LINKER_ADDED_PATH _LINKER_GENERATED_PROFILE _LINKER_OVERRIDE_PROFILE _LINKER_VALUE_PYTHONPATH)"
if source "$ACTIVATE"; then exit 20; fi
[[ "$before_flags" == "$-" && "$PS1" == "caller prompt> " ]] || exit 21
[[ "$before_env" == "$(export -p)" ]] || exit 22
[[ "$before_saved" == "$(declare -p _LINKER_ADDED_PATH _LINKER_GENERATED_PROFILE _LINKER_OVERRIDE_PROFILE _LINKER_VALUE_PYTHONPATH)" ]] || exit 23
conda deactivate
[[ ! -v PYTHONPATH && ! -v CONDA_PREFIX ]] || exit 24
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_child_shell_reloads_config_and_removes_parent_overlay(tmp_path):
    env = mock_activation_environment(tmp_path)
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            """
set -euo pipefail
export LINKER_CONDA_ENV=core
source "$ACTIVATE"
LINKER_CONDA_ENV=full bash --noprofile --norc -c '
  set -euo pipefail
  source "$ACTIVATE"
  [[ "$LINKER_PROFILE" == full && "$LINKER_ROS_WORKSPACE" == */full-ws ]] || exit 20
  [[ "$PYTHONPATH" != *core-ws* && "$PATH" != *core-ws* ]] || exit 21
  [[ "$PYTHONPATH" != *"/mock/ros/python"*"/mock/ros/python"* ]] || exit 22
  conda deactivate
  [[ ! -v PYTHONPATH && ! -v LINKER_PROFILE && ! -v LINKER_ROS_WORKSPACE ]] || exit 23
'
[[ "$LINKER_PROFILE" == core ]] || exit 24
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("target", "inherited", "override", "arguments", "expected_profile", "expected_workspace"),
    [
        ("core", False, False, [], "core", "core-ws"),
        ("full", True, False, [], "full", "full-ws"),
        ("full", True, True, [], "core", "/user/overlay"),
        ("core", False, False, ["--profile", "full", "--workspace", "/cli/overlay"], "full", "/cli/overlay"),
        ("new", False, False, [], "core", "ros2_ws"),
        ("new", False, False, ["--profile", "full"], "full", "ros2_ws"),
    ],
)
def test_installer_uses_target_saved_config_before_changing_environment(
    tmp_path, target, inherited, override, arguments, expected_profile, expected_workspace
):
    env = mock_activation_environment(tmp_path)
    base = Path(env["TEST_CONDA_BASE"])
    (base / "bin/python").symlink_to("/usr/bin/python3.12")
    profile = base / "etc/profile.d/conda.sh"
    profile.write_text('conda() { "$TEST_CONDA_BASE/bin/conda" "$@"; }\n')
    conda = base / "bin/conda"
    conda.write_text(
        conda.read_text().replace(
            'case "$1" in',
            """case "$1" in
  env) printf '{"envs":["%s/core","%s/full"]}\\n' "$TEST_CONDA_ENVS" "$TEST_CONDA_ENVS"; exit 0 ;;
  install|create) echo 'intentional stop before installation' >&2; exit 89 ;;
""",
        )
    )
    env["LINKER_CONDA_ENV"] = target
    # Recover from the original activation's Python injection before invoking base.
    env["PYTHONPATH"] = "/old/environment/lib/python3.12/site-packages"
    if inherited:
        env.update(
            LINKER_PROFILE="core",
            LINKER_ROS_WORKSPACE="/parent/overlay",
            _LINKER_GENERATED_PROFILE="core",
            _LINKER_GENERATED_ROS_WORKSPACE="/parent/overlay",
        )
    if override:
        env.update(_LINKER_OVERRIDE_PROFILE="core", _LINKER_OVERRIDE_ROS_WORKSPACE="/user/overlay")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/setup_conda.sh"), "--no-msgs", *arguments],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 89, result.stdout + result.stderr
    assert f"environment: {target}; profile: {expected_profile}; workspace: " in result.stdout
    assert result.stdout.strip().endswith(expected_workspace)


@pytest.mark.parametrize("flags", ["", "set -euo pipefail"])
def test_conda_install_reactivation_restores_project_config_paths_and_shell_flags(tmp_path, flags):
    env = mock_activation_environment(tmp_path)
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            f"""
{flags}
before_path="$PATH"; before_flags="$-"
export LINKER_CONDA_ENV=core
source "$ACTIVATE"
core_pythonpath="$PYTHONPATH"; core_path="$PATH"
# The operation targets another environment, but Conda reactivates this one.
conda install --dry-run --offline --name base --json libmamba
conda install --dry-run --offline --name base --json libmamba
[[ "$LINKER_PROFILE" == core && "$LINKER_ROS_WORKSPACE" == */core-ws ]] || exit 20
[[ "$PYTHONPATH" == "$core_pythonpath" && "$PATH" == "$core_path" ]] || exit 21
[[ "$-" == "$before_flags" ]] || exit 22
LINKER_CONDA_ENV=full bash --noprofile --norc -c '
  source "$ACTIVATE"
  conda install --dry-run --offline --name base --json libmamba
  [[ "$LINKER_PROFILE" == full && "$LINKER_ROS_WORKSPACE" == */full-ws ]] || exit 23
'
[[ "$LINKER_PROFILE" == core && "$PYTHONPATH" == "$core_pythonpath" && "$PATH" == "$core_path" ]] || exit 24
# Both environments now have paired hooks; direct Conda switching also works.
conda activate full
[[ "$LINKER_PROFILE" == full && "$LINKER_ROS_WORKSPACE" == */full-ws ]] || exit 25
[[ "$PYTHONPATH" != *core-ws* && "$PATH" != *core-ws* ]] || exit 26
conda deactivate
[[ "$PATH" == "$before_path" && ! -v LINKER_PROFILE && ! -v LINKER_ROS_WORKSPACE && ! -v PYTHONPATH ]] || exit 27
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("legacy", [False, True])
def test_explicit_profile_equal_to_generated_value_can_override_target_environment(tmp_path, legacy):
    env = mock_activation_environment(tmp_path)
    env["TEST_LEGACY"] = "1" if legacy else "0"
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            """
set -euo pipefail
export LINKER_CONDA_ENV=core
source "$ACTIVATE"
if [[ "$TEST_LEGACY" == 1 ]]; then
  unset _LINKER_GENERATED_PROFILE _LINKER_GENERATED_ROS_WORKSPACE
fi
# A Make PROFILE=core assignment can equal the parent's generated value. Its
# explicit override markers disambiguate that from simply inheriting core.
LINKER_CONDA_ENV=full LINKER_PROFILE=core _LINKER_OVERRIDE_PROFILE_SET=1 _LINKER_OVERRIDE_PROFILE=core bash --noprofile --norc -c '
  set -euo pipefail
  source "$ACTIVATE"
  [[ "$CONDA_DEFAULT_ENV" == full && "$LINKER_PROFILE" == core ]] || exit 20
  [[ "$LINKER_ROS_WORKSPACE" == */full-ws ]] || exit 21
'
""",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_adapter_relocation_does_not_corrupt_ownership_marker(tmp_path):
    helper = load_helper("prepare_hand_editable")
    first, second = tmp_path / "first", tmp_path / "second"
    for source in (first, second):
        source.mkdir()
        (source / "setup.py").write_text(
            'from setuptools import setup\nsetup(install_requires=["numpy", "pin"])'
        )
        (source / "hand_gesture_primitives").mkdir()
    adapter = helper.prepare(first, tmp_path / "adapter")
    before = (adapter / ".linker-hand-adapter").read_text()
    with pytest.raises(FileExistsError, match="another checkout"):
        helper.prepare(second, adapter)
    assert (adapter / ".linker-hand-adapter").read_text() == before
    assert (adapter / "hand_gesture_primitives").resolve() == first / "hand_gesture_primitives"
