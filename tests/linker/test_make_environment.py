"""Execute Make recipes against isolated command stubs, never real hardware or package managers."""

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def make_tree(tmp_path):
    shutil.copy2(ROOT / "Makefile", tmp_path / "Makefile")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "bin").mkdir()
    (tmp_path / "scripts/activate_linker.sh").write_text(
        'export LINKER_PROFILE="${LINKER_PROFILE:-core}"\n'
        'export LINKER_ROS_WORKSPACE="${LINKER_ROS_WORKSPACE:-/tmp/custom workspace}"\n'
        'printf "activate %s %s\\n" "$LINKER_CONDA_ENV" "$LINKER_PROFILE" >> "$COMMAND_LOG"\n'
    )
    stub = '#!/usr/bin/env bash\nprintf "%s" "$(basename "$0")" >> "$COMMAND_LOG"\nfor argument in "$@"; do printf " <%s>" "$argument" >> "$COMMAND_LOG"; done\nprintf "\\n" >> "$COMMAND_LOG"\n'
    for filename in (
        "scripts/setup_conda.sh",
        "scripts/setup_ros2_msgs.sh",
        "bin/python",
        "bin/npm",
        "bin/linker-lerobot-check",
    ):
        path = tmp_path / filename
        path.write_text(stub)
        path.chmod(0o755)
    environment = dict(os.environ)
    for name in list(environment):
        if name.startswith(("LINKER_", "CONDA_", "_LINKER_")):
            environment.pop(name)
    environment.update(
        LINKER_CONDA_ENV="custom-core",
        PATH=f"{tmp_path / 'bin'}:/usr/bin:/bin",
        COMMAND_LOG=str(tmp_path / "commands.log"),
    )
    return environment


def test_make_uses_selected_environment_and_persisted_core_profile(tmp_path):
    env = make_tree(tmp_path)
    subprocess.run(
        ["make", "conda-check", "ros-build", "web-build", "test-core"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    log = (tmp_path / "commands.log").read_text()
    assert "activate custom-core core" in log
    assert "activate linker-lerobot" not in log
    assert "linker-lerobot-check <--strict> <--profile> <core> <--ros>" in log
    assert "setup_ros2_msgs.sh <--profile> <core> <--workspace> </tmp/custom workspace>" in log
    assert "python <-m> <pytest> <-p> <pytest_timeout>" in log


def test_make_explicit_environment_profile_override_wins(tmp_path):
    env = make_tree(tmp_path)
    subprocess.run(
        ["make", "conda-check", "ros-build", "CONDA_ENV=explicit-full", "PROFILE=full"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
    )
    log = (tmp_path / "commands.log").read_text()
    assert log.count("activate explicit-full full") == 2
    assert "<--profile> <full>" in log


def test_make_install_does_not_force_full_profile(tmp_path):
    env = make_tree(tmp_path)
    subprocess.run(["make", "conda-setup"], cwd=tmp_path, env=env, check=True, capture_output=True)
    assert (tmp_path / "commands.log").read_text() == "setup_conda.sh\n"


def test_upstream_e2e_uses_job_specific_output_path(tmp_path):
    env = make_tree(tmp_path)
    result = subprocess.run(
        ["make", "-n", "test-end-to-end", "E2E_OUTPUT_DIR=/tmp/job-training"],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "tests/outputs/" not in result.stdout
    assert "--output_dir=/tmp/job-training/act/" in result.stdout
    assert (
        "--config_path=/tmp/job-training/act/checkpoints/000002/pretrained_model/train_config.json"
        in result.stdout
    )
