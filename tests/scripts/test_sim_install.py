"""Exercise profile selection without installing system packages or starting ROS."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def plan(*args):
    return subprocess.run(
        ["bash", "scripts/install.sh", "--dry-run", *args],
        cwd=ROOT,
        env={"PATH": os.defpath},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("profile", ["full", "core"])
def test_hardware_install_does_not_add_mujoco(profile):
    result = plan("--profile", profile, "--no-msgs")
    assert result.returncode == 0, result.stderr
    assert f"--profile {profile} --no-msgs" in result.stdout
    assert "sim-station" not in result.stdout


def test_sim_install_variants():
    sim = plan("--profile", "sim")
    both = plan("--profile", "full", "--with-sim")
    add = plan("--with-sim")
    for result in (sim, both, add):
        assert result.returncode == 0, result.stderr
        assert "ROS 2 Jazzy" in result.stdout
        assert "sim-station-py312-amd64.lock" in result.stdout
        assert "npm --prefix web run build" in result.stdout
    assert "linker-lerobot-sim" in sim.stdout and "--no-hardware-cameras" in sim.stdout
    assert "--profile full" in both.stdout and "--no-hardware-cameras" not in both.stdout
    assert "setup_conda.sh" not in add.stdout
    assert plan("--profile", "sim", "--no-msgs").returncode != 0
    assert plan("--profile", "core", "--with-sim").returncode != 0


@pytest.mark.parametrize("owned", [False, True])
def test_incremental_install_only_extends_owned_environment(tmp_path, owned):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(ROOT / "scripts/install.sh", scripts)
    prefix = tmp_path / "linker-lerobot"
    prefix.mkdir()
    binary = tmp_path / "bin"
    binary.mkdir()
    (binary / "python").symlink_to(sys.executable)
    conda = binary / "conda"
    conda.write_text(
        "#!/bin/bash\n"
        'if [[ "$1" == info ]]; then echo "$PWD"; else echo \'{"envs":["linker-lerobot"]}\'; fi\n'
    )
    conda.chmod(0o755)
    (scripts / "activate_linker.sh").write_text(
        "touch activate-called\n"
        'python() { echo "python $*" >> steps; }\n'
        'npm() { echo "npm $*" >> steps; }\n'
    )
    repo = tmp_path if owned else tmp_path / "another-checkout"
    (prefix / "linker-environment.json").write_text(
        json.dumps({"complete": True, "profile": "full", "repo": str(repo)})
    )
    result = subprocess.run(
        ["bash", "scripts/install.sh", "--with-sim"],
        cwd=tmp_path,
        env={"PATH": f"{binary}:{os.defpath}"},
        capture_output=True,
        text=True,
    )
    if not owned:
        assert result.returncode != 0 and "full environment" in result.stderr
        assert not (tmp_path / "activate-called").exists()
        return
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "steps").read_text().splitlines() == [
        "python -m pip install --no-deps -r constraints/sim-station-py312-amd64.lock",
        "npm --prefix web ci",
        "npm --prefix web run build",
        "python scripts/check_sim_station.py",
    ]


def test_station_requires_ros_even_for_simulation(tmp_path):
    result = subprocess.run(
        ["bash", "scripts/sim_workbench.sh", "doctor"],
        cwd=ROOT,
        env={"PATH": os.defpath, "LINKER_SIM_VENV": sys.prefix, "ROS_SETUP": str(tmp_path / "missing")},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "ROS 2 Jazzy" in result.stderr
