"""Installer ownership and incomplete-install recovery using local mock Conda only."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tests.linker.test_environment_install import ROOT, mock_activation_environment


@pytest.fixture
def installer(tmp_path):
    env = mock_activation_environment(tmp_path)
    base = Path(env["TEST_CONDA_BASE"])
    (base / "bin/python").symlink_to("/usr/bin/python3.12")
    log = tmp_path / "installer-calls.jsonl"
    wrapper = tmp_path / "target-python"
    wrapper.write_text(r"""#!/usr/bin/python3.12
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
phase = "pip" if args[:2] == ["-m", "pip"] else "imports" if args and args[0] == "-c" and "import linker_lerobot" in args[1] else None
if phase:
    marker = json.loads((Path(os.environ["CONDA_PREFIX"]) / "linker-environment.json").read_text())
    assert marker["complete"] is False, marker
    with open(os.environ["TEST_INSTALL_LOG"], "a") as stream:
        stream.write(json.dumps({"phase": phase, "args": args, "marker": marker}) + "\n")
    if os.environ.get("TEST_FAIL_STAGE") == phase:
        raise SystemExit(73 if phase == "pip" else 74)
    raise SystemExit(0)
os.execv("/usr/bin/python3.12", ["/usr/bin/python3.12", *args])
""")
    wrapper.chmod(0o755)
    conda = base / "bin/conda"
    conda.write_text(r"""#!/usr/bin/python3.12
import json, os, shlex, sys
from pathlib import Path
assert not os.environ.get("PYTHONPATH"), "Conda base received an injected Python path"
args = sys.argv[1:]
root = Path(os.environ["TEST_CONDA_ENVS"])
if args[0] == "info":
    print(os.environ["TEST_CONDA_BASE"])
elif args[0] == "env":
    print(json.dumps({"envs": [str(p) for p in root.iterdir() if p.is_dir()]}))
elif args[0] in {"create", "install"}:
    prefix = root / args[args.index("--name") + 1]
    (prefix / "bin").mkdir(parents=True, exist_ok=True)
    target = prefix / "bin/python"
    target.unlink(missing_ok=True)  # Remove the temporary fixture's symlink, never its interpreter target.
    target.write_bytes(Path(os.environ["TEST_TARGET_PYTHON"]).read_bytes())
    target.chmod(0o755)
    with open(os.environ["TEST_INSTALL_LOG"], "a") as stream:
        stream.write(json.dumps({"phase": "conda-" + args[0]}) + "\n")
elif args[:2] == ["shell.bash", "activate"]:
    prefix = root / args[2]
    print("export CONDA_PREFIX=" + shlex.quote(str(prefix)))
    print("export CONDA_DEFAULT_ENV=" + shlex.quote(args[2]) + " CONDA_SHLVL=1")
    print('export PATH="$CONDA_PREFIX/bin:$PATH"')
    print('if [[ ${_LINKER_SKIP_CONDA_HOOK:-0} != 1 && -r "$CONDA_PREFIX/etc/conda/activate.d/linker-paths.sh" ]]; then source "$CONDA_PREFIX/etc/conda/activate.d/linker-paths.sh"; fi')
else:
    raise SystemExit("Unexpected mock Conda command: " + repr(args))
""")
    conda.chmod(0o755)
    (base / "etc/profile.d/conda.sh").write_text(r"""
conda() {
  if [[ "$1" == activate ]]; then
    eval "$(PYTHONPATH= "$TEST_CONDA_BASE/bin/conda" shell.bash activate "$2")"
  else
    "$TEST_CONDA_BASE/bin/conda" "$@"
  fi
}
""")
    env.update(TEST_INSTALL_LOG=str(log), TEST_TARGET_PYTHON=str(wrapper), LINKER_CONDA_ENV="fresh")
    workspace = tmp_path / "capture-workspace"
    (workspace / "install").mkdir(parents=True)
    (workspace / "install/local_setup.bash").write_text("export TEST_OVERLAY_SEEN=1\n")

    def run():
        return subprocess.run(
            [
                "bash",
                str(ROOT / "scripts/setup_conda.sh"),
                "--profile",
                "core",
                "--no-msgs",
                "--workspace",
                str(workspace),
            ],
            env=env,
            capture_output=True,
            text=True,
        )

    return env, run, log, workspace


@pytest.mark.parametrize("kind", ["missing", "foreign", "unknown", "invalid"])
def test_unknown_or_foreign_capture_environment_is_unchanged_before_installer_calls(installer, kind):
    env, run, log, _workspace = installer
    env["LINKER_CONDA_ENV"] = "core"
    prefix = Path(env["TEST_CONDA_ENVS"]) / "core"
    marker = prefix / "linker-environment.json"
    if kind == "missing":
        marker.unlink()
    elif kind == "foreign":
        value = json.loads(marker.read_text())
        value["repo"] = "/another-checkout"
        marker.write_text(json.dumps(value))
    elif kind == "unknown":
        value = json.loads(marker.read_text())
        value.pop("repo")
        marker.write_text(json.dumps(value))
    else:
        marker.write_text("invalid-json")
    before = marker.read_bytes() if marker.exists() else None
    result = run()
    assert result.returncode != 0
    assert "choose a new LINKER_CONDA_ENV" in result.stderr
    assert not log.exists()
    assert (marker.read_bytes() if marker.exists() else None) == before
    assert (prefix / "bin/python").is_symlink()


@pytest.mark.parametrize("failure", ["pip", "imports"])
def test_failed_capture_install_remains_owned_incomplete_and_can_resume(installer, failure):
    env, run, log, workspace = installer
    env["TEST_FAIL_STAGE"] = failure
    first = run()
    assert first.returncode == (73 if failure == "pip" else 74), first.stdout + first.stderr
    prefix = Path(env["TEST_CONDA_ENVS"]) / "fresh"
    marker = prefix / "linker-environment.json"
    assert json.loads(marker.read_text()) == {
        "repo": str(ROOT),
        "profile": "core",
        "workspace": str(workspace),
        "complete": False,
    }
    # Public activation must refuse even if the environment's interpreter exists.
    activation = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-c",
            'before="$PATH"; if source "$ACTIVATE"; then exit 9; fi; [[ "$PATH" == "$before" && ! -v CONDA_PREFIX ]]',
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    assert activation.returncode == 0, activation.stdout + activation.stderr
    assert "installation is incomplete" in activation.stderr
    # A previous installation may already have a project hook. Installer-only
    # Conda activation skips it; normal activation remains blocked until success.
    hook = prefix / "etc/conda/activate.d/linker-paths.sh"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(
        'if [[ ${_LINKER_SKIP_CONDA_HOOK:-0} != 1 ]]; then _LINKER_CONDA_HOOK=1 source "$ACTIVATE"; fi\n'
    )
    env.pop("TEST_FAIL_STAGE")
    resumed = run()
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    config = json.loads(marker.read_text())
    assert config["complete"] is True and config["repo"] == str(ROOT)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [call["phase"] for call in calls if call["phase"].startswith("conda-")] == [
        "conda-create",
        "conda-install",
    ]
    assert all(call["marker"]["complete"] is False for call in calls if "marker" in call)
    assert (prefix / "etc/conda/deactivate.d/linker-paths.sh").is_file()


def test_same_checkout_legacy_marker_without_complete_allows_upgrade(installer):
    env, run, _log, _workspace = installer
    env["LINKER_CONDA_ENV"] = "core"
    marker = Path(env["TEST_CONDA_ENVS"]) / "core/linker-environment.json"
    assert "complete" not in json.loads(marker.read_text())
    result = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(marker.read_text())["complete"] is True
