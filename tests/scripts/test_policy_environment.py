"""The model launcher must never modify or inherit the capture runtime implicitly."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("policy_environment", ROOT / "scripts/policy_environment.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_model_environment_removes_capture_paths(monkeypatch):
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "LD_LIBRARY_PATH",
        "AMENT_PREFIX_PATH",
        "COLCON_PREFIX_PATH",
        "CMAKE_PREFIX_PATH",
        "CONDA_PREFIX",
        "CONDA_PREFIX_1",
        "ROS_DISTRO",
        "LINKER_ROS_WORKSPACE",
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "_LINKER_GENERATED_PROFILE",
    ):
        monkeypatch.setenv(name, "/old/capture")
    monkeypatch.setenv("PATH", "/old/capture/bin:/opt/ros/jazzy/bin")
    monkeypatch.setenv("LINKER_PI05_CONDA_ENV", "model-test")
    env = module.clean_environment()
    assert env["PATH"] == os.defpath
    assert env["PYTHONNOUSERSITE"] == "1"
    assert env["LINKER_PI05_CONDA_ENV"] == "model-test"
    assert not any(value == "/old/capture" for value in env.values())


def test_help_does_not_require_conda_or_install(tmp_path):
    env = dict(os.environ, PATH=str(tmp_path))
    env.pop("CONDA_EXE", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_pi05.py"), "--help"],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0
    assert "setup_pi05_conda.sh" in result.stdout
    assert not (tmp_path / "env").exists()


def test_missing_environment_offline_never_installs(monkeypatch):
    monkeypatch.setattr(module, "conda_executable", lambda: "/conda")
    monkeypatch.setattr(module, "environment_prefix", lambda *args: None)
    monkeypatch.setattr(module.subprocess, "call", lambda *args, **kwargs: pytest.fail("must not execute"))
    with pytest.raises(RuntimeError, match="environment is missing"):
        module.run_model(["prepare", "--offline"])


@pytest.mark.parametrize(
    "marker",
    [
        {"complete": False},
        {"complete": True, "repo": "/another/checkout", "fingerprint": "abc"},
        {"complete": True, "fingerprint": "changed"},
    ],
)
def test_changed_or_partial_environment_is_rejected(tmp_path, monkeypatch, marker):
    marker.setdefault("repo", str(module.ROOT))
    (tmp_path / module.MARKER).write_text(json.dumps(marker))
    monkeypatch.setattr(module, "conda_executable", lambda: "/conda")
    monkeypatch.setattr(module, "environment_prefix", lambda *args: tmp_path)
    monkeypatch.setattr(module, "model_fingerprint", lambda: "abc")
    monkeypatch.setattr(module.subprocess, "call", lambda *args, **kwargs: pytest.fail("must not execute"))
    with pytest.raises(RuntimeError, match="source/lock changed"):
        module.run_model(["benchmark", "--offline"])


def test_existing_unrelated_environment_is_never_modified(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "conda_executable", lambda: "/conda")
    monkeypatch.setattr(module, "environment_prefix", lambda *args: tmp_path)
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: pytest.fail("must not execute"))
    with pytest.raises(RuntimeError, match="unrelated"):
        module.install_model("production")


def test_runtime_uses_conda_and_enforces_offline(tmp_path, monkeypatch):
    (tmp_path / module.MARKER).write_text(
        json.dumps(
            {
                "complete": True,
                "repo": str(module.ROOT),
                "fingerprint": "abc",
            }
        )
    )
    monkeypatch.setattr(module, "conda_executable", lambda: "/conda")
    monkeypatch.setattr(module, "environment_prefix", lambda *args: tmp_path)
    monkeypatch.setattr(module, "model_fingerprint", lambda: "abc")
    calls = []
    monkeypatch.setattr(module.subprocess, "call", lambda argv, **kwargs: calls.append((argv, kwargs)) or 0)
    assert module.run_model(["prepare", "--offline"]) == 0
    argv, kwargs = calls[0]
    assert argv[:3] == ["/conda", "run", "--no-capture-output"]
    assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    assert "install" not in argv


def test_model_and_overlay_hashes_match_their_version_locks():
    for stem in ("pi05-py312-amd64", "policy-tests-py312-amd64"):
        assert module.checked_lock(stem).is_file()


def test_direct_source_lock_requires_the_exact_download(tmp_path):
    spec = importlib.util.spec_from_file_location("lock_artifacts", ROOT / "scripts/lock_python_artifacts.py")
    locks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(locks)
    versions = tmp_path / "versions.lock"
    versions.write_text("example @ https://example.test/immutable.tar.gz\n")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "immutable.tar.gz").write_bytes(b"pinned source")
    rendered = locks.render(versions, artifacts)
    assert "example @ https://example.test/immutable.tar.gz --hash=sha256:" in rendered
    (artifacts / "other-1.0.tar.gz").write_bytes(b"wrong source")
    with pytest.raises(ValueError, match="Unexpected"):
        locks.render(versions, artifacts)


def test_cpu_model_tests_always_clear_ros_gpu_and_network(monkeypatch, tmp_path):
    (tmp_path / module.MARKER).write_text(
        json.dumps(
            {
                "complete": True,
                "repo": str(module.ROOT),
                "fingerprint": "abc",
            }
        )
    )
    monkeypatch.setenv("PYTHONPATH", "/opt/ros/jazzy/lib/python3.12/site-packages")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/ros/jazzy/lib")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(module, "conda_executable", lambda: "/conda")
    monkeypatch.setattr(module, "environment_prefix", lambda *args: tmp_path)
    monkeypatch.setattr(module, "model_fingerprint", lambda: "abc")
    calls = []
    monkeypatch.setattr(module.subprocess, "call", lambda argv, **kw: calls.append((argv, kw)) or 0)
    assert module.run_model_command(["python", "-m", "unittest"], offline=True, cpu_only=True) == 0
    env = calls[0][1]["env"]
    assert "PYTHONPATH" not in env and "LD_LIBRARY_PATH" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"


@pytest.mark.parametrize(
    "current,legacy,explicit,expected",
    [
        (None, None, None, "linker-lerobot-policy"),
        ("current", None, None, "current"),
        (None, "legacy", None, "legacy"),
        ("same", "same", None, "same"),
        ("current", "legacy", "selected", "selected"),
        ("", "legacy", None, "legacy"),
    ],
)
def test_model_environment_name_priority(monkeypatch, current, legacy, explicit, expected):
    for key, value in (("LINKER_POLICY_CONDA_ENV", current), ("LINKER_PI05_CONDA_ENV", legacy)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    assert module.model_environment_name(explicit) == expected


def test_environment_alias_conflict_fails_before_looking_up_conda(monkeypatch):
    monkeypatch.setenv("LINKER_POLICY_CONDA_ENV", "new")
    monkeypatch.setenv("LINKER_PI05_CONDA_ENV", "old")
    monkeypatch.setattr(
        module, "conda_executable", lambda: pytest.fail("must reject before subprocess lookup")
    )
    with pytest.raises(ValueError, match="disagree"):
        module.run_model_command(["python", "-V"])


def test_both_environment_aliases_survive_model_cleanup(monkeypatch):
    monkeypatch.setenv("LINKER_POLICY_CONDA_ENV", "model")
    monkeypatch.setenv("LINKER_PI05_CONDA_ENV", "model")
    monkeypatch.setenv("LINKER_HAND_SDK_ROOT", "/private/sdk")
    monkeypatch.setenv("ROKAE_SDK_ROOT", "/private/arm-sdk")
    monkeypatch.setenv("HAND_GESTURE_POSE_DIR", "/private/poses")
    env = module.clean_environment()
    assert env["LINKER_POLICY_CONDA_ENV"] == env["LINKER_PI05_CONDA_ENV"] == "model"
    assert "LINKER_HAND_SDK_ROOT" not in env
    assert "ROKAE_SDK_ROOT" not in env and "HAND_GESTURE_POSE_DIR" not in env


@pytest.fixture
def software_install(tmp_path, monkeypatch):
    """Exercise the real installer state machine with local files and mocked Conda."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import conda_manifest

    prefix = tmp_path / "model-env"
    prefix.mkdir()
    state = {"created": False, "fail_software": False, "calls": []}
    monkeypatch.setattr(module, "conda_executable", lambda: "/mock/conda")
    monkeypatch.setattr(module, "environment_prefix", lambda *_args: prefix if state["created"] else None)
    monkeypatch.setattr(module, "model_fingerprint", lambda: "verified-software-lock")
    monkeypatch.setattr(module, "checked_lock", lambda _stem: tmp_path / "hashed.lock")
    monkeypatch.setattr(conda_manifest, "specs", lambda _path: [])
    monkeypatch.setattr(conda_manifest, "validate_lock", lambda *_args: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("LINKER_POLICY_CONDA_ENV", "cpu-model")
    monkeypatch.delenv("LINKER_PI05_CONDA_ENV", raising=False)
    monkeypatch.setenv("PYTHONPATH", "/old/ros/python")
    monkeypatch.setenv("ROKAE_SDK_ROOT", "/old/arm-sdk")

    def run(argv, **kwargs):
        state["calls"].append((list(argv), kwargs))
        assert kwargs["check"] is True
        assert "PYTHONPATH" not in kwargs["env"]
        assert "ROKAE_SDK_ROOT" not in kwargs["env"]
        if argv[1] in {"create", "install"}:
            state["created"] = True
        if any(str(item).endswith("scripts/check_public_install.py") for item in argv):
            assert argv[-2:] == ["--profile", "model"]
            assert json.loads((prefix / module.MARKER).read_text())["complete"] is False
            if state["fail_software"]:
                raise subprocess.CalledProcessError(3, argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(module.subprocess, "run", run)
    return prefix, state


def test_cpu_install_certifies_software_without_running_cuda_readiness(software_install):
    prefix, state = software_install
    module.install_model("cpu-model")
    commands = [argv for argv, _kwargs in state["calls"]]
    assert commands[0][1] == "create"
    assert any("--require-hashes" in argv for argv in commands)
    assert any(argv[-3:] == ["-m", "pip", "check"] for argv in commands)
    assert commands[-1][-3:] == [str(ROOT / "scripts/check_public_install.py"), "--profile", "model"]
    assert not any("linker_lerobot.scripts.pi05_inference" in argv for argv in commands)
    marker = json.loads((prefix / module.MARKER).read_text())
    assert marker == {
        "repo": str(ROOT),
        "complete": True,
        "fingerprint": "verified-software-lock",
        "software_verified": True,
        "gpu_verified": False,
    }


@pytest.mark.parametrize("existing", [False, True])
def test_failed_software_audit_never_leaves_a_complete_marker(software_install, existing):
    prefix, state = software_install
    if existing:
        state["created"] = True
        (prefix / module.MARKER).write_text(
            json.dumps(
                {
                    "repo": str(ROOT),
                    "complete": True,
                    "fingerprint": "previous-install",
                    "gpu_verified": True,
                }
            )
        )
    state["fail_software"] = True
    with pytest.raises(subprocess.CalledProcessError):
        module.install_model("cpu-model")
    marker = json.loads((prefix / module.MARKER).read_text())
    assert marker["complete"] is False
    assert not marker.get("software_verified", False)
    assert not marker.get("gpu_verified", False)
    assert state["calls"][0][0][1] == ("install" if existing else "create")


def test_cpu_installed_model_environment_can_run_tiny_regression_without_installing_again(
    software_install, monkeypatch
):
    prefix, state = software_install
    module.install_model("cpu-model")
    installed_commands = len(state["calls"])
    calls = []
    monkeypatch.setattr(module.subprocess, "call", lambda argv, **kw: calls.append((argv, kw)) or 0)
    assert (
        module.run_model_command(
            ["python", "-m", "unittest", "tests.linker.test_pi05_capacity"],
            name="cpu-model",
            offline=True,
            cpu_only=True,
        )
        == 0
    )
    argv, kwargs = calls[0]
    assert argv[:5] == ["/mock/conda", "run", "--no-capture-output", "--name", "cpu-model"]
    assert argv[-1] == "tests.linker.test_pi05_capacity"
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert kwargs["env"]["HF_HUB_OFFLINE"] == kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert len(state["calls"]) == installed_commands
    assert json.loads((prefix / module.MARKER).read_text())["gpu_verified"] is False


def test_explicit_gpu_check_still_invokes_the_original_inference_readiness_command(
    software_install, monkeypatch
):
    _prefix, _state = software_install
    module.install_model("cpu-model")
    calls = []
    monkeypatch.setattr(module.subprocess, "call", lambda argv, **kw: calls.append((argv, kw)) or 1)
    # The strict readiness command's failure is returned unchanged on a CPU host.
    assert module.run_model(["check"]) == 1
    assert calls[0][0][-3:] == ["-m", "linker_lerobot.scripts.pi05_inference", "check"]
    assert not any(str(part).endswith("check_public_install.py") for part in calls[0][0])


@pytest.mark.parametrize(
    "manifest,lock",
    [
        ("environment.yml", "constraints/conda-linux-64.lock"),
        ("environment-pi05.yml", "constraints/pi05-conda-linux-64.lock"),
    ],
)
def test_checked_in_environment_names_and_manifests_match_explicit_locks(manifest, lock):
    """Renaming a manifest changes its hash even when dependency specs stay identical."""
    spec = importlib.util.spec_from_file_location("manifest_identity", ROOT / "scripts/conda_manifest.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    checker.validate_lock(ROOT / manifest, ROOT / lock)


@pytest.mark.parametrize(
    "marker",
    [
        {"repo": "/another-checkout", "complete": True},
        {"complete": True},
        {"repo": None, "complete": False},
        {"repo": "", "complete": True},
        {"repo": ".", "complete": True},
        "invalid-json",
    ],
)
def test_model_install_refuses_foreign_or_unknown_checkout_before_mutating_environment(
    tmp_path, monkeypatch, marker
):
    path = tmp_path / module.MARKER
    original = marker if isinstance(marker, str) else json.dumps(marker)
    path.write_text(original)
    monkeypatch.setattr(module, "conda_executable", lambda: "/conda")
    monkeypatch.setattr(module, "environment_prefix", lambda *_args: tmp_path)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *_a, **_k: pytest.fail("must not call Conda or pip to mutate another checkout"),
    )
    monkeypatch.setattr(
        module.subprocess,
        "call",
        lambda *_a, **_k: pytest.fail("must not launch anything in another checkout"),
    )
    with pytest.raises(RuntimeError, match="another or unknown checkout"):
        module.install_model("existing-model")
    assert path.read_text() == original


def test_model_install_allows_same_checkout_upgrade(software_install):
    prefix, state = software_install
    state["created"] = True
    (prefix / module.MARKER).write_text(
        json.dumps({"repo": str(ROOT), "complete": True, "fingerprint": "old-lock"})
    )
    module.install_model("cpu-model")
    assert state["calls"][0][0][1] == "install"
    marker = json.loads((prefix / module.MARKER).read_text())
    assert marker["complete"] and marker["software_verified"]
    assert marker["repo"] == str(ROOT)
    assert marker["fingerprint"] == "verified-software-lock"
    assert marker["gpu_verified"] is False
