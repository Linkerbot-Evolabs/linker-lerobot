"""Public source identity and actual interpreter-origin audit boundaries."""

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("public_install", ROOT / "scripts/check_public_install.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def valid_probe(root):
    return {
        "python": "/isolated/bin/python",
        "prefix": "/isolated",
        "distributions": [{"name": "linker-lerobot", "version": "0.1.0", "location": "/isolated"}],
        "modules": {
            "lerobot": {"file": str(root / "src/lerobot/__init__.py"), "version": "0.1.0"},
            "linker_lerobot": {"file": str(root / "src/linker_lerobot/__init__.py"), "version": "0.1.0"},
            "hand_gesture_primitives": {
                "file": str(
                    root / "third_party/primitive/hand_gesture_primitives/hand_gesture_primitives/__init__.py"
                ),
                "version": None,
            },
        },
        "blocked_hardware_imports": [],
        "errors": [],
    }


def test_source_package_name_extras_versions_and_compatibility_entrypoints():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["name"] == "linker-lerobot"
    assert project["version"] == "0.3.0"
    for requirements in project["optional-dependencies"].values():
        assert not any(item.startswith("lerobot[") for item in requirements)
    for old, current in (
        ("linker-policy-session", "linker-lerobot-policy-session"),
        ("linker-pico-bridge", "linker-lerobot-pico-bridge"),
        ("linker-decxin-cameras", "linker-lerobot-decxin-cameras"),
        ("linker-prepare-native-capture", "linker-lerobot-prepare-native-capture"),
    ):
        assert project["scripts"][old] == project["scripts"][current]
    assert project["scripts"]["linker-lerobot-pose"].endswith("initial_pose:main")
    assert project["scripts"]["linker-lerobot-initial-pose"].endswith("right_initial_pose:main")
    for name in ("lerobot", "linker_lerobot"):
        assert (ROOT / "src" / name / "__init__.py").is_file()


@pytest.mark.parametrize(
    "mutation,error",
    [
        ("conflicting_distribution", "Conflicting upstream"),
        ("duplicate_distribution", "exactly one"),
        ("project_origin", "this checkout"),
        ("gesture_origin", "different/private"),
        ("version", "module version"),
        ("hardware_import", "hardware SDK"),
    ],
)
def test_audit_rejects_wrong_environment_even_when_modules_import(tmp_path, mutation, error):
    probe = valid_probe(tmp_path)
    if mutation == "conflicting_distribution":
        probe["distributions"].append({"name": "lerobot", "version": "0.4.2"})
    elif mutation == "duplicate_distribution":
        probe["distributions"].append(copy.deepcopy(probe["distributions"][0]))
    elif mutation == "project_origin":
        probe["modules"]["lerobot"]["file"] = "/other/src/lerobot/__init__.py"
    elif mutation == "gesture_origin":
        probe["modules"]["hand_gesture_primitives"]["file"] = "/private/hand_gesture_primitives/__init__.py"
    elif mutation == "version":
        probe["modules"]["lerobot"]["version"] = "0.4.2"
    else:
        probe["blocked_hardware_imports"] = ["rclpy"]
    failures = audit.validate_probe({"root": str(tmp_path), "version": "0.1.0"}, probe, "capture")
    assert any(error in failure for failure in failures)


def test_probe_is_isolated_without_injecting_the_expected_source(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/private/source")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/private/ros")
    calls = []
    report = valid_probe(tmp_path)

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps(report), stderr="")

    assert audit.probe_environment("/selected/python", "model", runner=run) == report
    argv, kwargs = calls[0]
    assert argv[:3] == ["/selected/python", "-I", "-c"]
    assert "sys.path.insert" not in argv[3]
    assert kwargs["cwd"] != str(ROOT)
    assert "PYTHONPATH" not in kwargs["env"] and "LD_LIBRARY_PATH" not in kwargs["env"]
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert kwargs["env"]["HF_HUB_OFFLINE"] == kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"


def test_failed_probe_cannot_report_success():
    def run(*_args, **_kwargs):
        return SimpleNamespace(returncode=7, stdout="", stderr="import failed")

    with pytest.raises(RuntimeError, match="exited 7"):
        audit.probe_environment(sys.executable, "model", runner=run)


@pytest.fixture
def source(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/gesture_dependency.py").write_text(
        (ROOT / "scripts/gesture_dependency.py").read_text()
    )
    (tmp_path / "pyproject.toml").write_text('[project]\nname="linker-lerobot"\nversion="0.1.0"\n')
    package = tmp_path / "third_party/primitive/hand_gesture_primitives"
    package.mkdir(parents=True)
    sample = package / "sample.py"
    sample.write_text("# public fixture\n")
    relative = "hand_gesture_primitives/sample.py"
    inventory = {relative: hashlib.sha256(sample.read_bytes()).hexdigest()}
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (tmp_path / "constraints").mkdir()
    lock = {
        "format": 1,
        "upstream": {"repository": "https://github.com/linker-bot/primitive.git", "commit": "a" * 40},
        "source_inventory_sha256": digest,
    }
    (tmp_path / "constraints/hand-gesture-release.json").write_text(json.dumps(lock))
    (tmp_path / ".gitmodules").write_text(
        '[submodule "primitive"]\npath = third_party/primitive\nurl = https://github.com/linker-bot/primitive.git\n'
    )
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{'a' * 40},third_party/primitive",
        ],
        check=True,
    )
    return tmp_path


def test_public_gitlink_lock_and_inventory_all_agree(source):
    report = audit.source_identity(source, "capture")
    assert report["primitive"]["gitlink_verified"] and report["primitive"]["inventory_verified"]


@pytest.mark.parametrize("mutation", ["hash", "gitlink", "url"])
def test_public_source_tampering_cannot_be_certified(source, mutation):
    if mutation == "hash":
        (source / "third_party/primitive/hand_gesture_primitives/sample.py").write_text("changed\n")
    elif mutation == "gitlink":
        subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "update-index",
                "--cacheinfo",
                f"160000,{'b' * 40},third_party/primitive",
            ],
            check=True,
        )
    else:
        (source / ".gitmodules").write_text(
            '[submodule "primitive"]\npath = third_party/primitive\nurl = ssh://private.test/primitive\n'
        )
    with pytest.raises(ValueError):
        audit.source_identity(source, "capture")


def editable_probe(root):
    probe = valid_probe(root)
    installed = probe["distributions"][0]
    installed.update(
        location="/isolated/lib/python3.12/site-packages",
        metadata_path="/isolated/lib/python3.12/site-packages/linker_lerobot-0.1.0.dist-info",
        direct_url={"url": root.as_uri(), "dir_info": {"editable": True}},
    )
    probe["distributions"].append(
        {
            "name": "linker-lerobot",
            "version": "0.1.0",
            "location": str(root / "src"),
            "metadata_path": str(root / "src/linker_lerobot.egg-info"),
            "direct_url": None,
        }
    )
    return probe


def test_verified_editable_install_and_same_source_build_metadata_are_one_install(tmp_path):
    root = tmp_path / "source with spaces"
    source = {"root": str(root), "version": "0.1.0"}
    probe = editable_probe(root)
    before = copy.deepcopy(probe)
    assert audit.validate_probe(source, probe, "core") == []
    installed, collapsed = audit.installed_distributions(source, probe)
    assert len(installed) == len(collapsed) == 1
    assert collapsed[0]["metadata_path"] == str(root / "src/linker_lerobot.egg-info")
    assert collapsed[0]["installed_metadata_path"] == probe["distributions"][0]["metadata_path"]
    assert probe == before  # retain both observations in the evidence report


@pytest.mark.parametrize(
    "mutation",
    [
        "foreign_egg_root",
        "old_egg_version",
        "foreign_editable_root",
        "not_editable",
        "missing_direct_url",
        "multiple_installed_metadata",
        "old_installed_version",
        "foreign_environment",
        "additional_foreign_metadata",
        "source_only",
        "subdirectory",
    ],
)
def test_source_metadata_collapsing_never_hides_a_conflicting_install(tmp_path, mutation):
    source = {"root": str(tmp_path), "version": "0.1.0"}
    probe = editable_probe(tmp_path)
    installed, generated = probe["distributions"]
    if mutation == "foreign_egg_root":
        generated["location"] = "/another-checkout/src"
        generated["metadata_path"] = "/another-checkout/src/linker_lerobot.egg-info"
    elif mutation == "old_egg_version":
        generated["version"] = "0.0.9"
    elif mutation == "foreign_editable_root":
        installed["direct_url"]["url"] = "file:///another-checkout"
    elif mutation == "not_editable":
        installed["direct_url"]["dir_info"]["editable"] = False
    elif mutation == "missing_direct_url":
        installed["direct_url"] = None
    elif mutation == "multiple_installed_metadata":
        other = copy.deepcopy(installed)
        other["metadata_path"] = "/isolated/other-site/linker_lerobot-0.1.0.dist-info"
        probe["distributions"].append(other)
    elif mutation == "old_installed_version":
        installed["version"] = "0.0.9"
    elif mutation == "foreign_environment":
        installed["metadata_path"] = (
            "/another-env/lib/python3.12/site-packages/linker_lerobot-0.1.0.dist-info"
        )
    elif mutation == "additional_foreign_metadata":
        other = copy.deepcopy(generated)
        other["metadata_path"] = "/another-checkout/src/linker_lerobot.egg-info"
        other["location"] = "/another-checkout/src"
        probe["distributions"].append(other)
    elif mutation == "source_only":
        probe["distributions"] = [generated]
    else:
        installed["direct_url"]["subdirectory"] = "different-project"
    assert audit.validate_probe(source, probe, "core")
