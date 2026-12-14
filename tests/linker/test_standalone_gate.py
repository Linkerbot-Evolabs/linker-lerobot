"""Regression tests for the independence gate, using isolated source trees."""

import base64
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "standalone_gate", Path(__file__).resolve().parents[2] / "scripts/check_standalone.py"
)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def _decode(value: str) -> str:
    return base64.b64decode(value).decode()


# The public test source keeps the internal identifiers opaque; the checker only
# stores their SHA-256 fingerprints.
LEGACY_PORTED = _decode("bHViYW5fcG9ydGVk")
LEGACY_FRAMEWORK = _decode("bHViYW5fZnJhbWV3b3Jr")
LEGACY_CONTROL = _decode("bHViYW5fY29udHJvbF9tc2dz")
LEGACY_WBC = _decode("bGlua2VyYm90X2V2b193YmNfdGVsZW9w")
LEGACY_ARCHIVE = _decode("bHViYW4taW50ZWdyYXRpb24=")


def _write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_gate_rejects_actual_legacy_import_and_executor(tmp_path):
    _write(
        tmp_path,
        "src/linker_lerobot/example.py",
        f"from {LEGACY_PORTED}.recording import Recorder\n",
    )
    _write(tmp_path, ".github/workflows/example.yml", "jobs:\n  test:\n    container: obsolete\n")
    problems = gate.check(tmp_path)
    assert any("legacy runtime import" in item for item in problems)
    assert any("native runner" in item for item in problems)


def test_gate_allows_provenance_and_relative_imports(tmp_path):
    _write(
        tmp_path,
        "src/linker_lerobot/example.py",
        f"# Ported from {LEGACY_PORTED}.\nfrom . import pico\n",
    )
    _write(tmp_path, f"docs/archive/{LEGACY_ARCHIVE}/old.md", "docker exec old-container python\n")
    _write(tmp_path, "docs/provenance/source.md", f"Historical {LEGACY_PORTED} source record\n")
    assert gate.check(tmp_path) == []


@pytest.mark.parametrize("document", ["README.md", "docs/tutorials/01-setup-and-deploy.md"])
def test_gate_rejects_missing_documentation_target(tmp_path, document):
    _write(tmp_path, document, "[Install](missing.md)\n")
    assert gate.check(tmp_path) == [f"{document}:1: missing link target: missing.md"]


def test_gate_accepts_existing_archived_relative_link(tmp_path):
    _write(tmp_path, "docs/linker_lerobot/install.md", "Install\n")
    _write(
        tmp_path,
        f"docs/archive/{LEGACY_ARCHIVE}/old.md",
        "[Current](../../linker_lerobot/install.md)\n",
    )
    assert gate.check(tmp_path) == []


@pytest.mark.parametrize(
    "path,text",
    [
        (
            "third_party/linker_pico_servo/CMakeLists.txt",
            f"find_package({LEGACY_CONTROL} REQUIRED)\n",
        ),
        ("third_party/linker_pico_servo/package.xml", f"<depend>{LEGACY_WBC}</depend>\n"),
        ("src/linker_lerobot/pico/bad.py", f"import {LEGACY_FRAMEWORK}\n"),
        (
            "third_party/linker_pico_servo/CMakeLists.txt",
            f"add_subdirectory(/home/example/{LEGACY_FRAMEWORK}/src/arm)\n",
        ),
    ],
)
def test_gate_rejects_internal_framework_dependencies(tmp_path, path, text):
    _write(tmp_path, path, text)
    assert gate.check(tmp_path)
