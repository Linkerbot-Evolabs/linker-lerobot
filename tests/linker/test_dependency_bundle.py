"""Offline deployment retains the local runtime fixes without requiring SSH."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/gesture_dependency.py"


def test_bundle_is_reproducible_and_restores_patched_sources(tmp_path):
    import hashlib

    first, second = tmp_path / "first.tar.gz", tmp_path / "second.tar.gz"
    for archive in [first, second]:
        subprocess.run(
            [sys.executable, str(SCRIPT), "pack", "--archive", str(archive)], check=True, capture_output=True
        )
    assert hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    restored = tmp_path / "restored"
    subprocess.run(
        [sys.executable, str(SCRIPT), "unpack", "--archive", str(first), "--source", str(restored)],
        check=True,
        capture_output=True,
    )
    path = Path("hand_gesture_primitives/hand_gesture_primitives/primitive_base.py")
    assert (restored / path).read_bytes() == (ROOT / "third_party/primitive" / path).read_bytes()
    assert not (restored / ".git").exists()
    first.write_bytes(first.read_bytes()[:-5])
    corrupted = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "unpack",
            "--archive",
            str(first),
            "--source",
            str(tmp_path / "corrupted"),
        ],
        capture_output=True,
        text=True,
    )
    assert corrupted.returncode != 0 and "checksum mismatch" in corrupted.stderr
