#!/usr/bin/env python3
"""Apply a narrow, offline startup guard to the vendor ROS SDK (no hardware IO)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
import stat
import tempfile
from pathlib import Path

VERSION_READ = "        self.embedded_version = self.api.get_embedded_version()\n"
VERSION_GUARD = """        # linker startup guard: never initialize motion without a hardware reply.
        if self.embedded_version is None or len(self.embedded_version) == 0:
            raise ConnectionError(
                f"No hardware version response from {self.hand_type} {self.hand_joint} on {self.can}. "
                "Check hand power, CAN wiring, bitrate and hand side/ID. "
                "Startup stopped before speed, torque and pose commands."
            )
"""
INTERRUPT = "    except KeyboardInterrupt:\n"
CONNECTION_ERROR = """    except ConnectionError as exc:
        print(f"SDK startup failed: {exc}", file=sys.stderr)
        return 1
"""


def patch_source(source: str) -> str:
    """Fail on unknown/partial layouts; preserve all vendor code outside the guard."""
    ast.parse(source)
    if VERSION_GUARD in source and CONNECTION_ERROR in source:
        return source
    if "linker startup guard:" in source or CONNECTION_ERROR in source:
        raise ValueError("SDK has a partial/modified startup guard; review the existing patch first")
    if source.count(VERSION_READ) != 1 or source.count(INTERRUPT) != 1:
        raise ValueError("Unsupported SDK source layout; no changes made")
    tree = ast.parse(source)
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LinkerHand"), None)
    init = (
        next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_init_hand"), None)
        if cls
        else None
    )
    main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    init_text = ast.get_source_segment(source, init) if init else ""
    main_text = ast.get_source_segment(source, main) if main else ""
    if VERSION_READ.strip() not in init_text or INTERRUPT.strip() not in main_text:
        raise ValueError("SDK startup methods do not match the supported layout")
    read_at = init_text.index(VERSION_READ.strip())
    for command in ("self.api.set_speed(", "self.api.set_torque(", "self.api.finger_move("):
        if command not in init_text or init_text.index(command) < read_at:
            raise ValueError("SDK initialization order differs; refusing an unsafe partial patch")
    updated = source.replace(VERSION_READ, VERSION_READ + VERSION_GUARD).replace(
        INTERRUPT, CONNECTION_ERROR + INTERRUPT
    )
    ast.parse(updated)
    return updated


def apply_patch(path: Path) -> Path | None:
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    source = raw.decode("utf-8")
    updated = patch_source(source)
    if updated == source:
        return None
    backup = path.with_name(f"{path.name}.linker-backup-{hashlib.sha256(raw).hexdigest()[:12]}")
    if backup.exists():
        if backup.read_bytes() != raw:
            raise ValueError(f"Backup content mismatch; refusing to overwrite {backup}")
    else:
        with backup.open("xb") as stream:
            stream.write(raw)
    mode = stat.S_IMODE(path.stat().st_mode)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".linker-guard-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(updated.encode("utf-8"))
    try:
        temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return backup


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_ws = Path(os.environ.get("O6_SDK_WS", str(Path.home() / "linker_hand_ros2_sdk")))
    parser.add_argument("--source-dir", type=Path, default=default_ws / "src/linkerhand-ros2-sdk")
    args = parser.parse_args(argv)
    target = args.source_dir.expanduser() / "linker_hand_ros2_sdk/linker_hand_ros2_sdk/linker_hand.py"
    try:
        backup = apply_patch(target)
    except (OSError, ValueError, SyntaxError) as exc:
        parser.exit(1, f"[o6-sdk] Patch failed: {exc}\n")
    print(f"[o6-sdk] Startup guard {'applied' if backup else 'already present'}: {target}")
    if backup:
        print(f"[o6-sdk] Original backup: {backup}")
    print("[o6-sdk] No driver was started. Rebuild non-symlink installs before the next launch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
