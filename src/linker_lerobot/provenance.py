"""Software identity bound to installed source, independent of the caller's directory."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from lerobot.__version__ import UPSTREAM_COMMIT, UPSTREAM_VERSION, __version__

SOURCE_ROOT = Path(__file__).resolve().parents[2]


def _git_identity(root: Path) -> tuple[str | None, bool | None]:
    # Environment overrides must not redirect a source identity query to another
    # checkout or index. Do not change the process environment used by the caller.
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"}
    }

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *arguments],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        ).stdout.strip()

    try:
        # An extracted source tree can itself live inside an unrelated repository.
        # Git's normal upward discovery must not attribute that enclosing commit.
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root.resolve():
            return None, None
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=normal"))
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        # Git is optional for source archives and installed distribution artifacts.
        return None, None


def software_provenance() -> dict[str, str | bool | None]:
    """Return backward-compatible episode software fields and source dirty state."""
    commit, dirty = None, None
    if (SOURCE_ROOT / "pyproject.toml").is_file() and (
        SOURCE_ROOT / "src/linker_lerobot/provenance.py"
    ).resolve() == Path(__file__).resolve():
        commit, dirty = _git_identity(SOURCE_ROOT)
    return {
        "linker-lerobot": __version__,
        "lerobot_upstream": UPSTREAM_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "git_commit": commit,
        "git_dirty": dirty,
    }
