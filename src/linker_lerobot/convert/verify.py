"""Programmatic wrapper for the ported ``lerobot_dataset_verify`` checks."""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from typing import Any

from linker_lerobot.runtime_resources import offline_operation


@offline_operation
def verify_dataset(
    root: Path | str,
    *,
    tolerance_s: float = 1e-3,
    max_episodes: int = 32,
    skip_videos: bool = False,
    strict_video: bool = False,
    progress=None,
) -> dict[str, Any]:
    from linker_lerobot.data_eng import lerobot_dataset_verify as lv

    args = argparse.Namespace(
        root=str(root),
        repo_id=None,
        revision=None,
        token=None,
        expect_version=None,
        tolerance_s=tolerance_s,
        max_episodes_timestamp=max_episodes,
        skip_videos=skip_videos,
        strict_video=strict_video,
        no_lerobot_smoke=True,
        force_lerobot_smoke=False,
        use_hf_datasets=False,
        download_videos=False,
        progress_callback=progress.update if progress else None,
    )
    ok, errors = lv._run_verify_one(Path(root), args)
    errors = list(errors)
    from linker_lerobot.data.depth import verify_depth

    errors.extend(verify_depth(Path(root)))
    ok = ok and not errors
    info: dict[str, Any] = {}
    with contextlib.suppress(Exception):
        info = lv._verify_meta_layout(Path(root), [])
    return {
        "ok": bool(ok),
        "errors": list(errors),
        "codebase_version": info.get("codebase_version"),
        "total_episodes": info.get("total_episodes"),
        "total_frames": info.get("total_frames"),
        "fps": info.get("fps"),
    }
