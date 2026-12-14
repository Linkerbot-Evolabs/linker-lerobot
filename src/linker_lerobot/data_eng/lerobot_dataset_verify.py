#!/usr/bin/env python3
"""
Load and verify LeRobot-format datasets produced by data_convert_lerobot.py.

Automatically detects:
  - ``meta/info.json`` → ``codebase_version`` (PEP 440 / ``v2.1``, ``v3.0``, …)
  - On-disk layout: converter v2.1 JSONL/per-episode files vs v3.0 chunked parquet

Uses Hugging Face interfaces:
  - huggingface_hub.snapshot_download / HfApi for Hub datasets
  - lerobot.datasets.utils (load_info, load_stats, load_tasks, …)
  - PyArrow for parquet (default); optional Hugging Face ``datasets`` via flag
  - ``LeRobotDataset`` smoke test: off by default; use ``--force-lerobot-smoke`` to run it
    (some hosts have NumPy/SciPy ABI mismatches through Hugging Face ``datasets``)

The converter's v2.1 branch rematerializes v3.0 output into:
  - ``meta/episodes.jsonl``, ``meta/tasks.jsonl``, ``meta/episodes_stats.jsonl``
  - ``data/chunk-XXX/episode_XXXXXX.parquet``
  - ``videos/chunk-XXX/{video_key}/episode_XXXXXX.mp4``

The v3.0 branch keeps LeRobot's native chunked layout:
  - ``data/chunk-XXX/file_XXX.parquet``
  - ``videos/{video_key}/chunk-XXX/file_XXX.mp4``
  - ``meta/episodes/chunk-XXX/file_XXX.parquet``, ``meta/stats.json``, ``meta/tasks.parquet``
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import packaging.version

from linker_lerobot.runtime_resources import inherited_fds, offline_operation

try:
    from huggingface_hub import HfApi, snapshot_download
except ImportError as exc:
    raise SystemExit(
        f"Missing huggingface_hub. Install: pip install huggingface_hub\nOriginal: {exc}"
    ) from exc

try:
    import pyarrow as pa
    import pyarrow.dataset as pds
    import pyarrow.parquet as pq
except ImportError as exc:
    raise SystemExit(f"Missing pyarrow. Install: pip install pyarrow\nOriginal: {exc}") from exc

try:
    from lerobot.datasets.backward_compatibility import BackwardCompatibilityError
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import (
        EPISODES_DIR,
        INFO_PATH,
        LEGACY_EPISODES_PATH,
        LEGACY_EPISODES_STATS_PATH,
        STATS_PATH,
        get_hf_features_from_features,
        load_episodes,
        load_info,
        load_nested_dataset,
        load_stats,
        load_tasks,
    )
except ImportError as exc:
    raise SystemExit(
        "Cannot import the LeRobot dataset API. From the repository root, run:\n"
        "  bash scripts/install.sh --profile core\n"
        "  source scripts/activate_linker.sh\n"
        f"Original error: {exc}"
    ) from exc

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetProfile:
    """Derived from meta/info.json + filesystem (no user flags)."""

    raw_codebase_version: str
    semver: packaging.version.Version
    tag_is_v21: bool
    tag_is_v30: bool
    tag_is_v3_family: bool
    has_chunk_episodes: bool
    has_chunk_data: bool
    has_legacy_episodes_jsonl: bool

    @property
    def disk_layout_v3_chunked(self) -> bool:
        return self.has_chunk_episodes and self.has_chunk_data

    def summary_line(self) -> str:
        tag = (
            "v2.1"
            if self.tag_is_v21
            else ("v3.0" if self.tag_is_v30 else f"v{self.semver.major}.{self.semver.minor}")
        )
        layout = (
            "chunk_parquet(v3_disk)"
            if self.disk_layout_v3_chunked
            else (
                "v2.1_jsonl_per_episode"
                if self.has_legacy_episodes_jsonl and not self.has_chunk_episodes
                else "mixed/other"
            )
        )
        return f"codebase_tag≈{tag} semver={self.raw_codebase_version!r} disk={layout}"


def parse_codebase_semver(info: dict[str, Any]) -> packaging.version.Version:
    raw = str(info.get("codebase_version", "0.0.0")).strip()
    if not raw:
        return packaging.version.parse("0.0.0")
    if raw[0].lower() == "v":
        raw = raw[1:]
    try:
        return packaging.version.parse(raw)
    except packaging.version.InvalidVersion:
        logger.warning("Unparseable codebase_version %r; using 0.0.0", info.get("codebase_version"))
        return packaging.version.parse("0.0.0")


def build_dataset_profile(root: Path, info: dict[str, Any]) -> DatasetProfile:
    semver = parse_codebase_semver(info)
    major, minor = semver.major, semver.minor
    ep_dir = root / EPISODES_DIR
    has_chunk_episodes = ep_dir.is_dir() and bool(list(ep_dir.glob("*/*.parquet")))
    data_dir = root / "data"
    has_chunk_data = data_dir.is_dir() and bool(list(data_dir.glob("chunk-*/*.parquet")))
    has_legacy = (root / LEGACY_EPISODES_PATH).is_file()
    return DatasetProfile(
        raw_codebase_version=str(info.get("codebase_version", "")),
        semver=semver,
        tag_is_v21=(major == 2 and minor == 1),
        tag_is_v30=(major == 3 and minor == 0),
        tag_is_v3_family=(major >= 3),
        has_chunk_episodes=has_chunk_episodes,
        has_chunk_data=has_chunk_data,
        has_legacy_episodes_jsonl=has_legacy,
    )


def _log_profile_advisories(profile: DatasetProfile) -> None:
    logger.info("Profile: %s", profile.summary_line())
    if profile.tag_is_v21 and not profile.has_legacy_episodes_jsonl:
        logger.warning("codebase_version is v2.1 but %s is missing.", LEGACY_EPISODES_PATH)
    if profile.tag_is_v3_family and not profile.disk_layout_v3_chunked:
        logger.warning(
            "codebase is v3.x but disk missing chunk parquet under meta/episodes + data/ — "
            "validation may be incomplete."
        )
    if profile.has_legacy_episodes_jsonl and profile.tag_is_v3_family:
        logger.info(
            "Legacy %s present in v3.x-tagged dataset; verify will still use v3.0 code flow.",
            LEGACY_EPISODES_PATH,
        )


def _concat_parquet_tree(dir_path: Path, columns: Sequence[str] | None = None) -> pa.Table:
    paths = sorted(dir_path.glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No chunk-*/*.parquet under {dir_path}")
    parts = [pq.read_table(p, columns=list(columns) if columns is not None else None) for p in paths]
    return pa.concat_tables(parts)


def _parquet_dataset_tree(dir_path: Path) -> pds.Dataset:
    paths = sorted(dir_path.glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No chunk-*/*.parquet under {dir_path}")
    return pds.dataset([str(path) for path in paths], format="parquet")


def _dataset_to_required_columns(dataset: pds.Dataset, columns: Sequence[str]) -> dict[str, np.ndarray]:
    present = [name for name in columns if name in dataset.schema.names]
    table = dataset.to_table(columns=present)
    return _pa_table_to_columns(table, columns=present)


def _hf_dataset_to_columns(ds: Any) -> dict[str, np.ndarray]:
    return {str(k): np.asarray(ds[k]) for k in ds.column_names}


def _pa_table_to_columns(table: pa.Table, columns: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    names = [name for name in (columns or table.column_names) if name in table.column_names]
    out: dict[str, np.ndarray] = {}
    for name in names:
        col = table.column(name).combine_chunks()
        try:
            out[name] = np.asarray(col.to_numpy(zero_copy_only=False))
        except (pa.ArrowInvalid, TypeError, NotImplementedError):
            out[name] = np.asarray(col.to_pylist())
    return out


def _scalar_cell(v: Any) -> Any:
    if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 1:
        return v[0]
    return v


def _flatten_ts(v: Any) -> float:
    if v is None:
        return float("nan")
    if isinstance(v, (float, int, np.floating, np.integer)):
        return float(v)
    arr = np.asarray(v).reshape(-1)
    return float(arr[0]) if arr.size else float("nan")


def _resolve_root(
    *,
    root: Path | None,
    repo_id: str | None,
    revision: str | None,
    token: str | None,
) -> Path:
    if root is not None:
        p = root.expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Not a directory: {p}")
        return p
    if not repo_id:
        raise ValueError("Provide --root or --repo-id")
    out = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        token=token,
        local_dir_use_symlinks=False,
    )
    return Path(out)


def _hub_dataset_card_summary(repo_id: str, token: str | None) -> None:
    try:
        api = HfApi(token=token)
        info = api.dataset_info(repo_id)
        logger.info(
            "Hub dataset_info: id=%s sha=%s private=%s",
            repo_id,
            getattr(info, "sha", "?"),
            getattr(info, "private", "?"),
        )
    except Exception as exc:
        logger.warning("Could not fetch Hub dataset_info for %s: %s", repo_id, exc)


def _verify_meta_layout(root: Path, errors: list[str]) -> dict[str, Any]:
    """Load and validate meta/info.json fields shared by v2.1 and v3.0 converter outputs."""
    info_path = root / INFO_PATH
    if not info_path.is_file():
        errors.append(f"Missing {INFO_PATH}")
        raise FileNotFoundError(info_path)
    info = load_info(root)
    required_info_keys = (
        "codebase_version",
        "robot_type",
        "fps",
        "features",
        "total_episodes",
        "total_frames",
        "data_path",
        "video_path",
        "chunks_size",
    )
    for k in required_info_keys:
        if k not in info:
            errors.append(f"meta/info.json missing key: {k!r}")

    return info


def _verify_v30_meta_files(root: Path, info: dict[str, Any], errors: list[str]) -> None:
    """v3.0 keeps meta/tasks.parquet and meta/stats.json from the official LeRobot writer."""
    stats_path = root / STATS_PATH
    if not stats_path.is_file():
        errors.append(f"Missing {STATS_PATH}")
    else:
        try:
            load_stats(root)
        except Exception as exc:
            errors.append(f"meta/stats.json: failed to load ({exc})")

    tasks_path = root / "meta/tasks.parquet"
    if not tasks_path.is_file():
        errors.append("Missing meta/tasks.parquet")
    else:
        try:
            tasks = load_tasks(root)
            if info.get("total_tasks", 0) != len(tasks):
                errors.append(f"total_tasks ({info.get('total_tasks')}) != len(tasks.parquet) ({len(tasks)})")
        except Exception as exc:
            errors.append(f"meta/tasks.parquet: {exc}")


def _verify_v21_meta_files(root: Path, info: dict[str, Any], errors: list[str]) -> list[dict[str, Any]]:
    """v2.1 rematerialized layout uses JSONL metadata and removes v3.0-only meta parquet/stats files."""
    episodes_path = root / LEGACY_EPISODES_PATH
    tasks_path = root / "meta/tasks.jsonl"
    ep_stats_path = root / LEGACY_EPISODES_STATS_PATH
    required = (episodes_path, tasks_path, ep_stats_path)
    for path in required:
        if not path.is_file():
            errors.append(f"Missing {path.relative_to(root)}")

    forbidden = (
        root / EPISODES_DIR,
        root / STATS_PATH,
        root / "meta/tasks.parquet",
    )
    for path in forbidden:
        if path.exists():
            errors.append(f"v2.1 layout should not contain {path.relative_to(root)}")

    episodes = _read_jsonl(episodes_path, errors) if episodes_path.is_file() else []
    if episodes:
        total_eps = int(info.get("total_episodes", -1))
        if total_eps >= 0 and len(episodes) != total_eps:
            errors.append(
                f"{LEGACY_EPISODES_PATH} rows ({len(episodes)}) != info total_episodes ({total_eps})"
            )

    tasks = _read_jsonl(tasks_path, errors) if tasks_path.is_file() else []
    total_tasks = int(info.get("total_tasks", -1))
    if total_tasks >= 0 and tasks_path.is_file() and len(tasks) != total_tasks:
        errors.append(f"meta/tasks.jsonl rows ({len(tasks)}) != info total_tasks ({total_tasks})")

    ep_stats = _read_jsonl(ep_stats_path, errors) if ep_stats_path.is_file() else []
    if ep_stats and episodes and len(ep_stats) != len(episodes):
        errors.append(
            f"{LEGACY_EPISODES_STATS_PATH} rows ({len(ep_stats)}) != episodes rows ({len(episodes)})"
        )

    return episodes


def _read_jsonl(path: Path, errors: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, start=1):
                line = raw.strip()
                if not line:
                    continue
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    errors.append(f"{path}: line {line_no} is not a JSON object")
                    continue
                rows.append(payload)
    except Exception as exc:
        errors.append(f"{path}: invalid JSONL ({exc})")
    return rows


def _verify_episodes_table(
    root: Path, errors: list[str], *, use_hf_datasets: bool
) -> tuple[Any | None, pa.Table | None]:
    """Returns (HF episodes Dataset or None, pyarrow Table or None for row-wise access)."""
    ep_dir = root / EPISODES_DIR
    legacy = root / LEGACY_EPISODES_PATH
    if ep_dir.is_dir() and list(ep_dir.glob("*/*.parquet")):
        if use_hf_datasets:
            try:
                return load_episodes(root), None
            except Exception as exc:
                logger.warning("load_episodes (HF datasets) failed (%s); using pyarrow.", exc)
        try:
            tab = _concat_parquet_tree(ep_dir)
            return None, tab
        except Exception as exc:
            errors.append(f"meta/episodes parquet (pyarrow): {exc}")
            return None, None
    if legacy.is_file():
        logger.info(
            "Found legacy %s (v2-style episode list); skipping parquet episode table.", LEGACY_EPISODES_PATH
        )
        try:
            with legacy.open("r", encoding="utf-8") as handle:
                for i, line in enumerate(handle):
                    if i >= 3:
                        break
                    if line.strip():
                        json.loads(line)
        except Exception as exc:
            errors.append(f"{LEGACY_EPISODES_PATH}: invalid JSON lines: {exc}")
        return None, None
    errors.append(f"No episode metadata: neither {EPISODES_DIR} parquet nor {LEGACY_EPISODES_PATH}")
    return None, None


def _verify_data_parquet(
    root: Path, info: dict[str, Any], errors: list[str], *, use_hf_datasets: bool
) -> dict[str, np.ndarray] | None:
    data_dir = root / "data"
    if not data_dir.is_dir():
        errors.append("Missing data/ directory")
        return None
    pq_files = sorted(data_dir.glob("chunk-*/*.parquet"))
    if not pq_files:
        errors.append("No data/chunk-*/file-*.parquet under data/")
        return None
    required_cols = ("index", "episode_index", "task_index", "frame_index", "timestamp")
    colmap: dict[str, np.ndarray] | None = None
    if use_hf_datasets:
        try:
            feats = get_hf_features_from_features(info["features"])
            ds = load_nested_dataset(data_dir, features=feats, episodes=None)
            colmap = {k: v for k, v in _hf_dataset_to_columns(ds).items() if k in required_cols}
        except Exception as exc:
            logger.warning("load_nested_dataset (HF datasets) failed (%s); using pyarrow.", exc)
    if colmap is None:
        try:
            dataset = _parquet_dataset_tree(data_dir)
            n_rows = int(dataset.count_rows())
            expected = int(info.get("total_frames", -1))
            if expected >= 0 and n_rows != expected:
                errors.append(f"Row count in data parquet ({n_rows}) != info total_frames ({expected})")
            colmap = _dataset_to_required_columns(dataset, required_cols)
        except Exception as exc:
            errors.append(f"Failed to load data parquet (pyarrow): {exc}")
            return None

    n = len(next(iter(colmap.values()))) if colmap else 0
    if n != int(info.get("total_frames", -1)) and use_hf_datasets:
        errors.append(f"Row count in data parquet ({n}) != info total_frames ({info.get('total_frames')})")

    present = set(colmap.keys()) if colmap else set()
    missing = set(required_cols) - present
    if missing:
        errors.append(f"data parquet missing columns: {sorted(missing)}")
    return colmap


def _verify_v21_episode_data_and_videos(
    root: Path,
    info: dict[str, Any],
    episodes: list[dict[str, Any]],
    errors: list[str],
    *,
    skip_videos: bool,
    strict_video: bool,
    timestamp_tolerance_s: float,
    max_episodes_timestamp: int,
) -> None:
    """Verify v2.1 per-episode parquet, timestamps, and video files."""
    if not episodes:
        return
    data_tmpl = str(info.get("data_path") or "")
    if not data_tmpl:
        errors.append("info.data_path empty")
        return
    chunks_size = int(info.get("chunks_size", 1000) or 1000)
    fps = float(info.get("fps") or 30)
    video_keys = [k for k, ft in info.get("features", {}).items() if ft.get("dtype") == "video"]
    video_tmpl = str(info.get("video_path") or "")
    total_rows = 0
    checked_ts = 0

    for row_i, ep in enumerate(episodes):
        ep_idx = int(_scalar_cell(ep.get("episode_index", row_i)))
        ep_len = int(_scalar_cell(ep.get("length", 0)))
        ep_chunk = ep_idx // max(1, chunks_size)
        n, cols = _verify_v21_episode_parquet(root, data_tmpl, ep_idx, ep_chunk, ep_len, errors)
        total_rows += n
        if cols is not None and (max_episodes_timestamp == 0 or checked_ts < max_episodes_timestamp):
            _verify_v21_episode_timestamps(ep_idx, cols, fps, timestamp_tolerance_s, errors)
            checked_ts += 1

        if not skip_videos:
            _verify_v21_episode_videos(
                root,
                video_tmpl,
                video_keys,
                ep_idx,
                ep_chunk,
                errors,
                strict_video=strict_video,
            )

    expected_total = int(info.get("total_frames", -1))
    if expected_total >= 0 and total_rows != expected_total:
        errors.append(f"Sum of v2.1 episode data rows ({total_rows}) != info total_frames ({expected_total})")


def _verify_v21_episode_parquet(
    root: Path,
    data_tmpl: str,
    ep_idx: int,
    ep_chunk: int,
    ep_len: int,
    errors: list[str],
) -> tuple[int, dict[str, np.ndarray] | None]:
    rel = data_tmpl.format(episode_chunk=ep_chunk, episode_index=ep_idx)
    path = (root / rel).resolve()
    if not path.is_file():
        errors.append(f"Missing v2.1 data parquet for ep={ep_idx}: {path}")
        return 0, None
    cols_needed = ("index", "frame_index", "timestamp")
    try:
        table = pq.read_table(path, columns=list(cols_needed))
    except Exception as exc:
        errors.append(f"Failed to read v2.1 data parquet for ep={ep_idx}: {exc}")
        return 0, None

    n = int(table.num_rows)
    if n != ep_len:
        errors.append(f"Episode {ep_idx}: data rows ({n}) != episodes.jsonl length ({ep_len})")
    cols = _pa_table_to_columns(table, columns=cols_needed)
    for col in ("index", "frame_index"):
        if col in cols:
            arr = np.asarray(cols[col]).reshape(-1)
            if len(arr) != n or (n and not np.array_equal(arr, np.arange(n, dtype=arr.dtype))):
                errors.append(f"Episode {ep_idx}: {col} is not reset to 0..N-1")
        else:
            errors.append(f"Episode {ep_idx}: data parquet missing {col!r}")
    if "timestamp" not in cols:
        errors.append(f"Episode {ep_idx}: data parquet missing 'timestamp'")
    return n, cols


def _verify_v21_episode_videos(
    root: Path,
    video_tmpl: str,
    video_keys: Sequence[str],
    ep_idx: int,
    ep_chunk: int,
    errors: list[str],
    *,
    strict_video: bool,
) -> None:
    if not video_keys:
        return
    if not video_tmpl:
        errors.append("info.video_path empty but video features exist")
        return
    for vk in video_keys:
        v_rel = video_tmpl.format(episode_chunk=ep_chunk, episode_index=ep_idx, video_key=vk)
        v_path = (root / v_rel).resolve()
        if not v_path.is_file():
            errors.append(f"Missing v2.1 video for ep={ep_idx} key={vk}: {v_path}")
        elif strict_video:
            _verify_video_stream(v_path, errors, context=f"v2.1 ep={ep_idx} key={vk}")


def _verify_video_stream(path: Path, errors: list[str], *, context: str) -> None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, pass_fds=inherited_fds(), check=False, capture_output=True, text=True)
    except OSError as exc:
        errors.append(f"{context}: ffprobe failed to start for {path}: {exc}")
        return
    if proc.returncode != 0 or "video" not in (proc.stdout or ""):
        detail = (proc.stderr or proc.stdout or "").strip()
        errors.append(
            f"{context}: no readable video stream in {path}" + (f" ({detail[:300]})" if detail else "")
        )


def _verify_v21_episode_timestamps(
    ep_idx: int,
    colmap: dict[str, np.ndarray],
    fps: float,
    tolerance_s: float,
    errors: list[str],
) -> None:
    if "timestamp" not in colmap or "frame_index" not in colmap:
        return
    ts = np.array([_flatten_ts(t) for t in colmap["timestamp"]], dtype=np.float64)
    fi = np.asarray(colmap["frame_index"]).reshape(-1)
    if len(ts) <= 1:
        return
    order = np.argsort(fi)
    ts = ts[order]
    fi = fi[order]
    if np.any(np.diff(fi) != 1):
        errors.append(f"Episode {ep_idx}: frame_index not consecutive (+1)")
    d = np.diff(ts)
    exp = 1.0 / max(fps, 1e-9)
    if len(d) and np.max(np.abs(d - exp)) > tolerance_s:
        errors.append(
            f"Episode {ep_idx}: timestamp step max deviation from 1/fps ({exp:.6f}s) "
            f"is {float(np.max(np.abs(d - exp))):.6f}s (tolerance {tolerance_s})"
        )


def _verify_timestamps(
    colmap: dict[str, np.ndarray] | None,
    fps: float,
    tolerance_s: float,
    errors: list[str],
    max_episodes: int,
) -> None:
    if not colmap:
        return
    n0 = len(colmap[next(iter(colmap))])
    if n0 == 0:
        return
    try:
        ep_arr = np.asarray(colmap["episode_index"]).reshape(-1)
        ts = np.array([_flatten_ts(t) for t in colmap["timestamp"]], dtype=np.float64)
        fi = np.asarray(colmap["frame_index"]).reshape(-1)
        g_idx = np.asarray(colmap["index"]).reshape(-1)
    except Exception as exc:
        errors.append(f"timestamp check: could not read columns: {exc}")
        return

    order = np.argsort(g_idx)
    ep_arr = ep_arr[order]
    ts = ts[order]
    fi = fi[order]

    dt = 1.0 / max(fps, 1e-9)
    unique_eps = sorted(int(x) for x in np.unique(ep_arr))
    if max_episodes > 0:
        unique_eps = unique_eps[:max_episodes]

    for ep in unique_eps:
        m = ep_arr == ep
        t_ep = ts[m]
        f_ep = fi[m]
        if len(t_ep) == 0:
            errors.append(f"Episode {ep}: no rows")
            continue
        sort_f = np.argsort(f_ep)
        t_ep = t_ep[sort_f]
        f_ep = f_ep[sort_f]
        if len(f_ep) > 1 and np.any(np.diff(f_ep) != 1):
            errors.append(f"Episode {ep}: frame_index not consecutive (+1)")
        d = np.diff(t_ep)
        if len(d) == 0:
            continue
        exp = dt
        if np.max(np.abs(d - exp)) > tolerance_s:
            errors.append(
                f"Episode {ep}: timestamp step max deviation from 1/fps ({exp:.6f}s) "
                f"is {float(np.max(np.abs(d - exp))):.6f}s (tolerance {tolerance_s})"
            )


def _episode_row_dict(episodes_ds: Any, ep_idx: int, pa_table: pa.Table | None) -> dict[str, Any]:
    if episodes_ds is not None:
        return episodes_ds[ep_idx]
    if pa_table is None:
        raise RuntimeError("Internal error: episode row requested without HF dataset or pyarrow table.")
    return {pa_table.column_names[j]: pa_table.column(j)[ep_idx].as_py() for j in range(pa_table.num_columns)}


def _verify_video_files(
    root: Path,
    info: dict[str, Any],
    episodes_ds: Any,
    episodes_pa: pa.Table | None,
    errors: list[str],
    *,
    strict_video: bool,
    progress_callback=None,
) -> None:
    video_keys = [k for k, ft in info.get("features", {}).items() if ft.get("dtype") == "video"]
    if not video_keys:
        logger.info("No video features in info; skipping videos/ checks.")
        return
    vp_tmpl = info.get("video_path") or ""
    if not vp_tmpl:
        errors.append("info.video_path empty but video features exist")
        return

    n_rows = (
        len(episodes_ds)
        if episodes_ds is not None
        else (episodes_pa.num_rows if episodes_pa is not None else 0)
    )
    if n_rows == 0:
        errors.append("Cannot verify videos without episode parquet metadata")
        return

    n_ep = int(info.get("total_episodes", n_rows))
    inspected = set()
    for ep_idx in range(min(n_ep, n_rows)):
        row = _episode_row_dict(episodes_ds, ep_idx, episodes_pa)
        for vk in video_keys:
            chunk_k = f"videos/{vk}/chunk_index"
            file_k = f"videos/{vk}/file_index"
            if chunk_k not in row or file_k not in row:
                errors.append(f"Episode meta row {ep_idx} missing {chunk_k} or {file_k}")
                continue
            chunk_idx = int(_scalar_cell(row[chunk_k]))
            file_idx = int(_scalar_cell(row[file_k]))
            rel = vp_tmpl.format(video_key=vk, chunk_index=chunk_idx, file_index=file_idx)
            p = (root / rel).resolve()
            if not p.is_file():
                errors.append(f"Missing video file for ep={ep_idx} key={vk}: {p}")
            elif strict_video and p not in inspected:
                _verify_video_stream(p, errors, context=f"v3 ep={ep_idx} key={vk}")
                inspected.add(p)
        if progress_callback:
            progress_callback(ep_idx + 1, min(n_ep, n_rows))


def _try_lerobot_dataset_class(root: Path, repo_id: str, download_videos: bool) -> None:
    """
    Smoke-test official API when library allows this codebase_version.

    Hugging Face ``datasets`` may import system SciPy during parquet loading. On hosts with a
    NumPy/SciPy ABI mismatch, that import can print a long traceback to stderr before raising; keep
    verification output readable and report the smoke-test failure as one warning.
    """
    stderr_buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr_buf):
            ds = LeRobotDataset(
                repo_id=repo_id,
                root=root,
                download_videos=download_videos,
                tolerance_s=1e-4,
            )
            n = len(ds)
            if n > 0:
                _ = ds[0]
        logger.info("LeRobotDataset smoke OK: len=%d", n)
    except BackwardCompatibilityError as exc:
        logger.info(
            "LeRobotDataset not constructed (expected for v2.1-tagged datasets on lerobot v3): %s",
            exc,
        )
    except Exception as exc:
        captured = stderr_buf.getvalue().strip()
        suffix = ""
        if captured:
            first_line = next((line.strip() for line in captured.splitlines() if line.strip()), "")
            if first_line:
                suffix = f" (stderr starts: {first_line[:180]})"
        logger.warning("LeRobotDataset smoke test failed: %s%s", exc, suffix)


def _verify_v21_layout(root: Path, info: dict[str, Any], errors: list[str], args: argparse.Namespace) -> None:
    logger.info("Verification flow: v2.1 JSONL/per-episode layout")
    episodes = _verify_v21_meta_files(root, info, errors)
    _verify_v21_episode_data_and_videos(
        root,
        info,
        episodes,
        errors,
        skip_videos=bool(args.skip_videos),
        strict_video=bool(args.strict_video),
        timestamp_tolerance_s=float(args.tolerance_s),
        max_episodes_timestamp=int(args.max_episodes_timestamp),
    )


def _verify_v30_layout(root: Path, info: dict[str, Any], errors: list[str], args: argparse.Namespace) -> None:
    logger.info("Verification flow: v3.0 chunked parquet layout")
    _verify_v30_meta_files(root, info, errors)

    episodes_ds, episodes_pa = _verify_episodes_table(root, errors, use_hf_datasets=args.use_hf_datasets)
    ep_n = (
        len(episodes_ds)
        if episodes_ds is not None
        else (episodes_pa.num_rows if episodes_pa is not None else 0)
    )
    if ep_n > 0:
        te = int(info.get("total_episodes", -1))
        if te >= 0 and ep_n != te:
            errors.append(f"Episode metadata rows ({ep_n}) != info total_episodes ({te})")

    data_cols = _verify_data_parquet(root, info, errors, use_hf_datasets=args.use_hf_datasets)
    _verify_timestamps(
        data_cols,
        fps=float(info.get("fps") or 30),
        tolerance_s=float(args.tolerance_s),
        errors=errors,
        max_episodes=int(args.max_episodes_timestamp),
    )
    if not args.skip_videos:
        _verify_video_files(
            root,
            info,
            episodes_ds,
            episodes_pa,
            errors,
            strict_video=bool(args.strict_video),
            progress_callback=getattr(args, "progress_callback", None),
        )


def _discover_dataset_roots(root: Path) -> list[Path]:
    """Return dataset roots under ``root``; support both a single dataset root and a batch output directory."""
    if (root / INFO_PATH).is_file():
        return [root]
    children = sorted(p for p in root.iterdir() if p.is_dir() and (p / INFO_PATH).is_file())
    return children


def _run_verify_one(root: Path, args: argparse.Namespace) -> tuple[bool, list[str]]:
    errors: list[str] = []
    logger.info("Dataset root: %s", root)

    info = _verify_meta_layout(root, errors)
    profile = build_dataset_profile(root, info)
    _log_profile_advisories(profile)

    logger.info(
        "codebase_version=%s robot_type=%s fps=%s total_episodes=%s total_frames=%s",
        info.get("codebase_version"),
        info.get("robot_type"),
        info.get("fps"),
        info.get("total_episodes"),
        info.get("total_frames"),
    )

    if args.expect_version:
        exp = args.expect_version.strip().lower()
        got = str(info.get("codebase_version", "")).strip().lower()
        if exp != got:
            errors.append(f"--expect-version {exp!r} != info codebase_version {got!r}")

    if profile.tag_is_v21:
        _verify_v21_layout(root, info, errors, args)
    elif profile.tag_is_v3_family:
        _verify_v30_layout(root, info, errors, args)
    else:
        errors.append(
            f"Unsupported/unknown codebase_version for split verifier: {info.get('codebase_version')!r}"
        )

    repo_id = args.repo_id or f"local/{root.name}"
    run_lerobot_smoke = bool(args.force_lerobot_smoke)

    if run_lerobot_smoke:
        logger.info("Running LeRobotDataset smoke test (--force-lerobot-smoke).")
        _try_lerobot_dataset_class(
            root,
            repo_id=repo_id,
            download_videos=not args.skip_videos,
        )

    if errors:
        logger.error("Verification failed for %s with %d error(s):", root, len(errors))
        for e in errors:
            logger.error("  - %s", e)
        return False, errors

    logger.info(
        "Verification OK (%s).",
        profile.summary_line(),
    )
    return True, []


@offline_operation
def run_verify(args: argparse.Namespace) -> int:
    try:
        root = _resolve_root(
            root=Path(args.root) if args.root else None,
            repo_id=args.repo_id,
            revision=args.revision,
            token=args.token,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.error("Failed to resolve dataset root: %s", exc)
        return 1

    if args.repo_id and not args.root:
        _hub_dataset_card_summary(args.repo_id, args.token)

    dataset_roots = _discover_dataset_roots(root)
    if not dataset_roots:
        logger.error(
            "No dataset root found under %s. Expected %s at that path or in one direct child directory.",
            root,
            INFO_PATH,
        )
        return 1
    if len(dataset_roots) > 1:
        logger.info("Found %d dataset roots under batch directory %s", len(dataset_roots), root)

    all_ok = True
    all_errors: list[tuple[Path, list[str]]] = []
    for i, ds_root in enumerate(dataset_roots, start=1):
        if len(dataset_roots) > 1:
            logger.info("=" * 60)
            logger.info("[%d/%d] Verifying dataset: %s", i, len(dataset_roots), ds_root.name)
            logger.info("=" * 60)
        ok, errors = _run_verify_one(ds_root, args)
        if not ok:
            all_ok = False
            all_errors.append((ds_root, errors))

    if all_ok:
        logger.info("All dataset verification checks passed (%d dataset root(s)).", len(dataset_roots))
        return 0

    logger.error("Verification failed for %d/%d dataset root(s).", len(all_errors), len(dataset_roots))
    return 1


@offline_operation
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(
        description="Verify LeRobot dataset (v2.1 / v3.0) via Hugging Face Hub + lerobot loaders.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--root",
        type=str,
        help="Local dataset root (contains meta/, data/, …).",
    )
    src.add_argument(
        "--repo-id",
        type=str,
        help="Hugging Face dataset id, e.g. org/name (downloads via snapshot_download).",
    )
    p.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Hub revision (branch / tag / commit) for snapshot_download.",
    )
    p.add_argument("--token", type=str, default=None, help="Hugging Face token (optional).")
    p.add_argument(
        "--expect-version",
        type=str,
        default=None,
        help="If set, require meta/info.json codebase_version to match exactly (e.g. v2.1 or v3.0).",
    )
    p.add_argument(
        "--tolerance-s",
        type=float,
        default=1e-3,
        help="Max |Δtimestamp - 1/fps| per step inside an episode (default 1e-3).",
    )
    p.add_argument(
        "--max-episodes-timestamp",
        type=int,
        default=32,
        help="Check timestamp regularity for at most this many episodes (0 = all).",
    )
    p.add_argument(
        "--skip-videos",
        action="store_true",
        help="Do not check that referenced files under videos/ exist.",
    )
    p.add_argument(
        "--strict-video",
        action="store_true",
        help="In addition to file existence, run ffprobe to ensure each checked MP4 has a readable video stream.",
    )
    p.add_argument(
        "--no-lerobot-smoke",
        action="store_true",
        help="Deprecated compatibility flag; smoke test is off by default.",
    )
    p.add_argument(
        "--force-lerobot-smoke",
        action="store_true",
        help="Run LeRobotDataset() smoke test (can fail on hosts with scipy/numpy ABI mismatch).",
    )
    p.add_argument(
        "--use-hf-datasets",
        action="store_true",
        help="Load parquet via Hugging Face `datasets` + lerobot feature schema (stricter; needs working scipy/numpy stack). "
        "Default uses pyarrow only for parquet reads.",
    )
    args = p.parse_args()
    sys.exit(run_verify(args))


if __name__ == "__main__":
    main()
