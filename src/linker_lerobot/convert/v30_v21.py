# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""LeRobot v3.0 to v2.1 on-disk materialization and guarded export entrypoint."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from linker_lerobot.convert.legacy_video import (
    _assert_mp4_has_video_stream,
)
from linker_lerobot.convert.lerobot_adapter import (
    DEFAULT_TASKS_PATH,
    EPISODES_DIR,
    LEGACY_EPISODES_PATH,
    LEGACY_EPISODES_STATS_PATH,
    STATS_PATH,
)
from linker_lerobot.data.readiness import checked_export
from linker_lerobot.runtime_resources import inherited_fds, offline_operation

logger = logging.getLogger(__name__)


def _v21_json_safe(x: Any) -> Any:
    """Recursively turn numpy / nested structures into JSON-serializable Python types."""
    if x is None:
        return None
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, int) and not isinstance(x, (bool, np.bool_)):
        return int(x)
    if isinstance(x, float) or (isinstance(x, np.floating) and not isinstance(x, np.ndarray)):
        v = float(x)
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return v
    if isinstance(x, np.ndarray):
        return _v21_json_safe(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return _v21_json_safe(x.item())
    if isinstance(x, np.generic) and not isinstance(x, np.ndarray):
        return _v21_json_safe(x.item())
    if isinstance(x, (list, tuple)):
        return [_v21_json_safe(i) for i in x]
    if isinstance(x, dict):
        return {str(k): _v21_json_safe(v) for k, v in x.items()}
    # Last resort: some pandas cells survive as numpy scalars
    if isinstance(x, (np.number,)):
        return _v21_json_safe(x.item())
    return x


def _v21_scalar_cell(value: Any) -> Any:
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) == 1:
        v = value[0] if not isinstance(value, np.ndarray) else value.flat[0]
        return v
    return value


def _v21_stats_dict_from_episode_row(row: dict[str, Any]) -> dict[str, Any]:
    """Unflatten v3.0 `stats/.../...` episode parquet columns to nested {feat: {min: ...}} dict."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if not isinstance(key, str) or not key.startswith("stats/"):
            continue
        rest = key[6:].lstrip("/")
        parts = [p for p in rest.split("/") if p]
        if not parts:
            continue
        d: dict[str, Any] = out
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = _v21_json_safe(_v21_scalar_cell(value))
    return _v21_json_safe(out)


def _v21_ffmpeg_segment(src: Path, dst: Path, t0: float, t1: float) -> None:
    """
    Extract [t0, t1] (seconds) from src into dst using stream copy.
    Seeks *after* -i (same as trim_mp4_segment_stream_copy) for valid HEVC-in-MP4 segments,
    then verifies that ffprobe can still see a video stream.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    dur = float(t1) - float(t0)
    if not np.isfinite(dur) or dur <= 0:
        shutil.copy2(src, dst)
        _assert_mp4_has_video_stream(dst, context=f"v2.1 copy segment {src.name}")
        return
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "+genpts",
        "-i",
        str(src),
        "-ss",
        f"{t0:.6f}",
        "-t",
        f"{dur:.6f}",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    r = subprocess.run(cmd, pass_fds=inherited_fds(), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed extracting segment {t0:.4f}–{t1:.4f}s from {src} -> {dst}:\n{r.stderr or r.stdout}"
        )
    _assert_mp4_has_video_stream(dst, context=f"v2.1 ffmpeg segment {src.name}")


def _v21_data_parquet_paths(root: Path) -> list[Path]:
    paths = sorted(root.glob("data/chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No v3.0 data parquet under {root / 'data'}")
    return paths


def _v21_dataset_table_for_index_range(
    dataset: pds.Dataset,
    *,
    from_index: int,
    to_index: int,
) -> pa.Table:
    """
    Read only rows for one episode from the v3.0 data parquet dataset.

    ``LeRobotDataset`` writes global frame indexes, so v2.1 rematerialization can filter by the
    episode index range instead of materializing all data files first.
    """
    if to_index <= from_index:
        return dataset.scanner(filter=pds.field("index") < 0).to_table()
    tbl = dataset.scanner(
        filter=(pds.field("index") >= int(from_index)) & (pds.field("index") < int(to_index))
    ).to_table()
    if tbl.num_rows > 1 and "index" in tbl.column_names:
        tbl = tbl.sort_by([("index", "ascending")])
    return tbl


def _load_v30_episode_metadata_dataframe(root: Path) -> pd.DataFrame:
    """
    Read ``meta/episodes/chunk-*/*.parquet`` without HuggingFace ``datasets`` / ``lerobot.load_episodes``,
    so we avoid a SciPy/NumPy ABI import chain (e.g. NumPy 2.x with system SciPy 1.x).
    """
    ep_root = root / EPISODES_DIR
    paths = sorted(ep_root.glob("chunk-*/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode parquet under {ep_root}")
    parts = [pd.read_parquet(p) for p in paths]
    ep_df = pd.concat(parts, ignore_index=True)
    if "episode_index" in ep_df.columns:
        ep_df = ep_df.sort_values("episode_index").reset_index(drop=True)
    return ep_df


def _materialize_lerobot_v21_layout(root: Path) -> None:
    """
    After `LeRobotDataset` has produced a v3.0 on-disk tree, rewrite the dataset root to
    LeRobot v2.1 style (JSONL metadata, per-episode data/video files, per-episode stats).
    Data rows are read per episode through ``pyarrow.dataset`` filters so we do not materialize the
    full v3.0 data table in pandas (or concatenate all data parquet files) before writing v2.1 files.
    See https://github.com/huggingface/lerobot/pull/711
    """
    root = root.resolve()
    meta_ep = root / EPISODES_DIR
    if not meta_ep.is_dir() or not list(meta_ep.glob("*/*.parquet")):
        raise FileNotFoundError(
            f"Expected v3.0 layout with episode parquet under {EPISODES_DIR!r} before v2.1 rematerialize."
        )
    # v2.1 adds fields outside the v3 DatasetInfo schema; preserve the raw mapping.
    info = json.loads((root / "meta/info.json").read_text())
    video_keys = [k for k, ft in info.get("features", {}).items() if ft.get("dtype") == "video"]
    data_paths = _v21_data_parquet_paths(root)
    data_dataset = pds.dataset([str(p) for p in data_paths], format="parquet")
    if "index" not in data_dataset.schema.names:
        raise ValueError("Data parquet must contain an 'index' column.")
    total_rows = int(data_dataset.count_rows())
    ep_df = _load_v30_episode_metadata_dataframe(root)
    if ep_df is None or len(ep_df) == 0:
        raise ValueError("Episode metadata is empty; cannot rematerialize v2.1 layout.")
    n_eps = int(len(ep_df))
    chunks_size = int(info.get("chunks_size", 1000) or 1000)
    v3_video_path = str(info.get("video_path", "") or "")

    meta_dir = root / "meta"
    staging_data = root / ".linkerbot_v21_staging_data"
    staging_vid = root / ".linkerbot_v21_staging_videos"
    if staging_data.is_dir():
        shutil.rmtree(staging_data, ignore_errors=True)
    if staging_vid.is_dir():
        shutil.rmtree(staging_vid, ignore_errors=True)
    staging_data.mkdir(parents=True, exist_ok=True)
    if video_keys:
        staging_vid.mkdir(parents=True, exist_ok=True)

    episodes_jsonl: list[dict[str, Any]] = []
    stats_lines: list[dict[str, Any]] = []
    epc = max(1, chunks_size)

    for _i, row in ep_df.iterrows():
        ep_idx = int(_v21_scalar_cell(row.get("episode_index", _i)))
        ep_len = int(_v21_scalar_cell(row.get("length", 0)))
        tasks_val = row.get("tasks")
        if tasks_val is None or (isinstance(tasks_val, float) and np.isnan(tasks_val)):
            task_list = []
        elif isinstance(tasks_val, (list, np.ndarray)):
            task_list = [str(x) for x in list(tasks_val)]
        else:
            task_list = [str(tasks_val)]
        d0 = int(_v21_scalar_cell(row.get("dataset_from_index", 0)))
        d1 = int(_v21_scalar_cell(row.get("dataset_to_index", d0 + max(ep_len, 1))))
        sl_tbl = _v21_dataset_table_for_index_range(data_dataset, from_index=d0, to_index=d1)
        sl = sl_tbl.to_pandas()
        n_sub = int(len(sl))
        if n_sub == 0:
            raise ValueError(f"No data rows for episode_index={ep_idx} (index range {d0}..{d1}).")
        # v2.1 also uses a dataset-wide index; only frame_index restarts per episode.
        sl["index"] = np.arange(d0, d0 + n_sub, dtype=np.int64)
        if "frame_index" in sl.columns:
            sl["frame_index"] = np.arange(n_sub, dtype=np.int64)
        sub_tbl = pa.Table.from_pandas(sl, preserve_index=False)
        ep_chunk = ep_idx // epc
        out_p = staging_data / f"chunk-{ep_chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(sub_tbl, out_p)

        episodes_jsonl.append({"episode_index": ep_idx, "tasks": task_list, "length": n_sub})
        row_dict = {str(k): row[k] for k in row.index}
        stats_block = _v21_stats_dict_from_episode_row(row_dict)
        stats_lines.append({"episode_index": ep_idx, "stats": stats_block})

        for vk in video_keys:
            ck = f"videos/{vk}/chunk_index"
            fk = f"videos/{vk}/file_index"
            t0k = f"videos/{vk}/from_timestamp"
            t1k = f"videos/{vk}/to_timestamp"
            if ck not in row.index or fk not in row.index:
                raise KeyError(f"Episode {ep_idx} missing {ck!r} or {fk!r} for v3 rematerialize")
            cki = int(_v21_scalar_cell(row[ck]))
            fki = int(_v21_scalar_cell(row[fk]))
            t0 = float(_v21_scalar_cell(row[t0k]))
            t1 = float(_v21_scalar_cell(row[t1k]))
            if not v3_video_path:
                raise ValueError("info.json missing video_path for v2.1 rematerialize")
            src = (root / v3_video_path.format(video_key=vk, chunk_index=cki, file_index=fki)).resolve()
            if not src.is_file():
                raise FileNotFoundError(
                    f"Missing v3.0 video for ep={ep_idx} key={vk}: {src} (template {v3_video_path!r})"
                )
            v_ep_chunk = ep_idx // epc
            dst = staging_vid / f"chunk-{v_ep_chunk:03d}" / vk / f"episode_{ep_idx:06d}.mp4"
            _v21_ffmpeg_segment(src, dst, t0, t1)

    task_order: list[str] = []
    seen: set[str] = set()
    for ep in episodes_jsonl:
        for t in ep.get("tasks", []):
            s = str(t)
            if s not in seen:
                seen.add(s)
                task_order.append(s)
    task_pq = root / DEFAULT_TASKS_PATH
    if task_pq.is_file() and not task_order:
        try:
            tdf = pd.read_parquet(task_pq)
            for name in tdf.index.tolist():
                s = str(name)
                if s not in seen:
                    seen.add(s)
                    task_order.append(s)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read %s: %s", task_pq, exc)

    stage_meta = root / ".linkerbot_v21_staging_meta"
    stage_meta.mkdir(parents=True, exist_ok=True)
    (stage_meta / Path(LEGACY_EPISODES_PATH).name).write_text(
        "".join(json.dumps(_v21_json_safe(x), ensure_ascii=False) + "\n" for x in episodes_jsonl),
        encoding="utf-8",
    )
    (stage_meta / Path(LEGACY_EPISODES_STATS_PATH).name).write_text(
        "".join(json.dumps(_v21_json_safe(x), ensure_ascii=False) + "\n" for x in stats_lines),
        encoding="utf-8",
    )
    tj = stage_meta / "tasks.jsonl"
    tj.write_text(
        "".join(
            json.dumps(_v21_json_safe({"task_index": i, "task": t}), ensure_ascii=False) + "\n"
            for i, t in enumerate(task_order)
        ),
        encoding="utf-8",
    )

    data_dir = root / "data"
    vid_dir = root / "videos"
    if data_dir.is_dir():
        shutil.rmtree(data_dir, ignore_errors=True)
    if vid_dir.is_dir() and video_keys:
        shutil.rmtree(vid_dir, ignore_errors=True)
    staging_data.rename(data_dir)
    if video_keys and staging_vid.is_dir():
        staging_vid.rename(vid_dir)
    elif not video_keys and vid_dir.is_dir():
        shutil.rmtree(vid_dir, ignore_errors=True)

    shutil.rmtree(root / EPISODES_DIR, ignore_errors=True)
    if (root / STATS_PATH).is_file():
        (root / STATS_PATH).unlink()
    if (root / DEFAULT_TASKS_PATH).is_file():
        (root / DEFAULT_TASKS_PATH).unlink()
    subp = root / "meta" / "subtasks.parquet"
    if subp.is_file():
        subp.unlink()
    for filename in (
        Path(LEGACY_EPISODES_PATH).name,
        Path(LEGACY_EPISODES_STATS_PATH).name,
        "tasks.jsonl",
    ):
        src_meta = stage_meta / filename
        dst_meta = meta_dir / filename
        if dst_meta.exists():
            dst_meta.unlink()
        src_meta.replace(dst_meta)
    shutil.rmtree(stage_meta, ignore_errors=True)

    num_cam = max(0, len(video_keys))
    info["codebase_version"] = "v2.1"
    info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    info["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    info["total_videos"] = n_eps * num_cam
    max_ec = max((epi // epc) for epi in range(n_eps)) if n_eps else 0
    info["total_chunks"] = int(max_ec + 1) if n_eps else 0
    info["total_episodes"] = n_eps
    info["total_frames"] = total_rows
    info["total_tasks"] = len(task_order) if task_order else int(info.get("total_tasks", 0))
    info["splits"] = {"train": f"0:{n_eps}"} if n_eps else {}
    for k in ("data_files_size_in_mb", "video_files_size_in_mb"):
        info.pop(k, None)
    from linker_lerobot.data.store import atomic_write_json

    atomic_write_json(root / "meta/info.json", info)
    logger.info(
        "v2.1 layout: wrote %s, %s, meta/tasks.jsonl; removed v3.0 %s, %s, and %s/ parquet.",
        LEGACY_EPISODES_PATH,
        LEGACY_EPISODES_STATS_PATH,
        STATS_PATH,
        DEFAULT_TASKS_PATH,
        EPISODES_DIR,
    )


@checked_export
@offline_operation
def v30_to_v21(root: Path, out: Path) -> Path:
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}; choose a new output directory")
    from linker_lerobot.hardware_contract import load_dataset_contract, propagate_dataset_contract

    contract = load_dataset_contract(root)
    shutil.copytree(root, out)
    _materialize_lerobot_v21_layout(out)
    if contract is not None:
        # v2.1 readers use per-episode statistics; retain verified global statistics
        # as provenance so the exported execution identity remains bound and readable.
        shutil.copyfile(Path(root) / "meta/stats.json", out / "meta/stats.json")
        propagate_dataset_contract(root, out, "v30_to_v21")
    return out
