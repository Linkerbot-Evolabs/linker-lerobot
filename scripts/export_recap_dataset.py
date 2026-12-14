#!/usr/bin/env python3
"""Batch-export a RECAP-ready LeRobot dataset from complete Linker episodes.

The workbench "统一生成训练集" path only keeps valid successful episodes and
produces a BC view (``linker_bc_training_v1``, ``rl_compatible=false``). RECAP
needs complete episodes with real ``success``/``failure`` labels and intervention
frames, so this script:

1. selects saved, reviewed episodes with a real ``success`` or ``failure`` outcome
   (aborted/unknown/invalid episodes are never included); a failure episode with
   an ``outcome_frame`` is trimmed after that action, while one without a frame is
   treated as a complete failure episode (useful for recordings stopped at failure);
2. converts each episode with its recorded labels into a per-episode dataset under
   a staging directory (``episode_success`` and ``linker.is_intervention`` are
   written by the normal Linker converter);
3. merges the staged datasets into one final dataset with ``ops.merge`` so the
   Linker manifest, hardware contract and ``rl_compatible`` flag are preserved;
4. verifies that ``episode_success``, ``linker.is_intervention`` and the episode
   counts survived the merge, then writes a provenance report.

Staging is incremental: an episode is reconverted only when its annotation or
source MCAP changed. The final merge always uses every currently selected
episode, so deselected/invalidated episodes are left out automatically.

REQUIRED when training/labelling: the Linker protocol stores the intervention
flag as ``linker.is_intervention``, not RECAP's default
``complementary_info.is_intervention``. Pass

    --acp.intervention_field=linker.is_intervention

and, for ``time_takeover`` reward construction,

    --reward.intervention_field=linker.is_intervention

Examples
--------
Dry run (no files written)::

    python scripts/export_recap_dataset.py \\
        --data-root <data-root>/pico-dual-aligned \\
        --task TASK-0003 --dry-run

Convert new/changed episodes and merge::

    python scripts/export_recap_dataset.py \\
        --data-root <data-root>/pico-dual-aligned \\
        --task TASK-0003

Retry conversion only, then merge in a separate step::

    python scripts/export_recap_dataset.py ... --convert-only
    python scripts/export_recap_dataset.py ... --merge-only --output <new-dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from linker_lerobot.data import DataRoot  # noqa: E402
from linker_lerobot.data.collections import collection_episodes, task_lock  # noqa: E402
from linker_lerobot.data.store import atomic_write_json  # noqa: E402

STAGING_SCHEMA = "linker_recap_staging_v1"
REPORT_SCHEMA = "linker_recap_export_v1"
STAGING_INDEX = "_export_index.json"
INTERVENTION_FIELD = "linker.is_intervention"

# Episode fields that change a materialized dataset. Derived-view bookkeeping
# (updated by conversion and merge) is deliberately excluded so a merge does not
# make every staged episode look stale.
_SIGNATURE_EXCLUDE = {
    "annotation_history",
    "derived_stale",
    "derived_views",
    "invalid_reason",
    "lerobot_episode_index",
    "lerobot_repo_id",
    "lerobot_root",
    "notes",
    "qc",
    "save_error",
    "updated_at",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _episode_dir(ep) -> Path:
    """Resolve the on-disk directory for a collection episode."""
    return Path(ep.collection_root) / "episodes" / ep.id


def _signature(ep) -> str:
    """Hash only fields that affect the materialized episode, not derived-view links."""
    data = ep.model_dump()
    for key in list(data):
        if key in _SIGNATURE_EXCLUDE:
            data.pop(key)
    data["robot_descriptor"] = hashlib.sha256(
        json.dumps(data.get("robot_descriptor"), sort_keys=True, default=str).encode()
    ).hexdigest()
    files = {}
    directory = _episode_dir(ep)
    for name in [*data.get("mcap_files", []), "control.mcap"]:
        if not name:
            continue
        path = directory / name
        if path.is_file():
            stat = path.stat()
            files[str(name)] = [stat.st_size, stat.st_mtime_ns]
    data["_source_files"] = files
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def _load_index(staging: Path) -> dict:
    path = staging / STAGING_INDEX
    if not path.is_file():
        return {"schema": STAGING_SCHEMA, "episodes": {}}
    try:
        index = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read staging index {path}: {exc}") from exc
    if index.get("schema") != STAGING_SCHEMA:
        raise SystemExit(f"Unexpected staging index schema in {path}")
    index.setdefault("episodes", {})
    return index


def _save_index(staging: Path, index: dict) -> None:
    staging.mkdir(parents=True, exist_ok=True)
    atomic_write_json(staging / STAGING_INDEX, index)


def _read_episode_success(root: Path) -> list[str | None]:
    import pyarrow.parquet as pq

    shards = sorted((root / "meta/episodes").glob("chunk-*/*.parquet"))
    if not shards:
        raise ValueError(f"no episode metadata under {root / 'meta/episodes'}")
    values: list[str | None] = []
    for path in shards:
        table = pq.read_table(path)
        if "episode_success" not in table.column_names:
            raise ValueError(f"episode_success missing from {path}")
        values.extend(table.column("episode_success").to_pylist())
    return values


def _read_intervention(root: Path):
    """Return (total intervention frames, set of episode indices with any)."""
    import numpy as np
    import pyarrow.dataset as pds

    dataset = pds.dataset(str(root / "data"), format="parquet")
    names = set(dataset.schema.names)
    if INTERVENTION_FIELD not in names:
        raise ValueError(f"{INTERVENTION_FIELD} missing from {root / 'data'}")
    table = dataset.to_table(columns=["episode_index", INTERVENTION_FIELD])
    episodes = np.asarray(table["episode_index"].to_pylist()).reshape(-1)
    raw = table[INTERVENTION_FIELD].to_pylist()
    flags = np.asarray(raw, dtype=float).reshape(-1) > 0.5
    if len(flags) != len(episodes):
        raise ValueError("intervention flags and episode indices are not aligned")
    return int(flags.sum()), {int(value) for value in episodes[flags]}


def _expected_frames(episode) -> int:
    """Length after terminal trimming; failure frames drop the rollout tail."""
    frames = int(episode.frames or 0)
    if episode.outcome == "failure" and episode.outcome_frame is not None:
        return min(frames, int(episode.outcome_frame) + 2)
    return frames


def _verify_episode_dataset(root: Path, episode) -> tuple[int, int]:
    """Validate one staged dataset and return (intervention frames, dataset frames)."""
    import json as _json

    info = _json.loads((root / "meta/info.json").read_text())
    if int(info.get("total_episodes", 0)) != 1:
        raise ValueError(f"{root}: expected 1 episode, found {info.get('total_episodes')}")
    labels = _read_episode_success(root)
    if labels != [episode.outcome]:
        raise ValueError(f"{root}: episode_success={labels}, expected [{episode.outcome!r}]")
    manifest_path = root / "meta/linker/manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{root}: missing Linker manifest")
    manifest = _json.loads(manifest_path.read_text())
    if not manifest.get("rl_compatible", False):
        raise ValueError(f"{root}: converter produced a non-RL-compatible dataset")
    if INTERVENTION_FIELD not in info.get("features", {}):
        raise ValueError(f"{root}: {INTERVENTION_FIELD} missing from dataset features")
    converted_frames = int(info.get("total_frames", 0))
    expected_frames = _expected_frames(episode)
    if converted_frames != expected_frames:
        raise ValueError(
            f"{root}: converted {converted_frames} frames, expected {expected_frames} after terminal trim"
        )
    frames, _ = _read_intervention(root)
    return frames, converted_frames


def _converted_ok(staging: Path, entry: dict, resize_long_side: int = 0) -> bool:
    if not entry:
        return False
    root = staging / entry.get("dataset", "")
    info_path = root / "meta/info.json"
    if not root.is_dir() or not info_path.is_file():
        return False
    try:
        labels = _read_episode_success(root)
        info = json.loads(info_path.read_text())
    except (OSError, ValueError):
        return False
    if labels != [entry.get("outcome")]:
        return False
    if resize_long_side:
        for key, feature in info.get("features", {}).items():
            if key.startswith("observation.images.") and feature.get("dtype") == "video":
                shape = feature.get("shape") or [0, 0]
                if max(int(shape[0]), int(shape[1])) > resize_long_side:
                    return False
    return True


def _select_episodes(data, task, args):
    episodes = collection_episodes(data, task)
    requested = set(args.episode_id or ())
    selected, excluded = [], Counter()
    for episode in episodes:
        if requested and episode.id not in requested:
            continue
        if episode.save_status != "saved":
            excluded["not_saved"] += 1
            continue
        if episode.valid is not True:
            excluded["not_reviewed_valid"] += 1
            continue
        if episode.outcome not in {"success", "failure"}:
            excluded[f"outcome_{episode.outcome or 'unknown'}"] += 1
            continue
        if episode.mode != "mcap" or not episode.mcap_files:
            excluded["not_mcap"] += 1
            continue
        selected.append(episode)
    if requested:
        found = {episode.id for episode in selected}
        missing = sorted(requested - found)
        if missing:
            raise SystemExit("Requested episodes are not eligible: " + ", ".join(missing))
    selected.sort(key=lambda episode: (episode.started_at, episode.id))
    return selected, excluded


def _ensure_registered(data, episode) -> None:
    """Make convert_episode able to resolve collection episodes via DataRoot."""
    if data.episodes.get(episode.id) is None:
        data.episodes.register(episode.id, _episode_dir(episode))


def _resize_map(root: Path, long_side: int) -> dict[str, tuple[int, int]]:
    """Target ``{camera: (w, h)}`` for videos whose long side exceeds ``long_side``."""
    info = json.loads((root / "meta/info.json").read_text())
    targets: dict[str, tuple[int, int]] = {}
    for key, feature in info.get("features", {}).items():
        if not key.startswith("observation.images.") or feature.get("dtype") != "video":
            continue
        shape = feature.get("shape") or []
        if len(shape) < 2:
            continue
        height, width = int(shape[0]), int(shape[1])
        if max(height, width) <= long_side:
            continue
        if width >= height:
            new_w, new_h = long_side, max(2, (height * long_side // width) // 2 * 2)
        else:
            new_h, new_w = long_side, max(2, (width * long_side // height) // 2 * 2)
        targets[key] = (new_w, new_h)
    return targets


def _resize_if_needed(root: Path, staging: Path, long_side: int) -> bool:
    """Resize native-resolution cameras in one pass, matching the 640 round-1 geometry."""
    targets = _resize_map(root, long_side)
    if not targets:
        return False
    from linker_lerobot.process import ops

    native = staging / f"{root.name}.native"
    resized = staging / f"{root.name}.resized"
    for path in (native, resized):
        if path.exists():
            shutil.rmtree(path)
    root.rename(native)
    try:
        print(
            "resize "
            + ", ".join(
                f"{key.replace('observation.images.', '')}={size[0]}x{size[1]}"
                for key, size in targets.items()
            ),
            flush=True,
        )
        ops.crop_resize(native, resized, None, targets)
        resized.rename(root)
    finally:
        if native.exists():
            shutil.rmtree(native)
    return True


def _normalize_resize_contract(root: Path) -> None:
    """Match the already-640 episodes: geometry is data, not a new hardware contract."""
    from linker_lerobot.hardware_contract import DATASET_FILE, digest, read_json, write_json

    path = root / DATASET_FILE
    if not path.is_file():
        return
    contract = read_json(path)
    preprocessing = contract["semantics"].get("preprocessing", {})
    if "operations" not in preprocessing and "source_images" not in preprocessing:
        return
    preprocessing.pop("operations", None)
    preprocessing.pop("source_images", None)
    contract["semantics_sha256"] = digest(contract["semantics"])
    write_json(path, contract)


def _strip_manifest_records(root: Path) -> None:
    """Bound the merged manifest: RECAP consumes dataset frames, not per-frame capture records."""
    from linker_lerobot.data.capture import MANIFEST, load_manifest
    from linker_lerobot.data.store import atomic_write_json

    manifest = load_manifest(root)
    if not manifest:
        return
    for entry in manifest.get("episodes", {}).values():
        if "records" in entry:
            entry["record_count"] = len(entry["records"])
            entry["origin_step_ids"] = [row.get("origin_step_id", row["step_id"]) for row in entry["records"]]
            entry.pop("records")
    atomic_write_json(root / MANIFEST, manifest)


def _convert_one(data, episode, staging: Path, args) -> dict:
    from linker_lerobot.convert.episode_convert import convert_episode
    from linker_lerobot.data.capture import write_episode_success

    root = staging / episode.id
    repo_id = f"linker/recap-{re.sub(r'[^A-Za-z0-9._-]+', '-', episode.id)}".lower()
    convert_episode(
        data,
        episode.id,
        out=root,
        repo_id=repo_id,
        fps=args.fps,
        codebase_version=args.codebase_version,
        overwrite=True,
        video_encoder=args.video_encoder,
    )
    resized = _resize_if_needed(root, staging, args.resize_long_side) if args.resize_long_side else False
    if resized:
        _normalize_resize_contract(root)
    write_episode_success(root, {0: episode.outcome})
    _strip_manifest_records(root)
    intervention_frames, converted_frames = _verify_episode_dataset(root, episode)
    return {
        "signature": _signature(episode),
        "dataset": episode.id,
        "outcome": episode.outcome,
        "frames": converted_frames,
        "source_frames": episode.frames,
        "outcome_frame": episode.outcome_frame,
        "annotation_revision": episode.annotation_revision,
        "intervention_frames": intervention_frames,
        "resized": resized,
        "converted_at": _now(),
    }


def _merge_staged(roots: list[Path], output: Path, args) -> Path:
    if not roots:
        raise ValueError("no staged datasets to merge")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; choose a new --output")
    if len(roots) == 1:
        shutil.copytree(roots[0], output)
        return output
    from linker_lerobot.process import ops

    print(f"merging {len(roots)} staged datasets -> {output}", flush=True)
    return ops.merge(roots, output, allow_mixed_configuration=args.allow_mixed_configuration)


def _verify_final(root: Path, selected, expected_intervention: int) -> dict:
    import json as _json

    info = _json.loads((root / "meta/info.json").read_text())
    labels = _read_episode_success(root)
    got = Counter(labels)
    expected = Counter(episode.outcome for episode in selected)
    if len(labels) != len(selected):
        raise ValueError(f"merged episode count {len(labels)} != selected {len(selected)}")
    if got != expected:
        raise ValueError(f"merged episode_success {dict(got)} != expected {dict(expected)}")
    if int(info.get("total_episodes", 0)) != len(selected):
        raise ValueError(f"meta/info.json total_episodes={info.get('total_episodes')} != {len(selected)}")
    total_interventions, episodes_with_interventions = _read_intervention(root)
    if total_interventions != expected_intervention:
        raise ValueError(
            f"merged intervention frames {total_interventions} != staged {expected_intervention}"
        )
    training_view = root / "meta/linker/training_view.json"
    if training_view.is_file():
        view = _json.loads(training_view.read_text())
        if not view.get("rl_compatible", False):
            raise ValueError(f"merged dataset carries a non-RL-compatible training view: {training_view}")
    manifest_path = root / "meta/linker/manifest.json"
    if manifest_path.is_file():
        manifest = _json.loads(manifest_path.read_text())
        if not manifest.get("finalized", False):
            raise ValueError("merged Linker manifest is not finalized")
        if not manifest.get("rl_compatible", False):
            raise ValueError("merged Linker manifest is not RL-compatible")
        if len(manifest.get("episodes", {})) != len(selected):
            raise ValueError("merged Linker manifest episode count mismatch")
    else:
        raise ValueError("merged dataset has no Linker manifest")
    return {
        "episodes": len(selected),
        "frames": int(info.get("total_frames", 0)),
        "episode_success": dict(got),
        "intervention_frames": total_interventions,
        "episodes_with_intervention": len(episodes_with_interventions),
        "rl_compatible": True,
    }


def _print_selection(task, selected, excluded, args, staging, output) -> None:
    outcomes = Counter(episode.outcome for episode in selected)
    print(f"task: {task.id} ({task.name})", flush=True)
    print(
        f"selected: {len(selected)} episodes "
        f"(success={outcomes.get('success', 0)}, failure={outcomes.get('failure', 0)})",
        flush=True,
    )
    if excluded:
        print("excluded: " + ", ".join(f"{key}={value}" for key, value in sorted(excluded.items())))
    untrimmed = [
        episode for episode in selected if episode.outcome == "failure" and episode.outcome_frame is None
    ]
    if untrimmed:
        print(
            f"NOTE: {len(untrimmed)} failure episodes have no failure frame; "
            "exported as complete episodes without tail trimming",
            flush=True,
        )
    short = [
        episode
        for episode in selected
        if episode.outcome == "success" and (episode.duration_s or 0) < args.warn_short_success_s
    ]
    for episode in short:
        print(
            f"WARNING: short success {episode.id}: {episode.frames} frames, {episode.duration_s or 0:.1f}s",
            flush=True,
        )
    calibrations = {
        (
            (episode.calibration_snapshot or {}).get("sha256"),
            json.dumps(episode.preprocessing or {}, sort_keys=True),
        )
        for episode in selected
    }
    if len(calibrations) > 1:
        print(
            f"WARNING: selected episodes have {len(calibrations)} calibration/ROI signatures; "
            "merge requires --allow-mixed-configuration",
            flush=True,
        )
    if args.dry_run:
        for episode in selected:
            effective = _expected_frames(episode)
            terminal = (
                f"  terminal frame {episode.outcome_frame}"
                if episode.outcome == "failure" and episode.outcome_frame is not None
                else "  no trim"
                if episode.outcome == "failure"
                else ""
            )
            print(
                f"  {episode.id}  {episode.outcome:7s}  "
                f"{episode.frames:5d} -> {effective:5d} frames  "
                f"{episode.duration_s or 0:6.1f}s{terminal}",
                flush=True,
            )
    print(f"staging: {staging}")
    print(f"output:  {output}")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-root", type=Path, help="DataRoot (default: LINKER_DATA_ROOT or ~/linker-lerobot/data)"
    )
    parser.add_argument("--task", required=True, help="Task/collection ID, e.g. TASK-0003")
    parser.add_argument(
        "--staging",
        type=Path,
        help="Per-episode dataset cache (default: <data-root>/recap-staging/<task>)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Final merged dataset directory (default: <data-root>/datasets/recap-<task>-<timestamp>)",
    )
    parser.add_argument("--dry-run", action="store_true", help="List selected episodes; write nothing")
    parser.add_argument(
        "--convert-only", action="store_true", help="Convert stale/missing episodes; do not merge"
    )
    parser.add_argument(
        "--merge-only", action="store_true", help="Merge the current staging cache; do not convert"
    )
    parser.add_argument(
        "--episode-id", action="append", default=[], help="Restrict to an episode ID (repeatable)"
    )
    parser.add_argument("--fps", type=int, default=None, help="Override output FPS (default: recorded FPS)")
    parser.add_argument("--codebase-version", default="v3.0", choices=("v2.1", "v3.0"))
    parser.add_argument("--video-encoder", default="auto", help="Video encoder passed to the converter")
    parser.add_argument(
        "--resize-long-side",
        type=int,
        default=640,
        help="Downscale native camera videos to this long side; 0 keeps native resolution (default: 640)",
    )
    parser.add_argument(
        "--allow-mixed-configuration",
        action="store_true",
        help="Allow merging episodes with different calibration/ROI (normally unsafe)",
    )
    parser.add_argument(
        "--warn-short-success-s",
        type=float,
        default=15.0,
        help="Warn about successful episodes shorter than this many seconds (default: 15)",
    )
    parser.add_argument(
        "--prune-staging",
        action="store_true",
        help="Delete staging datasets no longer selected before merging",
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Replace an existing RECAP export at --output (refuses non-RECAP directories)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.convert_only and args.merge_only:
        raise SystemExit("--convert-only and --merge-only are mutually exclusive")
    if args.dry_run and (args.convert_only or args.merge_only):
        raise SystemExit("--dry-run cannot be combined with --convert-only/--merge-only")
    if args.resize_long_side < 0:
        raise SystemExit("--resize-long-side must be non-negative (0 keeps native resolution)")

    data = DataRoot(args.data_root)
    task = data.tasks.get(args.task)
    if task is None:
        available = ", ".join(item.id for item in data.tasks.list()) or "(none)"
        raise SystemExit(f"Task {args.task!r} not found; available: {available}")

    selected, excluded = _select_episodes(data, task, args)
    if not selected:
        raise SystemExit("No eligible saved success/failure episodes")

    staging = (args.staging or data.root / "recap-staging" / task.id).expanduser().resolve()
    output = (
        (args.output or data.datasets_dir / f"recap-{task.id}-{datetime.now():%Y%m%d-%H%M%S}")
        .expanduser()
        .resolve()
    )
    _print_selection(task, selected, excluded, args, staging, output)

    if args.dry_run:
        print("[dry-run] no files written", flush=True)
        return 0

    if output.exists():
        if not args.overwrite_output:
            raise SystemExit(f"Output already exists: {output}; pass --overwrite-output to replace it")
        info = output / "meta/info.json"
        manifest = output / "meta/linker/manifest.json"
        if not info.is_file() or not manifest.is_file():
            raise SystemExit(f"Refusing to overwrite {output}: it is not a LeRobot/Linker dataset")
        print(f"replacing existing output: {output}", flush=True)
        shutil.rmtree(output)

    try:
        lock = task_lock(data, task.id)
        lock.acquire()
    except Exception as exc:  # noqa: BLE001 - report the operator-visible cause
        raise SystemExit(
            f"Task {task.id} is recording or generating a dataset; stop it first ({exc})"
        ) from exc

    index = _load_index(staging)
    entries = index["episodes"]
    failures = []
    try:
        if not args.merge_only:
            for episode in selected:
                _ensure_registered(data, episode)
                signature = _signature(episode)
                cached = entries.get(episode.id)
                if (
                    cached
                    and cached.get("signature") == signature
                    and _converted_ok(staging, cached, args.resize_long_side)
                ):
                    print(f"reuse {episode.id} ({episode.outcome}, {episode.frames} frames)", flush=True)
                    continue
                action = "reconvert" if cached else "convert"
                print(f"{action} {episode.id} ({episode.outcome}, {episode.frames} frames)", flush=True)
                try:
                    entry = _convert_one(data, episode, staging, args)
                except Exception as exc:  # noqa: BLE001 - keep the staging index consistent
                    failures.append((episode.id, exc))
                    entries.pop(episode.id, None)
                    _save_index(staging, index)
                    print(f"ERROR converting {episode.id}: {type(exc).__name__}: {exc}", flush=True)
                    break
                entries[episode.id] = entry
                _save_index(staging, index)
                import gc

                gc.collect()
        if failures:
            raise SystemExit(f"Conversion failed for {failures[0][0]}; fix it and rerun")

        if args.convert_only:
            print("conversion complete; rerun with --merge-only to merge", flush=True)
            return 0

        if args.prune_staging:
            selected_ids = {episode.id for episode in selected}
            for episode_id in list(entries):
                if episode_id in selected_ids:
                    continue
                victim = staging / entries[episode_id].get("dataset", episode_id)
                if victim.is_dir() and victim.parent == staging:
                    print(f"prune {victim}", flush=True)
                    shutil.rmtree(victim)
                entries.pop(episode_id, None)
            _save_index(staging, index)

        roots, expected_intervention, missing, stale = [], 0, [], []
        for episode in selected:
            entry = entries.get(episode.id)
            if entry is None or not _converted_ok(staging, entry, args.resize_long_side):
                missing.append(episode.id)
                continue
            # A merge-only run must not reuse a dataset whose source annotations
            # changed after conversion; RECAP would train on stale labels.
            if entry.get("signature") != _signature(episode):
                stale.append(episode.id)
                continue
            roots.append(staging / entry["dataset"])
            expected_intervention += int(entry.get("intervention_frames", 0))
        if missing:
            raise SystemExit(
                "Missing staged datasets for selected episodes: "
                + ", ".join(missing)
                + " (run without --merge-only)"
            )
        if stale:
            raise SystemExit(
                "Stale staged datasets for selected episodes: "
                + ", ".join(stale)
                + " (rerun without --merge-only to reconvert)"
            )

        merged = _merge_staged(roots, output, args)
        try:
            merged_labels = _read_episode_success(merged)
        except (OSError, ValueError):
            merged_labels = []
        expected_labels = [episode.outcome for episode in selected]
        if merged_labels != expected_labels:
            from linker_lerobot.data.capture import write_episode_success

            write_episode_success(merged, {index: episode.outcome for index, episode in enumerate(selected)})
        verification = _verify_final(merged, selected, expected_intervention)
        merged_info = json.loads((merged / "meta/info.json").read_text())
        report = {
            "schema": REPORT_SCHEMA,
            "created_at": _now(),
            "data_root": str(data.root),
            "task_id": task.id,
            "task_name": task.name,
            "staging": str(staging),
            "output": str(merged),
            "source": {
                "selected": len(selected),
                "episode_success": dict(Counter(episode.outcome for episode in selected)),
                "excluded": dict(excluded),
            },
            "conversion": {
                "fps": int(merged_info["fps"]),
                "codebase_version": args.codebase_version,
                "video_encoder": args.video_encoder,
                "geometry": f"{args.resize_long_side} long side" if args.resize_long_side else "native",
                "native_episodes_resized": sum(
                    1 for episode in selected if entries[episode.id].get("resized")
                ),
            },
            "episodes": [
                {
                    "id": episode.id,
                    "outcome": episode.outcome,
                    "frames": episode.frames,
                    "outcome_frame": episode.outcome_frame,
                    "annotation_revision": episode.annotation_revision,
                    "intervention_frames": int(entries[episode.id].get("intervention_frames", 0)),
                    "resized": bool(entries[episode.id].get("resized")),
                }
                for episode in selected
            ],
            "manifest": {
                "per_frame_records": "removed to bound merge memory; record_count retained",
                "repo_id": f"linker/{Path(merged).name}",
            },
            "verification": verification,
            "intervention_field": INTERVENTION_FIELD,
            "training_hint": (
                "Use --acp.intervention_field=linker.is_intervention; for time_takeover also "
                "--reward.intervention_field=linker.is_intervention"
            ),
        }
        atomic_write_json(merged / "meta/linker/recap_export.json", report)
        print("\nexport complete", flush=True)
        print(json.dumps(verification, ensure_ascii=False, indent=2), flush=True)
        print(f"dataset: {merged}", flush=True)
        print(
            "training flag: --acp.intervention_field=linker.is_intervention",
            flush=True,
        )
        return 0
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
