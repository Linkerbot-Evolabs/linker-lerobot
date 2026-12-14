# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""Compatibility CLI and batch discovery for legacy ROS-only MCAP conversion."""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
import time
from pathlib import Path

from linker_lerobot.convert.legacy_pipeline import (
    convert_bag_to_episode,
)
from linker_lerobot.convert.legacy_schema import (
    CAMERA_FALLBACK_TOPICS,
    CANDIDATE_CAMERA_TOPICS,
    DEFAULT_DESCRIPTOR_TOPIC,
    OPTIONAL_CAMERA_KEYS,
    SUPPORTED_CODEBASE_VERSIONS,
    BagConvertConfig,
    CliConfig,
)
from linker_lerobot.convert.mcap_reader import (
    _normalize_camera_key,
    bag_has_descriptor_topic,
    find_descriptor_donor_mcap,
    mcap_paths_for_bag,
    mcap_topic_names,
)
from linker_lerobot.runtime_resources import offline_operation

logger = logging.getLogger(__name__)


def collect_bag_sources(input_path: str) -> list[str]:
    """
    Resolve bag path(s) for per-file conversion:

    - Path to one ``*.mcap`` file -> that single file.
    - Path to a directory -> list of all ``*.mcap`` files in that directory (non-recursive),
      each to be converted separately (NOT merged into one bag).

    Returns list of .mcap file paths (empty if none found).
    """
    resolved = Path(input_path).expanduser()
    if not resolved.exists():
        return []

    if resolved.is_file():
        if resolved.suffix.lower() == ".mcap":
            return [str(resolved)]
        logger.warning("Input file '%s' is not an .mcap file. Ignored.", resolved)
        return []

    if resolved.is_dir():
        mcaps = sorted(resolved.glob("*.mcap"))
        if not mcaps:
            logger.warning("No .mcap files found in directory: %s", resolved)
            return []
        return [str(p) for p in mcaps]

    return []


def _fnmatch_pattern(topic: str, pattern: str) -> bool:
    """Simple pattern matching supporting * and ? wildcards."""
    import fnmatch

    return fnmatch.fnmatch(topic, pattern)


def detect_actual_camera_topics(
    bag_path: str | Path,
    candidates: dict[str, str],
    fallbacks: dict[str, str] | None = None,
) -> dict[str, str]:
    """
    Detect which candidate camera topics exist in the bag.
    Returns ``{camera_key: actual_topic_name}`` only for **present** topics; optional cameras are
    simply omitted if their pattern does not match any connection.

    For camera keys listed in ``fallbacks``, if the primary topic is not found in the bag,
    the fallback topic is tried instead (e.g. ``image_rect_raw`` -> ``image_raw``).
    """
    bag = Path(bag_path)
    paths = mcap_paths_for_bag(bag) if bag.is_dir() else [bag]

    try:
        actual_topics = mcap_topic_names(paths)
    except ImportError:
        logger.warning("Cannot detect camera topics: rosbags not available")
        return {k: v for k, v in candidates.items() if v and k not in OPTIONAL_CAMERA_KEYS}
    except Exception as exc:
        logger.warning("Failed to read bag topics from %s: %s", bag, exc)
        return {k: v for k, v in candidates.items() if v and k not in OPTIONAL_CAMERA_KEYS}

    if fallbacks is None:
        fallbacks = {}

    def _try_match(cam_key: str, pattern: str) -> str | None:
        """Try direct + wildcard match for *pattern* against *actual_topics*."""
        if not pattern:
            return None
        if pattern in actual_topics:
            return pattern
        matches = sorted(t for t in actual_topics if _fnmatch_pattern(t, pattern))
        if len(matches) == 1:
            logger.info("Camera %r matched: %r -> %r", cam_key, pattern, matches[0])
            return matches[0]
        if len(matches) > 1:
            logger.warning(
                "Camera %r pattern %r matched multiple topics: %s (using first)", cam_key, pattern, matches
            )
            return matches[0]
        return None

    # Match candidates to actual topics
    found: dict[str, str] = {}
    for cam_key, pattern in candidates.items():
        if not pattern:
            continue
        result = _try_match(cam_key, pattern)
        if result is not None:
            found[cam_key] = result
        elif cam_key in fallbacks:
            fallback_topic = fallbacks[cam_key]
            fallback_result = _try_match(cam_key, fallback_topic)
            if fallback_result is not None:
                logger.info(
                    "Camera %r: primary %r not found, using fallback %r", cam_key, pattern, fallback_result
                )
                found[cam_key] = fallback_result
            else:
                logger.info(
                    "Camera %r not found in bag (primary: %r, fallback: %r)", cam_key, pattern, fallback_topic
                )
        else:
            logger.info("Camera %r not found in bag (pattern: %r)", cam_key, pattern)

    return found


def _core_camera_candidates_only() -> dict[str, str]:
    """Candidates excluding optional keys (used when auto-detect has no bag or finds nothing)."""
    return {k: v for k, v in CANDIDATE_CAMERA_TOPICS.items() if v and k not in OPTIONAL_CAMERA_KEYS}


def camera_topics_for_unified(bag_path: str | Path | None = None) -> dict[str, str]:
    """
    Get camera topics for conversion.
    If ``bag_path`` is set, auto-detect which candidate topics exist in the bag; optional cameras
    (``OPTIONAL_CAMERA_KEYS``) are included only when their topic is present in the MCAP.
    If there is no bag or detection finds no topics, fall back to **core** candidates only (no optional).
    """
    if bag_path is not None:
        detected = detect_actual_camera_topics(
            bag_path, CANDIDATE_CAMERA_TOPICS, fallbacks=CAMERA_FALLBACK_TOPICS
        )
        if detected:
            logger.info("Auto-detected cameras in bag: %s", list(detected.keys()))
            return {_normalize_camera_key(str(k)): str(v) for k, v in detected.items()}
        logger.warning(
            "No cameras matched in bag %s; falling back to core camera list (excluding optional %s)",
            bag_path,
            sorted(OPTIONAL_CAMERA_KEYS),
        )

    return {_normalize_camera_key(str(k)): str(v) for k, v in _core_camera_candidates_only().items()}


def _run_conversion_for_single_mcap(mcap_file: str, output_dataset_dir: str, cli_config: CliConfig) -> bool:
    """Convert a single MCAP file to LeRobot dataset."""
    bag_path = Path(mcap_file)
    if not bag_path.is_file() or bag_path.suffix.lower() != ".mcap":
        logger.error("Not a valid .mcap file: %s", mcap_file)
        return False
    desc: Path | None = None
    desc_bag: Path | None = None
    path_arg = (cli_config.descriptor_path or "").strip()

    # 1) Descriptor on this MCAP or a sibling chunk; 2) else --descriptor-path; 3) else fail.
    if bag_has_descriptor_topic(bag_path, cli_config.descriptor_topic):
        logger.info(
            "Bag lists descriptor topic %r (message may live in another chunk).",
            cli_config.descriptor_topic,
        )
    elif (donor := find_descriptor_donor_mcap(bag_path, cli_config.descriptor_topic)) is not None:
        desc_bag = donor
        logger.info(
            "Bag %r has no %r channel; using descriptor from sibling %r.",
            bag_path.name,
            cli_config.descriptor_topic,
            donor.name,
        )
    elif path_arg:
        desc = Path(path_arg).expanduser()
        if not desc.is_file():
            logger.error("Descriptor file not found: %s", desc)
            return False
    else:
        logger.error(
            "Bag %s has no descriptor topic %r (and no sibling .mcap in %s lists it). "
            "Pass --descriptor-path to a RobotDescriptor JSON/YAML file.",
            bag_path,
            cli_config.descriptor_topic,
            bag_path.parent,
        )
        return False

    eps_path = Path(cli_config.episodes_file).expanduser() if cli_config.episodes_file else None
    robot_type, dataset_name = _extract_identity_from_mcap_filename(str(bag_path))
    repo_id = f"{robot_type}_{dataset_name}".replace(" ", "_").replace("/", "_")
    cfg = BagConvertConfig(
        state_bag=bag_path,
        image_bag=bag_path,
        repo_id=repo_id,
        root=Path(output_dataset_dir),
        single_task=cli_config.single_task or "",
        fps=int(cli_config.fps),
        camera_topics_map=camera_topics_for_unified(bag_path),
        descriptor_bag=desc_bag,
        descriptor_path=desc,
        descriptor_topic=cli_config.descriptor_topic,
        record_leader_data=cli_config.record_leader_data,
        video=cli_config.use_videos,
        robot_type=robot_type,
        episodes_path=eps_path if eps_path is not None and eps_path.is_file() else None,
        camera_transport=cli_config.camera_transport,
        codebase_version=cli_config.codebase_version,
    )
    out = Path(output_dataset_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        shutil.rmtree(out)
    # Do not mkdir(out): LeRobotDataset.create requires root to not exist; convert removes stale root if needed.
    t0 = time.perf_counter()
    try:
        convert_bag_to_episode(cfg)
    except Exception:
        elapsed = time.perf_counter() - t0
        logger.error(
            "convert_bag_to_episode failed after %.2f s (%.2f min).",
            elapsed,
            elapsed / 60.0,
        )
        logger.exception("convert_bag_to_episode failed.")
        return False
    elapsed = time.perf_counter() - t0
    logger.info(
        "Dataset conversion finished in %.2f s (%.2f min): %s -> %s",
        elapsed,
        elapsed / 60.0,
        bag_path.name,
        out,
    )
    return True


def _dataset_folder_name_for_bag(bag_path: str, codebase_version: str) -> str:
    stem = Path(bag_path).stem
    version_suffix = codebase_version[1:] if codebase_version.startswith("v") else codebase_version
    return f"{stem}_lrds{version_suffix}"


def _extract_identity_from_mcap_filename(mcap_path: str) -> tuple[str, str]:
    default_robot_type = "unified_robot"
    default_dataset_name = "unknown"
    stem = Path(mcap_path).stem
    matched = re.match(r"^\d{8}_\d{6}_(.+)$", stem)
    if not matched:
        logger.warning(
            "MCAP filename '%s' does not match expected pattern; using robot_type=%s dataset_name=%s",
            stem,
            default_robot_type,
            default_dataset_name,
        )
        return default_robot_type, default_dataset_name
    payload = re.sub(r"_\d+$", "", matched.group(1))
    parts = payload.split("-", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        logger.warning(
            "MCAP filename '%s' missing '<robot>-<dataset>'; using defaults.",
            stem,
        )
        return default_robot_type, default_dataset_name
    return parts[0], parts[1]


def _output_dir_for_bag_job(job: str, output_root: Path, codebase_version: str) -> Path:
    """Dataset folder name under output_root (single conversion per run)."""
    job_path = Path(job)
    if job_path.suffix.lower() == ".mcap" and job_path.is_file():
        return output_root / _dataset_folder_name_for_bag(str(job_path), codebase_version)
    stem = re.sub(r"[^\w.\-]+", "_", job_path.name).strip("_") or "bag"
    version_suffix = codebase_version[1:] if codebase_version.startswith("v") else codebase_version
    return output_root / f"{stem}_lrds{version_suffix}"


@offline_operation
def main(cli_config: CliConfig) -> None:
    if not cli_config.bag_input_path:
        logger.error("--bag-input is not set.")
        sys.exit(1)
    if not cli_config.output_dataset_dir:
        logger.error("--output is not set.")
        sys.exit(1)
    bag_files = collect_bag_sources(cli_config.bag_input_path)
    if not bag_files:
        logger.error("No .mcap files found in '%s'.", cli_config.bag_input_path)
        sys.exit(1)

    output_root = Path(cli_config.output_dataset_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    total = len(bag_files)
    success_count = 0
    t_batch0 = time.perf_counter()
    for idx, mcap_file in enumerate(bag_files, start=1):
        mcap_path = Path(mcap_file)
        logger.info("=" * 60)
        logger.info("[%d/%d] Processing: %s", idx, total, mcap_path.name)
        logger.info("=" * 60)

        target_dir = _output_dir_for_bag_job(mcap_file, output_root, cli_config.codebase_version)
        logger.info("Output directory: %s", target_dir)

        if _run_conversion_for_single_mcap(mcap_file, str(target_dir), cli_config):
            success_count += 1
            logger.info("[%d/%d] SUCCESS: %s", idx, total, mcap_path.name)
        else:
            logger.error("[%d/%d] FAILED: %s", idx, total, mcap_path.name)

    batch_elapsed = time.perf_counter() - t_batch0
    logger.info("=" * 60)
    logger.info(
        "Conversion complete: %d/%d files succeeded. Total wall time: %.2f s (%.2f min).",
        success_count,
        total,
        batch_elapsed,
        batch_elapsed / 60.0,
    )
    if success_count < total:
        sys.exit(1)


def cli():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Convert ROS2 MCAP / bag to LeRobot (unified tick grid + descriptor; self-contained).",
    )
    parser.add_argument(
        "--bag-input",
        required=True,
        help="Path to one .mcap file or a directory containing .mcap files. "
        "Each .mcap is converted separately (not merged).",
    )
    parser.add_argument("--output", required=True, help="Output directory root for dataset(s).")
    parser.add_argument(
        "--version",
        default="v2.1",
        choices=SUPPORTED_CODEBASE_VERSIONS,
        help="v2.1: JSONL metadata + per-episode files (Hugging Face PR #711). "
        "v3.0: keep library parquet layout (meta/episodes, stats.json, sharded data/videos).",
    )
    parser.add_argument(
        "--single-task", default="", help="Default task string for episodes without task in jsonl."
    )
    parser.add_argument(
        "--episodes-file",
        default="",
        help="Optional episodes.jsonl with start_time_ns/end_time_ns.",
    )
    parser.add_argument("--fps", type=int, default=30, help="Alignment tick rate (BagConvertConfig.fps).")
    parser.add_argument(
        "--descriptor-path",
        default="",
        help="RobotDescriptor file (JSON/YAML). Used only when the bag has no in-bag descriptor topic "
        f"(default topic name {DEFAULT_DESCRIPTOR_TOPIC!r}; override with --descriptor-topic).",
    )
    parser.add_argument(
        "--descriptor-topic",
        default="",
        help=f"In-bag std_msgs/String descriptor topic to probe and read (default: {DEFAULT_DESCRIPTOR_TOPIC!r}).",
    )
    parser.add_argument("--record-leader-data", action="store_true", help="Keep leader joints in state.")
    parser.add_argument("--no-video", action="store_true", help="Disable video features in LeRobot dataset.")
    parser.add_argument(
        "--camera-transport",
        default="ffmpeg",
        choices=("auto", "image", "ffmpeg"),
        help="ffmpeg (default): FFMPEGPacket -> raw H.26x + per-topic CFR MP4 via ffmpeg -c:v copy. "
        "image: sensor_msgs/Image only. auto: detect from bag connections.",
    )
    args = parser.parse_args()

    cli_config = CliConfig(
        bag_input_path=args.bag_input,
        output_dataset_dir=args.output,
        codebase_version=args.version,
        single_task=args.single_task.strip(),
        episodes_file=args.episodes_file.strip(),
        fps=int(args.fps),
        descriptor_topic=(args.descriptor_topic or "").strip() or DEFAULT_DESCRIPTOR_TOPIC,
        descriptor_path=(args.descriptor_path or "").strip(),
        record_leader_data=bool(args.record_leader_data),
        use_videos=not args.no_video,
        camera_transport=str(args.camera_transport).strip().lower(),
    )

    if not CANDIDATE_CAMERA_TOPICS:
        logger.error("CANDIDATE_CAMERA_TOPICS is empty; edit script configuration.")
        sys.exit(1)

    main(cli_config)
