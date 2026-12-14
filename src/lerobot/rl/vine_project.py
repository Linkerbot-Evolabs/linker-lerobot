"""Standalone VINE Online project workflow.

The CLI owns the data boundary for the new VINE project.  It never points at
the existing Stage1/Stage2 datasets by default and it keeps data preparation,
warm-start pretraining, online handoff, Q evaluation, and real-robot inference
under one command surface.

Examples::

    python -m lerobot.rl.vine_project collect --config path/to/vine_online_project.json
    python -m lerobot.rl.vine_project review --config path/to/vine_online_project.json
    python -m lerobot.rl.vine_project split --config path/to/vine_online_project.json
    python -m lerobot.rl.vine_project preprocess --config path/to/vine_online_project.json
    python -m lerobot.rl.vine_project warmstart-online \
        --role learner --config path/to/vine_online_project.json
    python -m lerobot.rl.vine_project eval-q --config path/to/vine_online_project.json
    python -m lerobot.rl.vine_project infer --config path/to/vine_online_project.json

The example project config is not part of this public source snapshot. Use your
own copy, or obtain the legacy reproduction material from the private branch.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from lerobot.rl.portable_paths import resolve_local_path, resolve_training_paths
from lerobot.utils.constants import ACTION

log = logging.getLogger(__name__)
CATEGORIES = ("success", "near_success", "failure")
OLD_DATA_MARKERS = ("push_lego", "stage1", "stage2", "td3bc", "td3_offline", "td3_online")


def _json_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required project file does not exist: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_value(value), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


class VineProject:
    """Resolved project configuration and generated-file helpers."""

    def __init__(self, config_path: Path):
        self.config_path = config_path.expanduser().resolve()
        self.data = _read_json(self.config_path)
        self.project = self.data.get("project", {})
        self.train = resolve_training_paths(self.data.get("train", {}), self.config_path.parent.parent.parent)
        if not self.project or not self.train:
            raise ValueError("Project config must contain both 'project' and 'train' sections")

        self.root = resolve_local_path(
            self.project.get("root", "data/vine_online_project"), self.config_path.parent.parent.parent
        )
        self.raw_root = self._resolve_project_path(self.project.get("raw_root", "raw"))
        self.processed_root = self._resolve_project_path(self.project.get("processed_root", "processed"))
        self.manifest_root = self._resolve_project_path(self.project.get("manifest_root", "manifests"))
        self.checkpoint_root = self._resolve_project_path(self.project.get("checkpoint_root", "checkpoints"))
        self.report_root = self._resolve_project_path(self.project.get("report_root", "reports"))
        self.generated_root = self.root / "generated"
        self.repo_id = str(self.project.get("repo_id", "vine_online_project"))
        self.seed = int(self.project.get("split_seed", 1000))
        self.train_ratio = float(self.project.get("train_ratio", 0.8))
        if not 0.0 < self.train_ratio <= 1.0:
            raise ValueError("project.train_ratio must be in (0, 1]")
        self._validate_boundaries()

    def _resolve_project_path(self, value: str | os.PathLike[str]) -> Path:
        return resolve_local_path(value, self.root)

    def _validate_boundaries(self) -> None:
        for name, path in (
            ("raw_root", self.raw_root),
            ("processed_root", self.processed_root),
            ("manifest_root", self.manifest_root),
            ("checkpoint_root", self.checkpoint_root),
            ("report_root", self.report_root),
        ):
            if self.root != path and self.root not in path.parents:
                raise ValueError(f"{name} must remain inside the standalone VINE project root: {path}")
            lowered = str(path).lower()
            if any(marker in lowered for marker in OLD_DATA_MARKERS):
                raise ValueError(f"{name} points at a legacy Stage1/Stage2 path: {path}")

    @property
    def review_path(self) -> Path:
        return self.manifest_root / "review_decisions.json"

    @property
    def roi_path(self) -> Path:
        return self.manifest_root / "roi.json"

    @property
    def split_path(self) -> Path:
        return self.manifest_root / "split_manifest.json"

    @property
    def reset_pose_path(self) -> Path:
        """Standalone reset-pose record used by collection and online runs."""

        return self.manifest_root / "reset_pose.json"

    @property
    def warmstart_root(self) -> Path:
        return self.processed_root / "warmstart"

    @property
    def offline_test_root(self) -> Path:
        return self.processed_root / "offline_test"

    @property
    def warmstart_checkpoint(self) -> Path:
        return self.checkpoint_root / "warmstart" / "pretrained_model"

    @property
    def online_output_dir(self) -> Path:
        return self._resolve_project_path(self.project.get("online_output_dir", "outputs/online"))

    def load_reset_pose(self) -> list[float] | None:
        """Load a validated fixed reset pose without touching the source config."""

        if not self.reset_pose_path.is_file():
            return None
        data = _read_json(self.reset_pose_path)
        values = data.get("fixed_reset_joint_positions")
        if not isinstance(values, list) or not values:
            raise ValueError(
                f"Invalid reset pose manifest; expected a non-empty list: {self.reset_pose_path}"
            )
        pose = [float(value) for value in values]
        if not all(math.isfinite(value) for value in pose):
            raise ValueError(f"Reset pose contains non-finite values: {self.reset_pose_path}")
        return pose

    def apply_reset_pose(self, config: dict[str, Any]) -> dict[str, Any]:
        """Inject the project reset pose into a generated train/env config."""

        pose = self.load_reset_pose()
        if pose is None:
            return config
        env = config.setdefault("env", {})
        processor = env.get("processor")
        if not isinstance(processor, dict):
            processor = {}
            env["processor"] = processor
        reset = processor.get("reset")
        if not isinstance(reset, dict):
            reset = {}
            processor["reset"] = reset
        reset["fixed_reset_joint_positions"] = pose
        return config

    def generated_train_config(self, *, checkpoint: Path | None = None) -> Path:
        """Write a parser-compatible TrainRLServerPipelineConfig JSON."""

        config = json.loads(json.dumps(self.train))
        config["dataset"] = None
        config["output_dir"] = str(self.online_output_dir)
        config["job_name"] = str(config.get("job_name", "vine_online"))
        config.setdefault("policy", {})["offline_only"] = False
        if checkpoint is not None:
            config["policy"]["pretrained_path"] = str(checkpoint.resolve())
        self.apply_reset_pose(config)
        self.generated_root.mkdir(parents=True, exist_ok=True)
        path = self.generated_root / ("online_train_config.json" if checkpoint else "train_config.json")
        _write_json(path, config)
        return path

    def train_config(self, *, checkpoint: Path | None = None):
        # Draccus choice registries are populated by these side-effect imports,
        # just like the existing learner/actor entry points do at module load.
        from lerobot.cameras import opencv  # noqa: F401
        from lerobot import envs  # noqa: F401
        from lerobot.robots import so100_follower  # noqa: F401
        from lerobot.teleoperators import gamepad  # noqa: F401
        from lerobot.policies.vine.configuration_vine import VineConfig  # noqa: F401
        from lerobot.configs.train import TrainRLServerPipelineConfig

        return TrainRLServerPipelineConfig.from_pretrained(self.generated_train_config(checkpoint=checkpoint))


def load_decisions(path: Path) -> dict[str, dict[int, str]]:
    decisions: dict[str, dict[int, str]] = {category: {} for category in CATEGORIES}
    if not path.is_file():
        return decisions
    data = _read_json(path)
    for category in CATEGORIES:
        decisions[category] = {int(key): str(value) for key, value in data.get(category, {}).items()}
    return decisions


def build_split_manifest(
    episode_counts: dict[str, int],
    decisions: dict[str, dict[int, str]] | None = None,
    *,
    train_ratio: float = 0.8,
    seed: int = 1000,
    source_root: str | None = None,
    repo_id: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic, episode-level, category-stratified split."""

    if not 0.0 < train_ratio <= 1.0:
        raise ValueError("train_ratio must be in (0, 1]")
    decisions = decisions or {category: {} for category in CATEGORIES}
    assigned: dict[str, list[dict[str, Any]]] = {category: [] for category in CATEGORIES}
    for source_category in CATEGORIES:
        count = int(episode_counts.get(source_category, 0))
        for episode_index in range(count):
            decision = decisions.get(source_category, {}).get(episode_index, "keep")
            if decision == "delete":
                continue
            target_category = source_category
            if decision.startswith("move:"):
                target_category = decision.split(":", 1)[1]
            if target_category not in CATEGORIES:
                raise ValueError(f"Invalid review move target: {target_category}")
            assigned[target_category].append(
                {
                    "source_category": source_category,
                    "source_episode_index": episode_index,
                    "category": target_category,
                }
            )

    insufficient_categories = [category for category in CATEGORIES if len(assigned[category]) < 2]
    if insufficient_categories:
        counts = {category: len(assigned[category]) for category in CATEGORIES}
        raise ValueError(
            "Each VINE category needs at least two kept episodes to create a holdout test set; "
            f"got {counts}, insufficient: {insufficient_categories}"
        )

    rng = random.Random(seed)
    episodes: list[dict[str, Any]] = []
    for category in CATEGORIES:
        candidates = assigned[category]
        rng.shuffle(candidates)
        # Split complete episodes to prevent adjacent-frame leakage.  The
        # rounded count is the closest episode-level approximation to the
        # requested test fraction; at least one episode remains held out.
        test_ratio = 1.0 - train_ratio
        test_count = max(1, int(round(len(candidates) * test_ratio)))
        test_count = min(len(candidates) - 1, test_count)
        train_count = len(candidates) - test_count
        for index, item in enumerate(candidates):
            item = dict(item)
            item["split"] = "warmstart" if index < train_count else "offline_test"
            episodes.append(item)

    if not episodes:
        raise ValueError("No episodes remain after applying review decisions")
    return {
        "version": 1,
        "source_root": source_root,
        "repo_id": repo_id,
        "train_ratio": train_ratio,
        "seed": seed,
        "episodes": episodes,
    }


def _dataset_counts(root: Path) -> dict[str, int]:
    # Read total_episodes straight from info.json.  An empty category only
    # has info.json (tasks.parquet/stats.json are never written for zero
    # episodes), and constructing a LeRobotDataset for it fails to load —
    # which may even reach out to the Hub from the error path.
    counts: dict[str, int] = {}
    for category in CATEGORIES:
        info_path = root / category / "meta" / "info.json"
        count = 0
        if info_path.is_file():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
                count = int(info.get("total_episodes", 0))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                count = 0
        counts[category] = count
    return counts


def _run(command: list[str], *, dry_run: bool = False) -> None:
    log.info("Running: %s", " ".join(command))
    if dry_run:
        return
    subprocess.run(command, check=True)


def command_collect(project: VineProject, args: argparse.Namespace) -> None:
    collection = project.data.get("collection", {})
    if getattr(args, "calibrate_reset", False):
        command_calibrate_reset(project, argparse.Namespace(dry_run=args.dry_run))
    env_config = json.loads(json.dumps(project.train.get("env", {})))
    # GymManipulatorConfig.env is typed as the concrete HILSerlRobotEnvConfig,
    # so draccus rejects the "type" discriminator that the trainer's polymorphic
    # EnvConfig field requires. Strip it from the record payload (mirrors the
    # config.pop("type") pattern in configs/policies.py).
    env_config.pop("type", None)
    project.apply_reset_pose({"env": env_config})
    # Keep raw recordings at the camera's native resolution.  ROI selection
    # and the policy's 128x128 resize are applied later by `preprocess` and by
    # the train/online configs respectively; applying them during collection
    # would make the raw data impossible to re-crop accurately.
    processor = env_config.get("processor")
    if isinstance(processor, dict):
        processor["image_preprocessing"] = None
    record_config = {
        "env": env_config,
        "dataset": {
            "repo_id": project.repo_id,
            "task": collection.get("task", project.train.get("env", {}).get("task", "")),
            "root": str(project.raw_root),
            "num_episodes_to_record": int(collection.get("num_episodes", 20)),
            "replay_episode": None,
            "push_to_hub": False,
        },
        "mode": "record",
        "device": str(collection.get("device", project.train.get("policy", {}).get("device", "cpu"))),
    }
    path = project.generated_root / "record_config.json"
    _write_json(path, record_config)
    if args.dry_run:
        print(json.dumps(record_config, indent=2))
        return
    before = _dataset_counts(project.raw_root)
    try:
        _run([sys.executable, "-m", "lerobot.rl.gym_manipulator", "--config_path", str(path)])
    except subprocess.CalledProcessError as exc:
        # The recorder can abort during process teardown ("FATAL: exception not
        # rethrown" from pyav/SVT/OpenCV at interpreter shutdown) after every
        # episode was already flushed to disk.  Distinguish that from a real
        # collection failure instead of surfacing a misleading error.
        after = _dataset_counts(project.raw_root)
        if any(after.get(category, 0) > before.get(category, 0) for category in CATEGORIES):
            print(
                "[WARN] The recording process crashed during shutdown, but the newly "
                f"recorded episodes are already saved ({exc.returncode}). Treating the "
                "session as successful; review the raw data before continuing."
            )
            return
        raise


def command_calibrate_reset(project: VineProject, args: argparse.Namespace) -> None:
    """Interactively set and persist the initial joint pose for this project."""

    env_config = json.loads(json.dumps(project.train.get("env", {})))
    processor = env_config.setdefault("processor", {})
    inverse_kinematics = processor.get("inverse_kinematics")
    if not isinstance(inverse_kinematics, dict):
        raise ValueError(
            "VINE reset calibration requires train.env.processor.inverse_kinematics "
            "with a valid URDF and target_frame_name"
        )
    urdf_path = inverse_kinematics.get("urdf_path")
    target_frame_name = inverse_kinematics.get("target_frame_name")
    if not urdf_path or not target_frame_name:
        raise ValueError("Reset calibration requires both urdf_path and target_frame_name")
    reset_config = processor.get("reset")
    if not isinstance(reset_config, dict):
        reset_config = {}
        processor["reset"] = reset_config
    existing_pose = project.load_reset_pose()
    if existing_pose is not None:
        reset_config["fixed_reset_joint_positions"] = existing_pose

    generated_config = project.generated_root / "reset_position_config.json"
    _write_json(generated_config, {"env": env_config})
    command = [
        sys.executable,
        "-m",
        "lerobot.rl.set_reset_position",
        "--config_path",
        str(generated_config),
    ]
    if args.dry_run:
        print(" ".join(command))
        print(f"reset pose manifest: {project.reset_pose_path}")
        return

    if not Path(str(urdf_path)).expanduser().is_file():
        raise FileNotFoundError(f"Reset calibration URDF does not exist: {urdf_path}")

    print("重新标定初始位姿即将连接机械臂。确认机械臂、手柄和急停均处于安全状态后按回车继续。")
    input()
    _run(command)

    updated_config = _read_json(generated_config)
    pose = updated_config.get("env", {}).get("processor", {}).get("reset", {}).get(
        "fixed_reset_joint_positions"
    )
    if not isinstance(pose, list) or not pose:
        raise RuntimeError("reset_position.py did not produce fixed_reset_joint_positions")
    validated_pose = [float(value) for value in pose]
    if not all(math.isfinite(value) for value in validated_pose):
        raise RuntimeError("reset_position.py produced a non-finite reset pose")
    _write_json(
        project.reset_pose_path,
        {
            "version": 1,
            "fixed_reset_joint_positions": validated_pose,
            "source": "lerobot.rl.set_reset_position",
        },
    )
    print(f"初始位姿已保存: {project.reset_pose_path}")


def command_review(project: VineProject, args: argparse.Namespace) -> None:
    project.manifest_root.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print(f"review root: {project.raw_root}")
        print("pygame review window: enabled")
        return
    from lerobot.rl.review_dataset import Reviewer

    Reviewer(project.raw_root, project.repo_id).run()
    # The existing reviewer writes manifests alongside raw data.  Copy only
    # the generated manifests into the new project manifest directory.
    for name in ("review_decisions.json", "roi.json"):
        source = project.raw_root / name
        if source.is_file() and source != project.manifest_root / name:
            shutil.copy2(source, project.manifest_root / name)


def command_split(project: VineProject, args: argparse.Namespace) -> None:
    counts = _dataset_counts(project.raw_root)
    manifest = build_split_manifest(
        counts,
        load_decisions(project.review_path),
        train_ratio=project.train_ratio,
        seed=project.seed,
        source_root=str(project.raw_root),
        repo_id=project.repo_id,
    )
    _write_json(project.split_path, manifest)
    split_counts = {
        split: sum(item["split"] == split for item in manifest["episodes"])
        for split in ("warmstart", "offline_test")
    }
    print(f"Wrote {project.split_path}")
    print(f"Episodes: warmstart={split_counts['warmstart']} offline_test={split_counts['offline_test']}")


def _load_roi(
    path: Path, configured_resize: tuple[int, int]
) -> tuple[dict[str, tuple[int, int, int, int]], tuple[int, int]]:
    if not path.is_file():
        return {}, configured_resize
    data = _read_json(path)
    crop = {
        key: tuple(int(value) for value in values)
        for key, values in data.get("crop_params_dict", {}).items()
    }
    resize_values = data.get("resize_size", configured_resize)
    return crop, (int(resize_values[0]), int(resize_values[1]))


def command_preprocess(project: VineProject, args: argparse.Namespace) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.rl.preprocess_dataset import _copy_episode, _new_features

    if not project.split_path.is_file():
        raise FileNotFoundError(f"Run split first: {project.split_path}")
    manifest = _read_json(project.split_path)
    from lerobot.rl.preprocess_dataset import _load_roi as load_roi

    configured_resize = tuple(project.project.get("resize", [128, 128]))
    crop_params, resize_size = _load_roi(project.roi_path, configured_resize)
    # Match the existing preprocessor's ROI fallback semantics when the ROI was
    # created in raw/ by the reviewer instead of manifests/.
    if not crop_params and (project.raw_root / "roi.json").is_file():
        crop_params, resize_size = load_roi(project.raw_root / "roi.json")
        crop_params = crop_params or {}
        resize_size = resize_size or configured_resize

    source_datasets = {}
    for category in CATEGORIES:
        category_root = project.raw_root / category
        if not (category_root / "meta" / "info.json").is_file():
            continue
        try:
            dataset = LeRobotDataset(f"{project.repo_id}_{category}", root=category_root)
        except (OSError, ValueError):
            # An empty category only has info.json and cannot be loaded; it
            # has no episodes to preprocess either way.
            continue
        if dataset.meta.total_episodes:
            source_datasets[category] = dataset
    if not source_datasets:
        raise FileNotFoundError(f"No raw datasets under {project.raw_root}")

    reference = next(iter(source_datasets.values()))
    image_keys = list(reference.meta.camera_keys)
    features = _new_features(reference, image_keys, *resize_size)
    copy_keys = [key for key in features if key not in image_keys]
    for split, destination_root in (
        ("warmstart", project.warmstart_root),
        ("offline_test", project.offline_test_root),
    ):
        if destination_root.exists():
            if not args.force:
                raise FileExistsError(f"Generated output exists; use --force to rebuild: {destination_root}")
            shutil.rmtree(destination_root)
        destination_root.mkdir(parents=True, exist_ok=True)
        for category in CATEGORIES:
            items = [
                item
                for item in manifest["episodes"]
                if item["split"] == split and item["category"] == category
            ]
            if not items:
                continue
            destination = destination_root / category
            output_dataset = LeRobotDataset.create(
                f"{project.repo_id}_{split}_{category}",
                reference.fps,
                root=destination,
                use_videos=True,
                image_writer_threads=int(project.project.get("image_writer_threads", 2)),
                image_writer_processes=0,
                features=features,
            )
            for item in items:
                source_category = item["source_category"]
                source_episode = int(item["source_episode_index"])
                source = source_datasets[source_category]
                task_map = {
                    int(index): task
                    for task, index in source.meta.tasks["task_index"].items()
                }
                _copy_episode(
                    source,
                    source_episode,
                    output_dataset,
                    image_keys,
                    copy_keys,
                    crop_params,
                    resize_size,
                    task_map,
                )
            output_dataset.stop_image_writer()
            output_dataset.finalize()
        _write_json(
            destination_root / "processed_manifest.json",
            {
                "split": split,
                "source_manifest": str(project.split_path.resolve()),
                "resize": list(resize_size),
            },
        )
    print(f"Processed warmstart dataset: {project.warmstart_root}")
    print(f"Processed offline test dataset: {project.offline_test_root}")


def _load_train_cfg(project: VineProject, checkpoint: Path | None = None):
    return project.train_config(checkpoint=checkpoint)


def _resolve_checkpoint(project: VineProject, value: str | None) -> Path:
    checkpoint = Path(value).expanduser() if value else project.warmstart_checkpoint
    checkpoint = checkpoint.resolve()
    if project.root != checkpoint and project.root not in checkpoint.parents:
        raise ValueError(f"Checkpoint must belong to the standalone VINE project root: {checkpoint}")
    if any(marker in str(checkpoint).lower() for marker in OLD_DATA_MARKERS):
        raise ValueError(f"Refusing to load a legacy Stage1/Stage2 checkpoint: {checkpoint}")
    if (checkpoint / "pretrained_model" / "config.json").is_file():
        checkpoint = checkpoint / "pretrained_model"
    if not (checkpoint / "config.json").is_file() or not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"Invalid pretrained_model checkpoint: {checkpoint}")
    return checkpoint


def _save_offline_q_plots(rows: list[dict[str, Any]], report_root: Path) -> dict[str, str]:
    """Write compact Q-value plots without making plotting a runtime requirement."""

    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib is not installed; skipping offline Q plots")
        return {}

    plot_root = report_root / "plots"
    plot_root.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["category"], row["episode_index"]), []).append(row)

    # One subplot per episode (mirrors the TD3+BC --stage eval style).  Each
    # subplot overlays Q-demo (solid) and Q-policy (dashed) over the frames,
    # colored by category.
    episodes = sorted(grouped)
    n_episodes = len(episodes)
    cols = min(3, n_episodes)
    plot_rows = (n_episodes + cols - 1) // cols
    # sharey keeps the y-axis range identical across subplots so episodes are
    # directly comparable (auto-scaling per subplot is visually misleading).
    fig, axes = plt.subplots(
        plot_rows, cols, figsize=(5 * cols, 3.5 * plot_rows), squeeze=False, sharey=True
    )
    fig.suptitle("Offline test Q-values per episode", fontsize=14)
    category_colors = {
        "success": "#2ecc71",
        "near_success": "#f1c40f",
        "failure": "#e74c3c",
    }
    for index, (category, episode_index) in enumerate(episodes):
        ax = axes[index // cols][index % cols]
        episode_rows = sorted(grouped[(category, episode_index)], key=lambda r: r["frame_index"])
        xs = [row["frame_index"] for row in episode_rows]
        color = category_colors.get(category, "#3498db")
        ax.plot(xs, [row["q_demo"] for row in episode_rows], color=color, linewidth=1.2)
        ax.plot(
            xs,
            [row["q_policy"] for row in episode_rows],
            color=color,
            linewidth=1.2,
            linestyle="--",
        )
        ax.set_title(f"{category}/ep{episode_index}", fontsize=10)
        ax.set_xlabel("Frame", fontsize=8)
        ax.set_ylabel("Q-min", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
    for index in range(n_episodes, plot_rows * cols):
        axes[index // cols][index % cols].set_visible(False)
    if n_episodes:
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, ["Q-demo", "Q-policy"], loc="lower right", fontsize=8)
    path = plot_root / "q_over_time.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts["q_over_time"] = str(path.resolve())

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter([row["q_demo"] for row in rows], [row["q_policy"] for row in rows], alpha=0.65)
    ax.set_xlabel("Q-demo")
    ax.set_ylabel("Q-policy")
    ax.set_title("Demonstration versus policy Q-min")
    ax.grid(True, alpha=0.25)
    # Both axes are Q-values on the same scale: use one identical range so the
    # diagonal (demo == policy) is meaningful and not distorted by scaling.
    q_values = [row["q_demo"] for row in rows] + [row["q_policy"] for row in rows]
    q_lo, q_hi = min(q_values), max(q_values)
    margin = max(0.05, (q_hi - q_lo) * 0.05)
    ax.set_xlim(q_lo - margin, q_hi + margin)
    ax.set_ylim(q_lo - margin, q_hi + margin)
    ax.set_aspect("equal", adjustable="box")
    path = plot_root / "q_demo_vs_policy.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    artifacts["q_demo_vs_policy"] = str(path.resolve())
    return artifacts


def command_warmstart_online(project: VineProject, args: argparse.Namespace) -> None:
    from lerobot.rl.vine_warmstart import warmstart_policy

    ready_path = project.checkpoint_root / "warmstart" / "warmstart_ready.json"
    checkpoint: Path
    if args.role == "learner" and project.data.get("train", {}).get("resume"):
        # Continue the existing online run: the learner's handle_resume_logic
        # restores weights, optimizer/step state and the online replay buffer
        # from output_dir/checkpoints/last, so no warm-start is involved.
        online_config = project.generated_train_config()
        if args.dry_run or args.no_launch:
            print(f"Resume online run from last checkpoint; config: {online_config}")
            return
        _run([sys.executable, "-m", "lerobot.rl.learner", "--config_path", str(online_config)])
        return
    if args.role == "learner" and not args.dry_run:
        # Fail fast with an actionable message instead of letting the learner
        # crash on the cryptic "Output directory ... already exists".
        last_state = (
            project.online_output_dir
            / "checkpoints"
            / "last"
            / "training_state"
            / "training_step.json"
        )
        if last_state.is_file():
            try:
                step = _read_json(last_state).get("step", "?")
            except ValueError:
                step = "?"
            raise FileExistsError(
                f"检测到已有 online 训练（{last_state.parent.parent}，最后步数 {step}）。"
                "请设置 train.resume=true 续训（交互式: configure → 续训问答选 y），"
                "或修改 project.online_output_dir 新开一轮。"
            )
    if args.role == "learner" and getattr(args, "pretrained", None):
        # Skip warm-start entirely and launch the online learner from an
        # existing checkpoint (e.g. an earlier warmstart or a previously
        # trained online policy).
        checkpoint = _resolve_checkpoint(project, args.pretrained)
        online_config = project.generated_train_config(checkpoint=checkpoint)
        if args.dry_run or args.no_launch:
            print(f"Skip warmstart; online from checkpoint: {checkpoint}")
            print(f"Online config: {online_config}")
            return
        _run([sys.executable, "-m", "lerobot.rl.learner", "--config_path", str(online_config)])
        return
    if args.dry_run:
        project.train_config()
        print(f"warmstart dataset: {project.warmstart_root}")
        print(f"warmstart checkpoint: {project.checkpoint_root / 'warmstart'}")
        print(f"role: {args.role}")
        if getattr(args, "pretrained", None):
            print(f"Skip warmstart; actor from checkpoint: {_resolve_checkpoint(project, args.pretrained)}")
        return
    if args.role == "learner":
        if not project.warmstart_root.is_dir():
            raise FileNotFoundError(f"Run preprocess first: {project.warmstart_root}")
        train_cfg = _load_train_cfg(project)
        warm_cfg = project.data.get("warmstart", {})
        checkpoint = warmstart_policy(
            train_cfg,
            project.warmstart_root,
            project.repo_id + "_warmstart",
            project.checkpoint_root / "warmstart",
            bc_steps=int(warm_cfg.get("bc_steps", 10_000)),
            critic_steps=int(warm_cfg.get("critic_steps", 10_000)),
            batch_size=int(warm_cfg.get("batch_size", 256)),
            bc_lr=float(warm_cfg.get("bc_lr", 3e-4)),
            critic_lr=float(warm_cfg.get("critic_lr", 3e-4)),
            num_workers=int(warm_cfg.get("num_workers", 0)),
            torch_num_threads=int(warm_cfg.get("torch_num_threads", 1)),
            manifest_path=project.split_path,
            force=args.force,
            log_every=int(warm_cfg.get("log_every", 100)),
        )
        online_config = project.generated_train_config(checkpoint=checkpoint)
        if args.no_launch:
            print(f"Warm-start checkpoint ready: {checkpoint}")
            print(f"Online config: {online_config}")
            return
        _run([sys.executable, "-m", "lerobot.rl.learner", "--config_path", str(online_config)])
        return

    if getattr(args, "pretrained", None):
        # The learner skips warm-start; connect to it with the same checkpoint.
        # The actor's gRPC client retries until the learner service is up.
        checkpoint = _resolve_checkpoint(project, args.pretrained)
    else:
        deadline = time.monotonic() + float(args.wait_timeout)
        while not ready_path.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for learner warm-start marker: {ready_path}")
            time.sleep(1.0)
        ready = _read_json(ready_path)
        checkpoint = _resolve_checkpoint(project, ready.get("checkpoint"))
    online_config = project.generated_train_config(checkpoint=checkpoint)
    if args.no_launch:
        print(f"Warm-start checkpoint: {checkpoint}")
        print(f"Online actor config: {online_config}")
        return
    print("真实机械臂 Actor 即将启动，确认急停可用后按回车继续，Ctrl+C 退出。")
    input()
    _run([sys.executable, "-m", "lerobot.rl.actor", "--config_path", str(online_config)])


def command_eval_q(project: VineProject, args: argparse.Namespace) -> None:
    from lerobot.rl.vine_warmstart import load_category_datasets
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.vine.configuration_vine import VineConfig
    from lerobot.policies.vine.modeling_vine import VinePolicy

    checkpoint = _resolve_checkpoint(project, args.checkpoint)
    datasets = load_category_datasets(project.offline_test_root, project.repo_id + "_offline_test")
    checkpoint_config = PreTrainedConfig.from_pretrained(checkpoint)
    if not isinstance(checkpoint_config, VineConfig):
        raise TypeError(
            "Offline Q evaluation requires a VINE checkpoint, "
            f"got {type(checkpoint_config).__name__}"
        )
    requested_device = args.device or checkpoint_config.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        log.warning("Checkpoint requests %s but CUDA is unavailable; evaluating on CPU", requested_device)
        requested_device = "cpu"
    checkpoint_config.device = requested_device
    checkpoint_config.storage_device = requested_device
    policy = VinePolicy.from_pretrained(checkpoint, config=checkpoint_config)
    policy.eval()
    device = next(policy.parameters()).device
    action_dim = policy.actor.action_dim
    rows: list[dict[str, Any]] = []
    policy.set_flow_seed(int(args.seed))
    with torch.inference_mode():
        for category, dataset in datasets.items():
            for episode_index, info in enumerate(dataset.meta.episodes):
                start = int(info["dataset_from_index"])
                end = int(info["dataset_to_index"])
                for global_index in range(start, end):
                    item = dataset[global_index]
                    observations = {
                        key: item[key].float().unsqueeze(0).to(device)
                        for key in policy.config.input_features
                    }
                    demo_action = item[ACTION].float().reshape(1, -1)[..., :action_dim].to(device)
                    policy_action = policy.actor(
                        observations,
                        generator=policy.flow_generator,
                    )
                    _, q_demo_heads = policy.critic_forward(observations, demo_action)
                    _, q_policy_heads = policy.critic_forward(observations, policy_action)
                    rows.append(
                        {
                            "category": category,
                            "episode_index": episode_index,
                            "frame_index": global_index - start,
                            "q_demo": float(q_demo_heads[:, 0].min().item()),
                            "q_policy": float(q_policy_heads[:, 0].min().item()),
                            "q_demo_heads": [float(value) for value in q_demo_heads[:, 0].tolist()],
                            "q_policy_heads": [float(value) for value in q_policy_heads[:, 0].tolist()],
                        }
                    )
    if not rows:
        raise ValueError("Offline test dataset contains no frames")
    project.report_root.mkdir(parents=True, exist_ok=True)
    json_path = project.report_root / "offline_q.json"
    csv_path = project.report_root / "offline_q.csv"
    summary = {
        "checkpoint": str(checkpoint),
        "flow_sampling": "fixed_seed",
        "flow_seed": int(args.seed),
        "num_frames": len(rows),
        "q_demo_mean": sum(row["q_demo"] for row in rows) / len(rows),
        "q_policy_mean": sum(row["q_policy"] for row in rows) / len(rows),
        "per_category": {
            category: {
                "frames": sum(row["category"] == category for row in rows),
                "q_demo_mean": sum(row["q_demo"] for row in rows if row["category"] == category)
                / max(1, sum(row["category"] == category for row in rows)),
                "q_policy_mean": sum(row["q_policy"] for row in rows if row["category"] == category)
                / max(1, sum(row["category"] == category for row in rows)),
            }
            for category in CATEGORIES
        },
    }
    summary["plots"] = _save_offline_q_plots(rows, project.report_root)
    _write_json(json_path, {"summary": summary, "frames": rows})
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write("category,episode_index,frame_index,q_demo,q_policy\n")
        for row in rows:
            handle.write(
                f"{row['category']},{row['episode_index']},{row['frame_index']},"
                f"{row['q_demo']:.8f},{row['q_policy']:.8f}\n"
            )
    print(f"Offline Q report: {json_path}")
    print(
        f"Frames: {len(rows)} | Q_demo mean={summary['q_demo_mean']:.6f} | "
        f"Q_policy mean={summary['q_policy_mean']:.6f}"
    )


def command_infer(project: VineProject, args: argparse.Namespace) -> None:
    checkpoint = (
        _resolve_checkpoint(project, args.checkpoint)
        if args.checkpoint or not args.dry_run
        else project.warmstart_checkpoint
    )
    config_path = project.generated_train_config(checkpoint=checkpoint)
    command = [
        sys.executable,
        "-m",
        "lerobot.rl.eval_policy",
        "--config_path",
        str(config_path),
        "--checkpoint_path",
        str(checkpoint),
        "--num_episodes",
        str(args.num_episodes),
        "--output_dir",
        str(project.report_root / "inference"),
        "--run_name",
        args.run_name,
        "--flow_seed",
        str(getattr(args, "flow_seed", 1000)),
    ]
    if args.dry_run:
        print(" ".join(command))
        return
    print(
        "真实机械臂固定 flow seed 推理即将启动（外部探索噪声关闭），"
        "确认急停可用后按回车继续，Ctrl+C 退出。"
    )
    input()
    _run(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone VINE Online project workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--config", type=Path, required=True, help="Standalone VINE project JSON")

    collect = subparsers.add_parser("collect", help="Collect labelled raw episodes")
    add_config(collect)
    collect.add_argument(
        "--calibrate-reset",
        action="store_true",
        help="Recalibrate and save the initial pose before recording episodes",
    )
    collect.add_argument("--dry-run", action="store_true")

    calibrate_reset = subparsers.add_parser(
        "calibrate-reset", help="Interactively recalibrate the project's initial reset pose"
    )
    add_config(calibrate_reset)
    calibrate_reset.add_argument("--dry-run", action="store_true")

    review = subparsers.add_parser("review", help="Open interactive episode/ROI review")
    add_config(review)
    review.add_argument("--dry-run", action="store_true")

    split = subparsers.add_parser("split", help="Create deterministic train/test episode manifest")
    add_config(split)

    preprocess = subparsers.add_parser("preprocess", help="Crop/resize and materialize both datasets")
    add_config(preprocess)
    preprocess.add_argument("--force", action="store_true", help="Replace generated processed outputs only")

    warmstart = subparsers.add_parser("warmstart-online", help="Warm-start VINE, then launch learner/actor")
    add_config(warmstart)
    warmstart.add_argument("--role", choices=("learner", "actor"), required=True)
    warmstart.add_argument(
        "--pretrained",
        default=None,
        help="Skip warm-start and launch the online learner directly from this checkpoint",
    )
    warmstart.add_argument("--force", action="store_true")
    warmstart.add_argument("--no-launch", action="store_true")
    warmstart.add_argument("--dry-run", action="store_true")
    warmstart.add_argument("--wait-timeout", type=float, default=3600.0)

    eval_q = subparsers.add_parser("eval-q", help="Evaluate demo and policy Q on offline test data")
    add_config(eval_q)
    eval_q.add_argument("--checkpoint", default=None)
    eval_q.add_argument("--seed", type=int, default=1000)
    eval_q.add_argument("--device", default=None)

    infer = subparsers.add_parser("infer", help="Run deterministic real-robot inference")
    add_config(infer)
    infer.add_argument("--checkpoint", default=None)
    infer.add_argument("--num-episodes", type=int, default=20)
    infer.add_argument("--run-name", default="vine_online")
    infer.add_argument("--flow-seed", type=int, default=1000)
    infer.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    project = VineProject(args.config)
    if args.command == "collect":
        command_collect(project, args)
    elif args.command == "calibrate-reset":
        command_calibrate_reset(project, args)
    elif args.command == "review":
        command_review(project, args)
    elif args.command == "split":
        command_split(project, args)
    elif args.command == "preprocess":
        command_preprocess(project, args)
    elif args.command == "warmstart-online":
        command_warmstart_online(project, args)
    elif args.command == "eval-q":
        command_eval_q(project, args)
    elif args.command == "infer":
        command_infer(project, args)
    else:  # pragma: no cover - argparse enforces the command choices.
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CATEGORIES",
    "VineProject",
    "build_split_manifest",
    "build_parser",
    "main",
]
