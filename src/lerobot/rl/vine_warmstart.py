"""Standalone VINE warm-start training utilities.

This module is deliberately separate from the generic TD3/SAC learner.  It
trains a VINE velocity field and the clipped-double-Q critics on the newly
collected warm-start dataset, then writes a normal LeRobot pretrained-model
directory that the existing online learner can consume with ``dataset=null``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import decode_video_frames
from lerobot.policies.factory import make_policy
from lerobot.policies.vine.modeling_vine import VinePolicy
from lerobot.utils.constants import ACTION, DONE, REWARD

log = logging.getLogger(__name__)
CATEGORIES = ("success", "near_success", "failure")


def _json_value(value: Any) -> Any:
    """Convert metadata/statistics values into JSON-compatible values."""

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def load_category_datasets(root: Path, repo_id: str) -> dict[str, LeRobotDataset]:
    """Load non-empty category datasets from a project-local root."""

    datasets: dict[str, LeRobotDataset] = {}
    for category in CATEGORIES:
        category_root = root / category
        if not category_root.is_dir():
            continue
        dataset = LeRobotDataset(f"{repo_id}_{category}", root=category_root)
        if dataset.meta.total_episodes > 0:
            datasets[category] = dataset
    if not datasets:
        raise FileNotFoundError(f"No non-empty LeRobot datasets found under {root}")
    return datasets


@dataclass(frozen=True)
class FrameRef:
    category: str
    global_index: int
    episode_index: int


class WarmstartTransitionDataset(Dataset):
    """Lazy `(state, action, reward, next_state, done)` view over categories."""

    def __init__(
        self,
        datasets: dict[str, LeRobotDataset],
        state_keys: list[str],
        action_dim: int,
        categories: tuple[str, ...] | None = None,
        *,
        preload: bool = False,
        frame_cache: dict[tuple[str, int], dict[str, Any]] | None = None,
    ):
        selected_categories = tuple(datasets) if categories is None else categories
        missing = [category for category in selected_categories if category not in datasets]
        if missing:
            raise KeyError(f"Requested warm-start categories are unavailable: {missing}")
        self.datasets = {category: datasets[category] for category in selected_categories}
        self.state_keys = state_keys
        self.action_dim = action_dim
        self.refs: list[FrameRef] = []
        for category, dataset in self.datasets.items():
            for episode_index, info in enumerate(dataset.meta.episodes):
                start = int(info["dataset_from_index"])
                end = int(info["dataset_to_index"])
                self.refs.extend(
                    FrameRef(category, global_index, episode_index)
                    for global_index in range(start, end)
                )
        if not self.refs:
            raise ValueError("Warm-start dataset has no frames")
        self._frame_cache = frame_cache if frame_cache is not None else {}
        self._batch_cache: dict[str, Any] | None = None
        if preload:
            self._preload_frames()
            self._build_batch_cache()

    def _preload_frames(self) -> None:
        """Decode each referenced video frame once and share it across phases.

        Random timestamp reads are expensive for inter-frame encoded MP4s. The
        warm-start dataset is static, so one sequential decode is cheaper than
        decoding the same frames on every training step.
        """

        missing_refs = [
            ref for ref in self.refs if (ref.category, ref.global_index) not in self._frame_cache
        ]
        if not missing_refs:
            return

        requests: dict[tuple[str, str], list[tuple[FrameRef, float]]] = {}
        rows: dict[tuple[str, int], dict[str, Any]] = {}
        for ref in missing_refs:
            dataset = self.datasets[ref.category]
            relative_index = (
                dataset.absolute_to_relative_idx.get(ref.global_index, ref.global_index)
                if dataset.absolute_to_relative_idx is not None
                else ref.global_index
            )
            row = dict(dataset.hf_dataset[relative_index])
            episode_index = int(row["episode_index"].item())
            task_index = int(row["task_index"].item())
            row["task"] = dataset.meta.tasks.iloc[task_index].name
            rows[(ref.category, ref.global_index)] = row
            for video_key in dataset.meta.video_keys:
                video_path = dataset.root / dataset.meta.get_video_file_path(episode_index, video_key)
                episode = dataset.meta.episodes[episode_index]
                timestamp = float(episode[f"videos/{video_key}/from_timestamp"]) + float(row["timestamp"])
                requests.setdefault((str(video_path), video_key), []).append((ref, timestamp))

        for (video_path, video_key), entries in requests.items():
            dataset = self.datasets[entries[0][0].category]
            frames = decode_video_frames(
                video_path,
                [timestamp for _, timestamp in entries],
                dataset.tolerance_s,
                dataset.video_backend,
            )
            for (ref, _), frame in zip(entries, frames, strict=True):
                rows[(ref.category, ref.global_index)][video_key] = frame

        self._frame_cache.update(rows)

    def _build_batch_cache(self) -> None:
        """Pack preloaded samples into contiguous tensors for fast slicing."""

        positions = {(ref.category, ref.global_index): index for index, ref in enumerate(self.refs)}
        state_tensors = {
            key: torch.stack(
                [self._frame_cache[(ref.category, ref.global_index)][key].float() for ref in self.refs]
            )
            for key in self.state_keys
        }
        actions = torch.stack(
            [
                self._frame_cache[(ref.category, ref.global_index)][ACTION]
                .float()
                .reshape(-1)[: self.action_dim]
                for ref in self.refs
            ]
        )
        rewards = torch.tensor(
            [
                self._scalar(
                    self._frame_cache[(ref.category, ref.global_index)].get(REWARD),
                    0.0,
                )
                for ref in self.refs
            ],
            dtype=torch.float32,
        )
        done = torch.tensor(
            [
                bool(
                    self._scalar(
                        self._frame_cache[(ref.category, ref.global_index)].get(DONE),
                        float(ref.global_index >= self.datasets[ref.category].meta.episodes[ref.episode_index]["dataset_to_index"] - 1),
                    )
                )
                for ref in self.refs
            ],
            # Dataset metadata stores terminal flags as bool, but the SAC
            # Bellman target performs arithmetic with this mask.
            dtype=torch.float32,
        )
        next_indices = torch.tensor(
            [
                positions.get((ref.category, ref.global_index + 1), index)
                for index, ref in enumerate(self.refs)
            ],
            dtype=torch.long,
        )
        self._batch_cache = {
            "state": state_tensors,
            "action": actions,
            "reward": rewards,
            "done": done,
            "next_indices": next_indices,
        }

    def __getitems__(self, indices: list[int]) -> dict[str, Any] | list[dict[str, Any]]:
        """Return an already-collated batch when preloaded tensors are available."""

        if self._batch_cache is None:
            return [self[index] for index in indices]
        batch_indices = torch.as_tensor(indices, dtype=torch.long)
        next_indices = self._batch_cache["next_indices"].index_select(0, batch_indices)
        return {
            "state": {
                key: values.index_select(0, batch_indices)
                for key, values in self._batch_cache["state"].items()
            },
            "action": self._batch_cache["action"].index_select(0, batch_indices),
            "reward": self._batch_cache["reward"].index_select(0, batch_indices),
            "next_state": {
                key: values.index_select(0, next_indices)
                for key, values in self._batch_cache["state"].items()
            },
            "done": self._batch_cache["done"].index_select(0, batch_indices),
        }

    def __len__(self) -> int:
        return len(self.refs)

    @staticmethod
    def _scalar(value: Any, default: float = 0.0) -> float:
        if value is None:
            return default
        if isinstance(value, torch.Tensor):
            return float(value.reshape(-1)[0].item())
        return float(np.asarray(value).reshape(-1)[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        ref = self.refs[index]
        dataset = self.datasets[ref.category]
        current = self._frame_cache.get((ref.category, ref.global_index))
        if current is None:
            current = dataset[ref.global_index]
        info = dataset.meta.episodes[ref.episode_index]
        end = int(info["dataset_to_index"])
        is_last = ref.global_index >= end - 1
        if is_last:
            next_item = current
        else:
            next_item = self._frame_cache.get((ref.category, ref.global_index + 1))
            if next_item is None:
                next_item = dataset[ref.global_index + 1]

        missing = [key for key in self.state_keys if key not in current]
        if missing:
            raise KeyError(f"Dataset frame is missing policy observation keys: {missing}")

        action = current[ACTION].float().reshape(-1)[: self.action_dim]
        reward = self._scalar(current.get(REWARD), 0.0)
        done = bool(self._scalar(current.get(DONE), float(is_last))) or is_last
        return {
            "state": {key: current[key].float() for key in self.state_keys},
            "action": action,
            "reward": torch.tensor(reward, dtype=torch.float32),
            "next_state": {key: next_item[key].float() for key in self.state_keys},
            "done": torch.tensor(float(done), dtype=torch.float32),
        }


def collate_transitions(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate lazy transitions while preserving observation dictionaries."""

    if isinstance(items, dict):
        return items
    state_keys = list(items[0]["state"])
    return {
        "state": {key: torch.stack([item["state"][key] for item in items]) for key in state_keys},
        "action": torch.stack([item["action"] for item in items]),
        "reward": torch.stack([item["reward"] for item in items]),
        "next_state": {
            key: torch.stack([item["next_state"][key] for item in items]) for key in state_keys
        },
        "done": torch.stack([item["done"] for item in items]),
    }


def flow_matching_bc_loss(policy: VinePolicy, observations: dict[str, Tensor], actions: Tensor) -> Tensor:
    """Compute the conditional flow-matching objective for demonstration actions."""

    action_dim = policy.actor.action_dim
    actions = actions[..., :action_dim].clamp(-policy.config.action_clip, policy.config.action_clip)
    observation_embedding = policy.actor.encoder(
        observations,
        detach=policy.shared_encoder,
    )
    noise = torch.randn_like(actions) * policy.config.flow_noise_std
    time_values = torch.rand(actions.shape[0], device=actions.device, dtype=actions.dtype)
    interpolated = (1.0 - time_values[:, None]) * noise + time_values[:, None] * actions
    target_velocity = actions - noise
    predicted_velocity = policy.actor.velocity_field.velocity(
        observation_embedding,
        interpolated,
        time_values,
    )
    return torch.nn.functional.mse_loss(predicted_velocity, target_velocity)


def _critic_batch(policy: VinePolicy, batch: dict[str, Any]) -> dict[str, Any]:
    return {
        ACTION: batch["action"][..., : policy.actor.action_dim],
        "reward": batch["reward"],
        "state": batch["state"],
        "next_state": batch["next_state"],
        "done": batch["done"],
    }


class MetricLogger:
    """Terminal, JSONL and optional WandB logging for the warm-start phase."""

    def __init__(self, output_dir: Path, config: Any, job_name: str):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.wandb = None
        wandb_cfg = getattr(config, "wandb", None)
        if wandb_cfg is not None and getattr(wandb_cfg, "enable", False):
            try:
                import wandb

                self.wandb = wandb.init(
                    project=getattr(wandb_cfg, "project", "lerobot"),
                    entity=getattr(wandb_cfg, "entity", None),
                    name=job_name,
                    dir=str(output_dir),
                    mode=getattr(wandb_cfg, "mode", None) or "online",
                    config={"phase": "warmstart"},
                )
            except ImportError:
                log.warning("WandB is enabled but not installed; continuing with terminal/JSONL logs")

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        payload = {"step": int(step), **{key: _json_value(value) for key, value in metrics.items()}}
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
        printable = " | ".join(
            f"{key}={value:.6f}" if isinstance(value, float) else f"{key}={value}"
            for key, value in metrics.items()
        )
        logging.info("[VINE WARMSTART] step=%d | %s", step, printable)
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def close(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()


def copy_actor_target(policy: VinePolicy) -> None:
    """Hard-copy the BC-trained actor before critic bootstrapping begins."""

    with torch.no_grad():
        policy.actor_target.load_state_dict(policy.actor.state_dict())


def soft_update_critic_target(policy: VinePolicy) -> None:
    """Polyak-update the critic target during critic warm-start training."""

    weight = float(policy.config.critic_target_update_weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("critic_target_update_weight must be between 0 and 1")
    with torch.no_grad():
        for target, online in zip(
            policy.critic_target.parameters(),
            policy.critic_ensemble.parameters(),
            strict=True,
        ):
            target.mul_(1.0 - weight).add_(online, alpha=weight)


def copy_target_networks(policy: VinePolicy) -> None:
    """Hard-copy all online networks before saving the warm-start checkpoint."""

    copy_actor_target(policy)
    with torch.no_grad():
        policy.critic_target.load_state_dict(policy.critic_ensemble.state_dict())
        if policy.config.num_discrete_actions is not None:
            policy.discrete_critic_target.load_state_dict(policy.discrete_critic.state_dict())


def _policy_optimizer(policy: VinePolicy, lr: float) -> torch.optim.Optimizer:
    params = [
        parameter
        for name, parameter in policy.actor.named_parameters()
        if not policy.shared_encoder or not name.startswith("encoder")
    ]
    return torch.optim.Adam(params, lr=lr)


def _cycle_loader(loader: DataLoader):
    """Yield batches forever without caching the full first pass in memory."""

    while True:
        yield from loader


def _warmstart_log_step(phase_step: int, *, bc_steps: int = 0) -> int:
    """Map a phase-local step to the monotonic step used by WandB and JSONL."""

    return int(bc_steps) + int(phase_step)


def save_warmstart_checkpoint(
    policy: VinePolicy,
    cfg: Any,
    output_dir: Path,
    *,
    bc_steps: int,
    critic_steps: int,
    manifest_path: Path | None = None,
    optimizer_actor: torch.optim.Optimizer | None = None,
    optimizer_critic: torch.optim.Optimizer | None = None,
) -> Path:
    """Save a normal pretrained model plus resumable phase metadata."""

    checkpoint_dir = output_dir / "pretrained_model"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(checkpoint_dir)
    torch.save(
        {
            "phase": "warmstart_complete",
            "bc_steps": int(bc_steps),
            "critic_steps": int(critic_steps),
            "optimizer_actor": optimizer_actor.state_dict() if optimizer_actor else None,
            "optimizer_critic": optimizer_critic.state_dict() if optimizer_critic else None,
        },
        output_dir / "warmstart_state.pt",
    )
    ready = {
        "status": "ready",
        "checkpoint": str(checkpoint_dir.resolve()),
        "bc_steps": int(bc_steps),
        "critic_steps": int(critic_steps),
        "manifest": str(manifest_path.resolve()) if manifest_path else None,
    }
    (output_dir / "warmstart_ready.json").write_text(json.dumps(ready, indent=2) + "\n", encoding="utf-8")
    return checkpoint_dir


def warmstart_policy(
    cfg: Any,
    dataset_root: Path,
    repo_id: str,
    output_dir: Path,
    *,
    bc_steps: int = 10_000,
    critic_steps: int = 10_000,
    batch_size: int = 256,
    bc_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    num_workers: int = 0,
    torch_num_threads: int = 1,
    manifest_path: Path | None = None,
    force: bool = False,
    log_every: int = 100,
) -> Path:
    """Run VINE BC and critic pretraining on the new warm-start dataset."""

    if bc_steps < 0 or critic_steps < 0:
        raise ValueError("bc_steps and critic_steps must be non-negative")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if torch_num_threads <= 0:
        raise ValueError("torch_num_threads must be positive")
    torch.set_num_threads(torch_num_threads)
    ready_path = output_dir / "warmstart_ready.json"
    if ready_path.is_file() and not force:
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        checkpoint = Path(ready["checkpoint"])
        if (checkpoint / "config.json").is_file():
            log.info("Warm-start checkpoint already exists: %s", checkpoint)
            return checkpoint

    datasets = load_category_datasets(dataset_root, repo_id)
    missing_categories = [category for category in CATEGORIES if category not in datasets]
    if missing_categories:
        raise FileNotFoundError(
            "VINE warm-start requires non-empty success, near_success and failure datasets; "
            f"missing: {missing_categories}"
        )
    ref_dataset = datasets["success"]
    state_keys = list(cfg.policy.input_features)
    action_dim = int(cfg.policy.output_features[ACTION].shape[0])
    frame_cache: dict[tuple[str, int], dict[str, Any]] = {}
    # Keep BC targets positive: failure actions remain available to the critic,
    # but are not imitated by the flow actor.
    bc_dataset = WarmstartTransitionDataset(
        datasets,
        state_keys,
        action_dim,
        categories=("success",),
        preload=True,
        frame_cache=frame_cache,
    )
    critic_dataset = WarmstartTransitionDataset(
        datasets,
        state_keys,
        action_dim,
        preload=True,
        frame_cache=frame_cache,
    )
    bc_loader = DataLoader(
        bc_dataset,
        batch_size=min(batch_size, len(bc_dataset)),
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_transitions,
        drop_last=False,
    )
    critic_loader = DataLoader(
        critic_dataset,
        batch_size=min(batch_size, len(critic_dataset)),
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_transitions,
        drop_last=False,
    )

    cfg.policy.pretrained_path = None
    policy = make_policy(cfg=cfg.policy, ds_meta=ref_dataset.meta)
    if not isinstance(policy, VinePolicy):
        raise TypeError(f"VINE warm-start requires VinePolicy, got {type(policy).__name__}")
    policy.train()
    device = next(policy.parameters()).device
    actor_optimizer = _policy_optimizer(policy, bc_lr)
    critic_optimizer = torch.optim.Adam(policy.critic_ensemble.parameters(), lr=critic_lr)
    logger = MetricLogger(output_dir, cfg, "vine_online_warmstart")
    bc_batches = _cycle_loader(bc_loader)
    critic_batches = _cycle_loader(critic_loader)

    try:
        for step in range(1, bc_steps + 1):
            batch = next(bc_batches)
            observations = {key: value.to(device) for key, value in batch["state"].items()}
            actions = batch["action"].to(device)
            loss = flow_matching_bc_loss(policy, observations, actions)
            actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), max_norm=40.0).item()
            actor_optimizer.step()
            if step == 1 or step % max(1, log_every) == 0 or step == bc_steps:
                logger.log(
                    _warmstart_log_step(step),
                    {
                        "warmstart/flow_bc_loss": float(loss.item()),
                        "warmstart/actor_grad_norm": float(grad_norm),
                    },
                )

        # Critic TD targets must follow the policy produced by Flow BC, not the
        # actor's random initialization from before BC training.
        copy_actor_target(policy)
        policy.actor_target.eval()
        for step in range(1, critic_steps + 1):
            batch = next(critic_batches)
            batch = {
                key: (
                    {obs_key: obs_value.to(device) for obs_key, obs_value in value.items()}
                    if isinstance(value, dict)
                    else value.to(device)
                )
                for key, value in batch.items()
            }
            critic_output = policy.forward(_critic_batch(policy, batch), model="critic")
            loss = critic_output["loss_critic"]
            critic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                policy.critic_ensemble.parameters(), max_norm=40.0
            ).item()
            critic_optimizer.step()
            # Allow terminal rewards to propagate through non-terminal
            # transitions instead of using a frozen random critic target.
            soft_update_critic_target(policy)
            if step == 1 or step % max(1, log_every) == 0 or step == critic_steps:
                logger.log(
                    _warmstart_log_step(step, bc_steps=bc_steps),
                    {
                        "warmstart/critic_loss": float(loss.item()),
                        "warmstart/q_predict": float(critic_output["q_predict"]),
                        "warmstart/critic_grad_norm": float(grad_norm),
                    },
                )

        copy_target_networks(policy)
        checkpoint = save_warmstart_checkpoint(
            policy,
            cfg,
            output_dir,
            bc_steps=bc_steps,
            critic_steps=critic_steps,
            manifest_path=manifest_path,
            optimizer_actor=actor_optimizer,
            optimizer_critic=critic_optimizer,
        )
        stats = {category: dataset.meta.stats for category, dataset in datasets.items()}
        (output_dir / "dataset_stats.json").write_text(
            json.dumps(_json_value(stats), indent=2) + "\n", encoding="utf-8"
        )
        return checkpoint
    finally:
        logger.close()


__all__ = [
    "CATEGORIES",
    "FrameRef",
    "WarmstartTransitionDataset",
    "collate_transitions",
    "copy_actor_target",
    "copy_target_networks",
    "flow_matching_bc_loss",
    "load_category_datasets",
    "save_warmstart_checkpoint",
    "soft_update_critic_target",
    "warmstart_policy",
]
