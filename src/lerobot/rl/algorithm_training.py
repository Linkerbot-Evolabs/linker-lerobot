"""Algorithm-based RL execution alongside the existing SAC/VINE workflows."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from lerobot.common.train_utils import load_training_state
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.rl.algorithms.factory import make_algorithm
from lerobot.rl.data_sources.data_mixer import OnlineOfflineMixer
from lerobot.rl.trainer import RLTrainer
from lerobot.transport.utils import state_to_bytes
from lerobot.utils.constants import ALGORITHM_DIR, TRAINING_STATE_DIR
from lerobot.utils.device_utils import get_safe_torch_device


def make_algorithm_processors(policy_config):
    """Restore checkpoint normalization and honor the current execution device."""
    return make_pre_post_processors(
        policy_config,
        pretrained_path=policy_config.pretrained_path,
        dataset_stats=policy_config.dataset_stats,
        preprocessor_overrides={"device_processor": {"device": policy_config.device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )


def select_algorithm_action(policy, observation, preprocessor, postprocessor):
    """Apply the GaussianActor observation/action contracts once per step."""
    action = policy.select_action(preprocessor.process_observation(observation))
    if policy.config.num_discrete_actions is None:
        return postprocessor.process_action(action)
    continuous = postprocessor.process_action(action[..., :-1])
    discrete = action[..., -1:].to(device=continuous.device, dtype=continuous.dtype)
    return torch.cat((continuous, discrete), dim=-1)


def restore_algorithm_checkpoint(cfg, algorithm, device):
    """Restore critic/target tensors and optimizer state; incomplete resumes fail."""
    if not cfg.resume:
        return 0, 0
    checkpoint = Path(cfg.checkpoint_path or Path(cfg.output_dir) / "checkpoints/last")
    weights = checkpoint / ALGORITHM_DIR / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Algorithm checkpoint missing: {weights}")
    algorithm.load_state_dict(load_file(str(weights), device=str(device)), device=device)
    step, _, _ = load_training_state(checkpoint, algorithm.get_optimizers(), None)
    interaction_file = checkpoint / TRAINING_STATE_DIR / "training_state.pt"
    interaction = (
        torch.load(interaction_file, map_location="cpu", weights_only=True).get("interaction_step", 0)
        if interaction_file.is_file()
        else 0
    )
    algorithm.optimization_step = step
    return step, interaction


def minimum_replay_size(replay):
    """An unfinished optimized buffer needs a following state before sampling."""
    return 2 if replay.optimize_memory and len(replay) < replay.capacity else 1


def train_algorithm(cfg, wandb_logger, shutdown_event, transition_queue, interaction_queue, parameters_queue):
    """Use the shared transport and replay lifecycle with the 0.6.1 trainer."""
    from lerobot.rl import learner

    cfg.configure_algorithm()
    device = get_safe_torch_device(cfg.policy.device)
    storage_device = get_safe_torch_device(cfg.policy.storage_device)
    policy = make_policy(cfg.policy, env_cfg=cfg.env).train()
    algorithm = make_algorithm(cfg.algorithm, policy)
    preprocessor, postprocessor = make_algorithm_processors(cfg.policy)
    replay = learner.initialize_replay_buffer(cfg, device, storage_device)
    offline = (
        learner.initialize_offline_replay_buffer(cfg, device, storage_device)
        if cfg.dataset is not None
        else None
    )
    mixer = OnlineOfflineMixer(replay, offline, online_ratio=cfg.online_ratio)
    trainer = RLTrainer(
        algorithm,
        mixer,
        cfg.batch_size,
        preprocessor=preprocessor,
        async_prefetch=cfg.policy.async_prefetch,
    )
    _, interaction_shift = restore_algorithm_checkpoint(cfg, algorithm, device)
    parameters_queue.put(state_to_bytes(algorithm.get_weights()))
    last_push = time.monotonic()
    interaction = None

    try:
        while algorithm.optimization_step < cfg.policy.online_steps:
            if shutdown_event.is_set():
                break
            learner.process_transitions(
                transition_queue=transition_queue,
                replay_buffer=replay,
                offline_replay_buffer=offline,
                device=device,
                dataset_repo_id=cfg.dataset.repo_id if cfg.dataset else None,
                shutdown_event=shutdown_event,
            )
            latest_interaction = learner.process_interaction_messages(
                interaction_message_queue=interaction_queue,
                interaction_step_shift=interaction_shift,
                wandb_logger=wandb_logger,
                shutdown_event=shutdown_event,
            )
            if latest_interaction is not None:
                interaction = latest_interaction
            offline_only = offline is not None and cfg.online_ratio == 0
            if offline is not None and cfg.online_ratio < 1 and len(offline) < minimum_replay_size(offline):
                raise ValueError("Offline replay has no sampleable transition")
            if not offline_only and len(replay) < max(
                minimum_replay_size(replay), cfg.policy.online_step_before_learning
            ):
                shutdown_event.wait(0.01)
                continue
            stats = trainer.training_step()
            step = algorithm.optimization_step
            if (
                time.monotonic() - last_push
                >= cfg.policy.actor_learner_config.policy_parameters_push_frequency
            ):
                parameters_queue.put(state_to_bytes(algorithm.get_weights()))
                last_push = time.monotonic()
            if cfg.log_freq > 0 and step % cfg.log_freq == 0:
                metrics = {
                    **stats.to_log_dict(),
                    "Optimization step": step,
                    "replay_buffer_size": len(replay),
                }
                logging.info("[LEARNER] Step %d: %s", step, metrics)
                if wandb_logger:
                    wandb_logger.log_dict(metrics, mode="train", custom_step_key="Optimization step")
            if cfg.save_checkpoint and (
                step == cfg.policy.online_steps or (cfg.save_freq > 0 and step % cfg.save_freq == 0)
            ):
                learner.save_training_checkpoint(
                    cfg=cfg,
                    optimization_step=step,
                    online_steps=cfg.policy.online_steps,
                    interaction_message=interaction,
                    policy=policy,
                    optimizers=algorithm.get_optimizers(),
                    replay_buffer=replay,
                    offline_replay_buffer=offline,
                    dataset_repo_id=cfg.dataset.repo_id if cfg.dataset else None,
                    fps=cfg.env.fps,
                    algorithm=algorithm,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
    finally:
        trainer.reset_data_iterator()
        shutdown_event.set()
