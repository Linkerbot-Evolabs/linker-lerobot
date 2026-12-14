#!/usr/bin/env python
"""Run a deterministic policy rollout on the real robot.

This is intentionally separate from online training and Q-value evaluation:
the learner is never started, replay buffers are never written, and policy
actions are selected with ``exploration_noise=0``.

Example::

    python -m lerobot.rl.eval_policy \
        --config_path path/to/rl_train_config.json \
        --checkpoint_path outputs/online/td3/checkpoints/last/pretrained_model \
        --num_episodes 20 \
        --run_name unseen_positions

The example RL config is not part of this public source snapshot. Use your own
config, or obtain the legacy reproduction material from the private branch.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from lerobot.cameras import opencv  # noqa: F401  # register camera config
from lerobot.configs.train import TrainRLServerPipelineConfig
from lerobot.policies.factory import make_policy
from lerobot.policies.sac.modeling_sac import SACPolicy
from lerobot.processor import TransitionKey
from lerobot.rl.gym_manipulator import (
    create_transition,
    make_processors,
    make_robot_env,
    step_env_and_process_transition,
)
from lerobot.robots import so100_follower  # noqa: F401  # register robot config
from lerobot.teleoperators import gamepad  # noqa: F401  # register teleop config
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.robot_utils import busy_wait

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = "outputs/formal_eval"
DEFAULT_EPISODES = 20
CONTROL_FPS_FALLBACK = 30.0
MAX_CONSECUTIVE_HARDWARE_ERRORS = 10


@dataclass
class EpisodeResult:
    """Stable, JSON-serializable result for one counted episode."""

    episode_index: int
    operator_label: str
    autonomous_success: bool
    had_intervention: bool
    intervention_steps: int
    steps: int
    duration_s: float
    total_reward: float
    end_reason: str
    mean_q: float | None = None
    std_q: float | None = None
    min_q: float | None = None
    max_q: float | None = None
    final_q: float | None = None


def resolve_checkpoint(config: TrainRLServerPipelineConfig, checkpoint_path: str | None) -> Path:
    """Resolve an explicit checkpoint or the latest checkpoint from config output."""
    if checkpoint_path:
        path = Path(checkpoint_path).expanduser()
    else:
        output_dir = Path(config.output_dir).expanduser()
        if not output_dir.is_absolute():
            output_dir = Path.cwd() / output_dir
        path = output_dir / "checkpoints" / "last" / "pretrained_model"

    if (path / "pretrained_model" / "config.json").is_file():
        path = path / "pretrained_model"
    elif (path / "config.json").is_file():
        pass
    elif path.name != "pretrained_model" and (path / "last" / "pretrained_model" / "config.json").is_file():
        path = path / "last" / "pretrained_model"

    required = [path / "config.json", path / "model.safetensors"]
    missing = [str(item) for item in required if not item.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Checkpoint is not a valid pretrained_model directory: {path}. "
            f"Missing: {', '.join(missing)}"
        )
    return path.resolve()


def _checkpoint_step(checkpoint_path: Path) -> int | None:
    for part in reversed(checkpoint_path.parts):
        if re.fullmatch(r"\d+", part):
            return int(part)
    return None


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _result_filename(run_name: str) -> str:
    """Return a stable filename without allowing run names to escape output_dir."""
    if run_name == "default":
        return "formal_eval_results.json"
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("._") or "run"
    return f"formal_eval_results_{safe_name}.json"


def summarize_results(results: list[EpisodeResult], requested_episodes: int, rerecord_count: int) -> dict[str, Any]:
    """Build the aggregate section used by the JSON report and terminal output."""
    completed = len(results)
    autonomous_successes = sum(item.autonomous_success for item in results)
    return {
        "requested_episodes": requested_episodes,
        "completed_episodes": completed,
        "autonomous_successes": autonomous_successes,
        "autonomous_success_rate": autonomous_successes / completed if completed else 0.0,
        "operator_successes": sum(item.operator_label == "success" for item in results),
        "near_successes": sum(item.operator_label == "near_success" for item in results),
        "failures": sum(item.operator_label == "failure" for item in results),
        "timeouts": sum(item.operator_label == "timeout" for item in results),
        "intervened_episodes": sum(item.had_intervention for item in results),
        "rerecord_count": rerecord_count,
    }


def summarize_q_frames(frames: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Summarize the conservative critic estimate for a set of rollout frames."""
    q_values = [float(frame["q_min"]) for frame in frames]
    if not q_values:
        return {
            "num_frames": 0,
            "mean_q": None,
            "std_q": None,
            "min_q": None,
            "max_q": None,
            "final_q": None,
        }

    mean_q = sum(q_values) / len(q_values)
    variance = sum((value - mean_q) ** 2 for value in q_values) / len(q_values)
    return {
        "num_frames": len(q_values),
        "mean_q": round(mean_q, 6),
        "std_q": round(math.sqrt(variance), 6),
        "min_q": round(min(q_values), 6),
        "max_q": round(max(q_values), 6),
        "final_q": round(q_values[-1], 6),
    }


def summarize_q_traces(q_traces: list[dict[str, Any]]) -> dict[str, float | int | None]:
    frames = [frame for trace in q_traces for frame in trace["frames"]]
    return summarize_q_frames(frames)


def _result_payload(
    *,
    config_path: Path,
    checkpoint_path: Path,
    run_name: str,
    requested_episodes: int,
    results: list[EpisodeResult],
    q_traces: list[dict[str, Any]],
    rerecord_count: int,
    status: str,
    flow_seed: int | None,
    q_plot_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "run_name": run_name,
        "config_path": str(config_path.resolve()),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_step": _checkpoint_step(checkpoint_path),
        "exploration_noise": 0.0,
        "flow_sampling": "fixed_seed" if flow_seed is not None else "global_rng",
        "flow_seed": flow_seed,
        "requested_episodes": requested_episodes,
        "summary": summarize_results(results, requested_episodes, rerecord_count),
        "episodes": [asdict(item) for item in results],
        "q_evaluation": {
            "definition": "min of online critic ensemble for the fixed-seed flow policy action Q(s, pi(s))",
            "global_stats": summarize_q_traces(q_traces),
            "per_episode": q_traces,
            "plot_files": q_plot_files or {},
        },
    }


def _has_gamepad(teleop_device: Any) -> bool:
    return getattr(teleop_device, "gamepad", None) is not None and getattr(
        teleop_device.gamepad, "joystick", None
    ) is not None


def _seed_start_state(teleop_device: Any) -> bool:
    """Flush stale button events and return the current START state."""
    if not _has_gamepad(teleop_device):
        return False
    import pygame

    pygame.event.clear()
    pygame.event.pump()
    teleop_device.gamepad.intervention_flag = False
    return bool(teleop_device.gamepad.joystick.get_button(7))


def _poll_start(teleop_device: Any, previous: bool) -> tuple[bool, bool]:
    """Return (current_button_state, rising_edge)."""
    if not _has_gamepad(teleop_device):
        return previous, False
    import pygame

    pygame.event.pump()
    current = bool(teleop_device.gamepad.joystick.get_button(7))
    rising = current and not previous
    if rising:
        # The same START press must only start the episode. Otherwise the
        # teleop event processor would also toggle manual intervention on.
        pygame.event.clear()
        teleop_device.gamepad.intervention_flag = False
    return current, rising


def _neutral_action(device: str, use_gripper: bool) -> torch.Tensor:
    action = torch.zeros((1, 3), dtype=torch.float32, device=device)
    if use_gripper:
        action = torch.cat([action, torch.ones((1, 1), dtype=action.dtype, device=action.device)], dim=1)
    return action


def _policy_observation(transition: dict[str, Any], policy: SACPolicy) -> dict[str, torch.Tensor]:
    observations = transition[TransitionKey.OBSERVATION]
    return {key: value for key, value in observations.items() if key in policy.config.input_features}


def select_deterministic_action(policy: SACPolicy, observation: dict[str, torch.Tensor]) -> torch.Tensor:
    """Select a policy action for formal evaluation with all exploration disabled."""
    with torch.inference_mode():
        action = policy.select_action(batch=observation, exploration_noise=0.0)
    return torch.cat([action, torch.ones((action.shape[0], 1), device=action.device)], dim=1)


def select_deterministic_action_with_q(
    policy: SACPolicy,
    observation: dict[str, torch.Tensor],
    flow_generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Select a fixed-seed actor action and evaluate it with every critic head."""
    with torch.inference_mode():
        observation_features = None
        if policy.shared_encoder and policy.actor.encoder.has_images:
            observation_features = policy.actor.encoder.get_cached_image_features(observation)

        if getattr(policy, "name", None) == "vine":
            continuous_action = policy.actor(
                observation,
                observation_features,
                generator=flow_generator,
            )
        else:
            continuous_action = policy.actor(observation, observation_features)
        _, q_means = policy.critic_forward(
            observations=observation,
            actions=continuous_action,
            observation_features=observation_features,
        )

        policy_action = continuous_action
        if policy.config.num_discrete_actions is not None:
            discrete_q = policy.discrete_critic(observation, observation_features)
            discrete_action = torch.argmax(discrete_q, dim=-1, keepdim=True)
            policy_action = torch.cat([policy_action, discrete_action], dim=-1)

        env_action = torch.cat(
            [
                policy_action,
                torch.ones(
                    (policy_action.shape[0], 1),
                    dtype=policy_action.dtype,
                    device=policy_action.device,
                ),
            ],
            dim=1,
        )

    critic_values = q_means[:, 0].detach().cpu().tolist()
    q_result = {
        f"q_critic_{index}": round(float(value), 6)
        for index, value in enumerate(critic_values)
    }
    q_result["q_min"] = round(float(min(critic_values)), 6)
    return env_action, q_result


def _plot_suffix(run_name: str) -> str:
    if run_name == "default":
        return ""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name).strip("._") or "run"
    return f"_{safe_name}"


def save_q_plots(
    q_traces: list[dict[str, Any]],
    output_dir: Path,
    run_name: str,
    checkpoint_step: int | None,
) -> dict[str, str]:
    """Write real-rollout Q plots in the same style as dataset Q evaluation."""
    non_empty_traces = [trace for trace in q_traces if trace["frames"]]
    if not non_empty_traces:
        return {}

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    suffix = _plot_suffix(run_name)
    step_label = "unknown" if checkpoint_step is None else str(checkpoint_step)
    colors = {
        "success": "#2e8b57",
        "near_success": "#e69f00",
        "failure": "#d1495b",
        "timeout": "#7a7a7a",
    }
    artifacts: dict[str, str] = {}

    cols = min(3, len(non_empty_traces))
    rows = (len(non_empty_traces) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows), squeeze=False)
    fig.suptitle(f"Policy Q-value Per Episode (checkpoint {step_label})", fontsize=14)
    for index, trace in enumerate(non_empty_traces):
        ax = axes[index // cols][index % cols]
        frames = trace["frames"]
        xs = [frame["frame_index"] for frame in frames]
        critic_keys = sorted(key for key in frames[0] if key.startswith("q_critic_"))
        for critic_key in critic_keys:
            ax.plot(
                xs,
                [frame[critic_key] for frame in frames],
                linewidth=0.8,
                alpha=0.35,
                linestyle="--",
            )
        ax.plot(
            xs,
            [frame["q_min"] for frame in frames],
            color=colors.get(trace["operator_label"], "#3b6ea8"),
            linewidth=1.5,
            label="Q-min",
        )
        intervention_frames = [frame for frame in frames if frame["intervention"]]
        if intervention_frames:
            ax.scatter(
                [frame["frame_index"] for frame in intervention_frames],
                [frame["q_min"] for frame in intervention_frames],
                color="black",
                marker="x",
                s=18,
                label="intervention",
                zorder=3,
            )
        ax.set_title(f"Ep {trace['episode_index']} ({trace['operator_label']})", fontsize=10)
        ax.set_xlabel("Frame", fontsize=8)
        ax.set_ylabel("Q-value", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
        if intervention_frames:
            ax.legend(fontsize=7)
    for index in range(len(non_empty_traces), rows * cols):
        axes[index // cols][index % cols].set_visible(False)
    fig.tight_layout()
    q_over_time = plot_dir / f"q_over_time{suffix}.png"
    fig.savefig(q_over_time, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts["q_over_time"] = str(q_over_time.resolve())

    episode_indices = [trace["episode_index"] for trace in non_empty_traces]
    mean_q_values = [summarize_q_frames(trace["frames"])["mean_q"] for trace in non_empty_traces]
    fig, ax = plt.subplots(figsize=(max(8, len(episode_indices) * 0.4), 5))
    ax.bar(
        range(len(episode_indices)),
        mean_q_values,
        color=[colors.get(trace["operator_label"], "#3b6ea8") for trace in non_empty_traces],
        edgecolor="none",
    )
    ax.set_xticks(range(len(episode_indices)))
    ax.set_xticklabels([str(index) for index in episode_indices], rotation=90, fontsize=7)
    ax.set_xlabel("Episode Index")
    ax.set_ylabel("Mean Q-value")
    ax.set_title(f"Per-Episode Mean Policy Q-value (checkpoint {step_label})")
    ax.grid(True, axis="y", alpha=0.3)
    episode_mean_q = plot_dir / f"episode_mean_q{suffix}.png"
    fig.savefig(episode_mean_q, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts["episode_mean_q"] = str(episode_mean_q.resolve())

    total_rewards = [
        sum(float(frame["reward"]) for frame in trace["frames"])
        for trace in non_empty_traces
    ]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        total_rewards,
        mean_q_values,
        color=[colors.get(trace["operator_label"], "#3b6ea8") for trace in non_empty_traces],
        alpha=0.8,
        s=45,
        edgecolors="black",
        linewidths=0.3,
    )
    ax.set_xlabel("Episode Total Reward")
    ax.set_ylabel("Episode Mean Q-value")
    ax.set_title(f"Policy Q-value vs Reward (checkpoint {step_label})")
    ax.grid(True, alpha=0.3)
    q_vs_reward = plot_dir / f"q_vs_reward{suffix}.png"
    fig.savefig(q_vs_reward, dpi=150, bbox_inches="tight")
    plt.close(fig)
    artifacts["q_vs_reward"] = str(q_vs_reward.resolve())

    for name, path in artifacts.items():
        log.info("Saved %s plot: %s", name, path)
    return artifacts


def _label_from_transition(transition: dict[str, Any], truncated: bool) -> tuple[str, str]:
    info = transition.get(TransitionKey.INFO, {})
    if info.get(TeleopEvents.SUCCESS, False):
        return "success", "operator_success"
    if info.get(TeleopEvents.NEAR_SUCCESS, False):
        return "near_success", "operator_near_success"
    if info.get(TeleopEvents.RERECORD_EPISODE, False):
        return "rerecord", "operator_rerecord"
    if truncated:
        return "timeout", "time_limit"
    return "failure", "operator_failure"


def _print_summary(payload: dict[str, Any]) -> None:
    summary = payload["summary"]
    q_stats = payload["q_evaluation"]["global_stats"]
    print("\n" + "=" * 60)
    print("                 FORMAL POLICY EVALUATION")
    print("=" * 60)
    print(f"Checkpoint: {payload['checkpoint_path']}")
    print(f"Exploration noise: {payload['exploration_noise']}")
    print(
        f"Autonomous success: {summary['autonomous_successes']}/"
        f"{summary['completed_episodes']} "
        f"({summary['autonomous_success_rate']:.1%})"
    )
    print(
        f"Operator success: {summary['operator_successes']} | "
        f"Near success: {summary['near_successes']} | "
        f"Failure: {summary['failures']} | Timeout: {summary['timeouts']}"
    )
    print(
        f"Intervened episodes: {summary['intervened_episodes']} | "
        f"Rerecords: {summary['rerecord_count']}"
    )
    if q_stats["num_frames"]:
        print(
            f"Policy Q-min: mean={q_stats['mean_q']:.4f} | "
            f"std={q_stats['std_q']:.4f} | "
            f"range=[{q_stats['min_q']:.4f}, {q_stats['max_q']:.4f}]"
        )
        for name, path in payload["q_evaluation"]["plot_files"].items():
            print(f"{name}: {path}")


def run_formal_evaluation(
    *,
    config: TrainRLServerPipelineConfig,
    config_path: Path,
    checkpoint_path: Path,
    output_dir: Path,
    num_episodes: int = DEFAULT_EPISODES,
    run_name: str = "default",
    flow_seed: int | None = 1000,
) -> dict[str, Any]:
    """Run fixed-seed real-robot episodes and write an incremental report."""
    if num_episodes <= 0:
        raise ValueError("num_episodes must be greater than zero")

    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / _result_filename(run_name)
    results: list[EpisodeResult] = []
    q_traces: list[dict[str, Any]] = []
    rerecord_count = 0
    status = "running"
    env = None
    teleop_device = None

    # Use the current environment config (camera path, ROI, robot port and
    # safety bounds) while loading weights from the explicitly selected model.
    config.policy.pretrained_path = checkpoint_path
    policy: SACPolicy = make_policy(cfg=config.policy, env_cfg=config.env)
    policy.eval()

    try:
        env, teleop_device = make_robot_env(config.env)
        env_processor, action_processor = make_processors(env, teleop_device, config.env, config.policy.device)
        dt = 1.0 / float(getattr(config.env, "fps", CONTROL_FPS_FALLBACK))
        use_gripper = bool(config.env.processor.gripper and config.env.processor.gripper.use_gripper)
        has_gamepad = _has_gamepad(teleop_device)
        previous_start = _seed_start_state(teleop_device)

        print("\n=== Formal evaluation controls ===")
        print("START: begin a waiting episode / toggle emergency manual intervention")
        print("Y: success | B: near success | A: failure | X: discard and retest")
        print(
            "Policy actions use fixed flow sampling: "
            f"flow_seed={flow_seed} | exploration_noise=0.0"
        )

        while len(results) < num_episodes:
            obs, info = env.reset()
            env_processor.reset()
            action_processor.reset()
            transition = env_processor(create_transition(observation=obs, info=info))
            started = False
            if has_gamepad:
                previous_start = _seed_start_state(teleop_device)
                print(f"\nEpisode {len(results) + 1}/{num_episodes}: place the object, then press START")
            else:
                input(f"\nEpisode {len(results) + 1}/{num_episodes}: place the object, then press Enter")
                started = True

            # Keep the observation fresh while waiting, without moving the arm.
            while not started:
                previous_start, started = _poll_start(teleop_device, previous_start)
                if not started:
                    try:
                        transition = step_env_and_process_transition(
                            env,
                            transition,
                            _neutral_action(config.policy.device, use_gripper),
                            env_processor,
                            action_processor,
                        )
                    except (ConnectionError, RuntimeError, TimeoutError):
                        raise
                    busy_wait(max(0.0, dt))

            env_processor.reset()
            action_processor.reset()
            policy.reset()
            flow_generator = None
            if flow_seed is not None and hasattr(policy, "set_flow_seed"):
                episode_seed = int(flow_seed) + len(results)
                policy.set_flow_seed(episode_seed)
                flow_generator = getattr(policy, "flow_generator", None)
            # Refresh the post-placement camera frame and initialize the
            # action processor after the waiting phase. This also covers the
            # keyboard fallback, which does not continuously step while waiting.
            transition = step_env_and_process_transition(
                env,
                transition,
                _neutral_action(config.policy.device, use_gripper),
                env_processor,
                action_processor,
            )
            episode_started_at = time.perf_counter()
            episode_steps = 0
            intervention_steps = 0
            had_intervention = False
            total_reward = 0.0
            label = None
            end_reason = "unknown"
            consecutive_errors = 0
            episode_q_frames: list[dict[str, Any]] = []

            while True:
                observation = _policy_observation(transition, policy)
                action, q_values = select_deterministic_action_with_q(
                    policy,
                    observation,
                    flow_generator=flow_generator,
                )

                try:
                    transition = step_env_and_process_transition(
                        env, transition, action, env_processor, action_processor
                    )
                    consecutive_errors = 0
                except (ConnectionError, RuntimeError, TimeoutError) as exc:
                    consecutive_errors += 1
                    log.warning(
                        "Formal evaluation hardware step failed (%d/%d): %s",
                        consecutive_errors,
                        MAX_CONSECUTIVE_HARDWARE_ERRORS,
                        exc,
                    )
                    if consecutive_errors >= MAX_CONSECUTIVE_HARDWARE_ERRORS:
                        raise RuntimeError("Too many consecutive hardware errors") from exc
                    busy_wait(dt)
                    continue

                episode_steps += 1
                info = transition.get(TransitionKey.INFO, {})
                if info.get(TeleopEvents.IS_INTERVENTION, False):
                    had_intervention = True
                    intervention_steps += 1
                reward = float(transition.get(TransitionKey.REWARD, 0.0))
                total_reward += reward
                episode_q_frames.append(
                    {
                        "frame_index": episode_steps - 1,
                        **q_values,
                        "reward": round(reward, 6),
                        "intervention": bool(info.get(TeleopEvents.IS_INTERVENTION, False)),
                    }
                )
                terminated = bool(transition.get(TransitionKey.DONE, False))
                truncated = bool(transition.get(TransitionKey.TRUNCATED, False))

                if terminated or truncated:
                    label, end_reason = _label_from_transition(transition, truncated)
                    break
                busy_wait(dt)

            if label == "rerecord":
                rerecord_count += 1
                print(f"Episode discarded; restarting ({rerecord_count} rerecords)")
                continue

            episode_q_stats = summarize_q_frames(episode_q_frames)
            result = EpisodeResult(
                episode_index=len(results),
                operator_label=label,
                autonomous_success=label == "success" and not had_intervention,
                had_intervention=had_intervention,
                intervention_steps=intervention_steps,
                steps=episode_steps,
                duration_s=round(time.perf_counter() - episode_started_at, 3),
                total_reward=round(total_reward, 6),
                end_reason=end_reason,
                mean_q=episode_q_stats["mean_q"],
                std_q=episode_q_stats["std_q"],
                min_q=episode_q_stats["min_q"],
                max_q=episode_q_stats["max_q"],
                final_q=episode_q_stats["final_q"],
            )
            results.append(result)
            q_traces.append(
                {
                    "episode_index": result.episode_index,
                    "operator_label": result.operator_label,
                    "autonomous_success": result.autonomous_success,
                    "had_intervention": result.had_intervention,
                    "frames": episode_q_frames,
                }
            )
            payload = _result_payload(
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                run_name=run_name,
                requested_episodes=num_episodes,
                results=results,
                q_traces=q_traces,
                rerecord_count=rerecord_count,
                status=status,
                flow_seed=flow_seed,
            )
            _atomic_write_json(result_path, payload)
            print(
                f"Episode {len(results)}/{num_episodes}: {label} | "
                f"autonomous_success={result.autonomous_success} | "
                f"intervention={had_intervention} | steps={episode_steps} | "
                f"mean_Q={result.mean_q:.4f}"
            )

        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        log.warning("Formal evaluation interrupted; preserving completed episodes")
    except Exception:
        status = "failed"
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                log.warning("Could not close the robot environment cleanly: %s", exc)
        if teleop_device is not None:
            disconnect = getattr(teleop_device, "disconnect", None)
            if disconnect is not None:
                try:
                    disconnect()
                except Exception as exc:
                    log.warning("Could not disconnect the teleoperator cleanly: %s", exc)

        q_plot_files: dict[str, str] = {}
        try:
            q_plot_files = save_q_plots(
                q_traces,
                output_dir,
                run_name,
                _checkpoint_step(checkpoint_path),
            )
        except Exception as exc:
            log.exception("Could not generate formal-evaluation Q plots: %s", exc)
        payload = _result_payload(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            run_name=run_name,
            requested_episodes=num_episodes,
            results=results,
            q_traces=q_traces,
            rerecord_count=rerecord_count,
            status=status,
            flow_seed=flow_seed,
            q_plot_files=q_plot_files,
        )
        _atomic_write_json(result_path, payload)
        _print_summary(payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fixed-seed real-robot policy evaluation")
    parser.add_argument("--config_path", type=Path, required=True, help="Explicit config for the target robot and model")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--num_episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--output_dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", type=str, default="default")
    parser.add_argument(
        "--flow_seed",
        type=int,
        default=1000,
        help="Per-episode base seed for VINE flow sampling; use -1 to use the global RNG",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config_path = args.config_path.expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Training config not found: {config_path}")

    config = TrainRLServerPipelineConfig.from_pretrained(config_path)
    checkpoint_path = resolve_checkpoint(config, args.checkpoint_path)
    payload = run_formal_evaluation(
        config=config,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        output_dir=args.output_dir.expanduser(),
        num_episodes=args.num_episodes,
        run_name=args.run_name,
        flow_seed=None if args.flow_seed < 0 else args.flow_seed,
    )
    return 0 if payload["status"] == "completed" else 130


if __name__ == "__main__":
    raise SystemExit(main())
