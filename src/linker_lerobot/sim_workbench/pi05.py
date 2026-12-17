"""Run a local PI05 checkpoint on dual-arm O6 MuJoCo camera and joint observations."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.configs.types import NormalizationMode
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.policies.rtc.protocol import RTCOptions
from lerobot.policies.rtc.relative import reanchor_relative_rtc_prefix
from lerobot.policies.rtc.session import configure_policy_rtc
from lerobot.processor import NormalizerProcessorStep, RelativeActionsProcessorStep
from linker_lerobot.cameras.preprocessing import letterbox_square
from linker_lerobot.policy_checkpoint import load_config, load_policy
from linker_lerobot.recording.policy import PolicyConfig, PolicyContract
from linker_lerobot.robots.dual_o6_scene import BOX_SCENES, SCENES

from .duration import DEFAULT_DURATION_S, control_steps
from .model_registry import CAMERA_ALIASES
from .object_layout import restore_object_positions
from .replay_video import replay_frames
from .rollout_rtc import resolve_rtc


class FingerMotion:
    """Summarize named O6 targets and joint feedback at the control rate (radians)."""

    def __init__(self, initial, policy_joints):
        self.joints = {
            name: {
                "control": "policy" if name in policy_joints else "hold",
                "initial_rad": value,
                "applied_range_rad": None,
                "measured_range_rad": [value, value],
                "measured_final_rad": value,
                "max_measured_excursion_rad": 0.0,
                "clipped_steps": 0,
            }
            for name, value in initial.items()
            if name.startswith(("left_hand.", "right_hand."))
        }

    def sample(self, requested, applied, measured):
        for name, row in self.joints.items():
            target, feedback = applied[name], measured[name]
            if not np.isfinite(feedback):
                raise ValueError(f"Nonfinite joint feedback: {name}")
            bounds = row["applied_range_rad"] or (target, target)
            row["applied_range_rad"] = [min(bounds[0], target), max(bounds[1], target)]
            low, high = row["measured_range_rad"]
            row["measured_range_rad"] = [min(low, feedback), max(high, feedback)]
            row["measured_final_rad"] = feedback
            row["max_measured_excursion_rad"] = max(
                row["max_measured_excursion_rad"], abs(feedback - row["initial_rad"])
            )
            row["clipped_steps"] += int(abs(target - requested[name]) > 1e-6)


def prepare(args, robot):
    config = load_config(args.checkpoint)
    if config.type != "pi05":
        raise ValueError("Expected a PI05 checkpoint")
    if args.base_probe:
        if config.input_features["observation.state"].shape != (32,) or config.output_features[
            "action"
        ].shape != (32,):
            raise ValueError("--base-probe expects the 32-dimensional base checkpoint")
        # The base export has no embodiment statistics. Supply normalized input
        # explicitly and leave all 32 outputs in model space for inspection.
        config.device, config.dtype = "cuda", "bfloat16"
        config.compile_model, config.gradient_checkpointing = False, False
        config.tokenizer_name = str(args.tokenizer)
        config.normalization_mapping = dict.fromkeys(config.normalization_mapping, NormalizationMode.IDENTITY)
        pre, post = make_pi05_pre_post_processors(config)
        policy = PI05Policy.from_pretrained(args.checkpoint, config=config, local_files_only=True).eval()
        cameras = {key: key.removeprefix("observation.images.") for key in config.image_features}
        return policy, pre, post, list(robot.action_features), [], cameras

    settings = PolicyConfig(
        backend="native",
        checkpoint=str(args.checkpoint),
        dataset_info=str(args.dataset_info),
        task=args.task,
        chunk_steps=args.chunk_steps,
        refresh_steps=1,
        image_resize_mode="letterbox",
        image_map={key: source for key, source in CAMERA_ALIASES.items() if key in config.image_features},
    )
    contract = PolicyContract.from_dataset(settings, robot.config.fps)
    contract.validate_checkpoint(config, settings)
    unknown = (set(contract.state_names) | set(contract.action_names)) - robot.action_features.keys()
    if unknown:
        raise ValueError(f"Unknown simulated joints in the training schema: {sorted(unknown)}")
    missing = set(contract.images.values()) - robot.observation_features.keys()
    if missing:
        raise ValueError(f"Missing simulated cameras: {sorted(missing)}")
    # Keep the numerical implementation used by this checkpoint.
    runtime = SimpleNamespace(
        device="cuda", dtype="bfloat16", compile_model=False, native_alignment=config.native_alignment
    )
    policy, pre, post = load_policy(runtime, args.checkpoint, args.tokenizer)
    return policy, pre, post, contract.state_names, contract.action_names, contract.images


@torch.inference_mode()
def run(args, robot, on_frame=None, *, on_finger_motion=None):
    obs = robot.get_observation()
    if on_frame:
        on_frame(obs, 0, None)
    policy, pre, post, state_names, action_names, cameras = prepare(args, robot)
    rtc_mode, prefix_steps = resolve_rtc(
        getattr(args, "rtc_mode", "off"),
        getattr(args, "rtc_prefix_steps", None),
        getattr(policy.config, "rtc_training_max_delay", 0),
        policy.config.chunk_size,
        args.chunk_steps,
        base_probe=args.base_probe,
    )
    relative_step = None
    normalizer = None
    if rtc_mode == "trained":
        configure_policy_rtc(policy, RTCOptions(mode="trained", horizon=policy.config.chunk_size))
        steps = getattr(pre, "steps", ())
        relative_step = next(
            (s for s in steps if isinstance(s, RelativeActionsProcessorStep) and s.enabled), None
        )
        if relative_step is not None:
            if relative_step.action_names is None:
                relative_step.action_names = list(action_names)
            normalizer = next((s for s in steps if isinstance(s, NormalizerProcessorStep)), None)
    elif getattr(policy.config, "rtc_config", None) is not None:
        configure_policy_rtc(policy, None)
    next_prefix = None
    conditioned_chunks = 0
    max_prefix_error = None
    initial = {name: float(obs[name]) for name in robot.action_features}
    fingers = FingerMotion(initial, () if args.base_probe else action_names)
    first_input = None
    targets = initial.copy()
    chunks = []
    expected = (1, policy.config.chunk_size, policy.config.output_features["action"].shape[0])
    ticks = 0
    clipped = 0
    while ticks < args.steps:
        state = np.array([obs[name] for name in state_names], dtype=np.float32)
        if not np.isfinite(state).all():
            raise ValueError("Nonfinite simulated joint state")
        if args.base_probe:
            limits = robot.action_limits
            lo, hi = np.array([limits[name] for name in state_names]).T
            state = np.pad(np.clip(2 * (state - lo) / (hi - lo) - 1, -1, 1), (0, 32 - len(state)))
        observation = {"task": args.task, "observation.state": torch.as_tensor(state, dtype=torch.float32)}
        for key, camera in cameras.items():
            rgb = obs[camera]
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"Expected HWC uint8 RGB from {camera}")
            size = policy.config.image_features[key].shape[-1]
            rgb = letterbox_square(rgb, size)
            observation[key] = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
        start = perf_counter()
        batch = pre(observation)
        count = min(args.chunk_steps, args.steps - ticks)
        if next_prefix is None:
            raw = policy.predict_action_chunk(batch)
        else:
            if relative_step is not None:
                # The previous chunk's targets are absolute. Express them in the
                # current observation's coordinates using the checkpoint's normalizer.
                next_prefix = reanchor_relative_rtc_prefix(
                    next_prefix,
                    relative_step.get_cached_state(),
                    relative_step,
                    normalizer,
                    batch["observation.state"].device,
                )
            raw = policy.predict_action_chunk(
                batch, prev_chunk_left_over=next_prefix, inference_delay=prefix_steps
            )
        if tuple(raw.shape) != expected:
            raise ValueError(f"Expected PI05 output of shape {expected}, got {tuple(raw.shape)}")
        if next_prefix is not None:
            error = (raw[:, :prefix_steps] - next_prefix).abs().max().item()
            max_prefix_error = max(max_prefix_error or 0.0, error)
            conditioned_chunks += 1
        carry_prefix = rtc_mode == "trained" and ticks + count < args.steps
        unexecuted = slice(count, count + prefix_steps)
        if carry_prefix and relative_step is None:
            next_prefix = raw[:, unexecuted].detach().clone()
        processed = post(raw).float().cpu()
        if carry_prefix and relative_step is not None:
            next_prefix = processed[:, unexecuted].clone()
        action = processed.numpy()
        if action.shape != expected or not np.isfinite(action).all():
            raise ValueError(f"Expected finite PI05 output of shape {expected}, got {action.shape}")
        chunks.append(round((perf_counter() - start) * 1000, 2))
        if first_input is None:
            first_input = {
                "joint_positions_rad": {name: initial[name] for name in state_names},
                "preprocessor_input": observation["observation.state"].reshape(-1).tolist(),
                "processed_state": batch["observation.state"].reshape(-1).float().cpu().tolist(),
            }
        if args.base_probe and args.single_probe:
            if on_frame:
                on_frame(obs, 0, chunks[-1])
            break
        for row in action[0, :count]:
            if not args.base_probe:
                targets.update(zip(action_names, map(float, row), strict=True))
            applied = robot.send_action(targets)
            clipped += sum(abs(applied[n] - targets[n]) > 1e-6 for n in action_names)
            ticks += 1
            if on_frame:
                obs = robot.get_observation()
                measured = obs
            else:
                measured = robot.get_joint_positions()
            fingers.sample(targets, applied, measured)
            if on_finger_motion:
                on_finger_motion(ticks, fingers.joints)
            if on_frame:
                on_frame(obs, ticks, chunks[-1])
        if not on_frame:
            obs = robot.get_observation()
    final = np.array([obs[n] for n in targets])
    if not np.isfinite(final).all():
        raise ValueError("Nonfinite final simulated joint state")
    return {
        "mode": "base_inference_only" if args.base_probe else "closed_loop_joint_targets_rad",
        "checkpoint": str(args.checkpoint),
        "dataset_info": str(args.dataset_info) if args.dataset_info else None,
        "task": args.task,
        "device": torch.cuda.get_device_name(),
        "dtype": policy.config.dtype,
        "camera_map": cameras,
        "initial_pose": getattr(args, "initial_pose", None),
        "initial_positions_rad": initial,
        "finger_motion": fingers.joints,
        "first_policy_input_state": first_input,
        "state_channels": state_names,
        "action_channels": action_names,
        "prediction_shape": expected,
        "last_prediction_range": [float(action.min()), float(action.max())],
        "seed": args.seed,
        "render_width_height": [robot.config.width, robot.config.height],
        "chunk_steps": 0 if args.single_probe else args.chunk_steps,
        "rtc_mode": rtc_mode,
        "rtc_prefix_steps": prefix_steps,
        "rtc_conditioned_chunks": conditioned_chunks,
        "rtc_max_prefix_error": max_prefix_error,
        "requested_duration_s": getattr(args, "duration_s", None),
        "control_fps": robot.config.fps,
        "simulated_seconds": robot.data.time,
        "inference_ms": chunks,
        "simulated_control_steps": ticks,
        "clipped_joint_targets": clipped,
        "max_measured_joint_change_rad": float(np.max(np.abs(final - list(initial.values())))),
        "peak_torch_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
    }


def rollout(args, on_frame=None, *, on_finger_motion=None):
    from linker_lerobot.robots import DualO6Mujoco, DualO6MujocoConfig

    torch.manual_seed(args.seed)
    # Capture training views letterbox the approximately 16:10 physical cameras.
    # For checkpoints trained on native square sim images, render the square viewport.
    fps, width, height = 30, 448, 280
    if args.dataset_info:
        args.dataset_info = args.dataset_info.resolve()
        info = json.loads(args.dataset_info.read_text())
        fps = info["fps"]
        if info.get("robot_type") == DualO6Mujoco.name:
            # The native recording keeps the rendered HWC geometry of each camera.
            height, width, _ = next(
                feature["shape"]
                for key, feature in info["features"].items()
                if key.startswith("observation.images.")
            )
    duration_s = getattr(args, "duration_s", None)
    args.single_probe = args.base_probe and args.steps is None and duration_s is None
    # Job requests persist both the requested seconds and the resolved tick count.
    if getattr(args, "control_fps", fps) != fps:
        raise ValueError("Dataset frame rate changed after the rollout was scheduled")
    if args.steps is None:
        args.steps = control_steps(None, duration_s, fps)
    robot = DualO6Mujoco(
        DualO6MujocoConfig(
            urdf_path=args.urdf,
            workcell=Path(args.workcell) if getattr(args, "workcell", None) else None,
            fps=fps,
            width=width,
            height=height,
            scene=getattr(args, "scene", "push_ball"),
        )
    )
    robot.connect()
    try:
        if getattr(args, "initial_pose", None) is not None:
            robot.reset(args.initial_pose["positions"])
        requested = getattr(args, "object_positions", None) or {}
        observed = restore_object_positions(robot, requested)
        if robot.config.scene in BOX_SCENES:
            robot.reset_task()
        resolution = getattr(args, "video_resolution", None)
        with replay_frames(robot, resolution, on_frame) as frame_callback:
            report = run(args, robot, on_frame=frame_callback, on_finger_motion=on_finger_motion)
        if resolution is not None and on_frame is not None:
            report["video_resolution"] = resolution
        report["scene"] = robot.config.scene
        if robot.config.scene in BOX_SCENES:
            report["task_status"] = robot.task_status
        report["object_positions"] = requested
        report["initial_object_positions"] = observed
        return report
    finally:
        robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--workcell", type=Path, help="Optional MuJoCo asset mapping TOML")
    parser.add_argument("--scene", choices=SCENES, default="push_ball")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dataset-info", type=Path, help="Training dataset meta/info.json with ordered joint names"
    )
    mode.add_argument(
        "--base-probe",
        action="store_true",
        help="Predict from range-normalized state while holding the initial joint targets",
    )
    parser.add_argument(
        "--initial-pose", type=Path, help="Local joint-position preset applied at simulation reset"
    )
    parser.add_argument("--task", required=True)
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--steps", type=int, help="Total simulated control ticks")
    length.add_argument(
        "--duration-s",
        type=float,
        help=f"Simulated seconds, rounded up to a control tick (rollout default {DEFAULT_DURATION_S})",
    )
    parser.add_argument(
        "--chunk-steps", type=int, default=5, help="Apply this many predictions then reobserve"
    )
    parser.add_argument("--rtc-mode", choices=("off", "trained"), default="off")
    parser.add_argument(
        "--rtc-prefix-steps", type=int, help="Number of unexecuted actions committed at each replan"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, help="Optional new JSON output file")
    args = parser.parse_args()
    if (args.steps is not None and args.steps <= 0) or args.chunk_steps <= 0 or not args.task.strip():
        parser.error("Positive --steps, --chunk-steps and a nonempty task are required")
    for path in (args.checkpoint, args.tokenizer):
        if not path.is_dir():
            parser.error(f"Local directory does not exist: {path}")
    args.tokenizer = args.tokenizer.resolve()
    args.checkpoint = args.checkpoint.resolve()
    if args.report and args.report.exists():
        parser.error(f"Report already exists: {args.report}")
    if args.initial_pose is not None:
        from .poses import load_pose_file

        args.initial_pose = load_pose_file(args.initial_pose, urdf=args.urdf, workcell=args.workcell)
    report = json.dumps(rollout(args), indent=2)
    if args.report:
        with args.report.open("x") as output:
            print(report, file=output)
    print(report)


if __name__ == "__main__":
    main()
