# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import atexit
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
import numpy as np
import torch

import shutil

from lerobot.cameras import opencv  # noqa: F401
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.configs import HILSerlRobotEnvConfig
from lerobot.model.kinematics import RobotKinematics
from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    AddTeleopEventsAsInfoStep,
    DataProcessorPipeline,
    DeviceProcessorStep,
    EnvTransition,
    GripperPenaltyProcessorStep,
    ImageCropResizeProcessorStep,
    InterventionActionProcessorStep,
    Numpy2TorchActionProcessorStep,
    ProcessorStep,
    RewardClassifierProcessorStep,
    RobotAction,
    RobotActionProcessorStep,
    RobotActionToPolicyActionProcessorStep,
    TimeLimitProcessorStep,
    Torch2NumpyActionProcessorStep,
    TransitionKey,
    VanillaObservationProcessorStep,
    create_transition,
)
from lerobot.processor.converters import identity_transition
from lerobot.rl.joint_observations_processor import JointVelocityProcessorStep, MotorCurrentProcessorStep
from lerobot.robots import (  # noqa: F401
    RobotConfig,
    make_robot_from_config,
    so100_follower,
)
from lerobot.robots.robot import Robot
from lerobot.robots.so100_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    EEReferenceAndDelta,
    ForwardKinematicsJointsToEEObservation,
    GripperVelocityToJoint,
)
from lerobot.teleoperators import (
    gamepad,  # noqa: F401
    keyboard,  # noqa: F401
    make_teleoperator_from_config,
    so101_leader,  # noqa: F401
)
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.teleoperators.utils import TeleopEvents
from lerobot.utils.constants import ACTION, DONE, OBS_IMAGES, OBS_STATE, REWARD
from lerobot.utils.robot_utils import busy_wait
from lerobot.utils.rotation import Rotation
from lerobot.utils.utils import log_say

logging.basicConfig(level=logging.INFO)


@dataclass
class DatasetConfig:
    """Configuration for dataset creation and management."""

    repo_id: str
    task: str
    root: str | None = None
    num_episodes_to_record: int = 5
    replay_episode: int | None = None
    push_to_hub: bool = False


@dataclass
class GymManipulatorConfig:
    """Main configuration for gym manipulator environment."""

    env: HILSerlRobotEnvConfig
    dataset: DatasetConfig
    mode: str | None = None  # Either "record", "replay", None
    device: str = "cpu"


def reset_follower_position(robot_arm: Robot, target_position: np.ndarray) -> None:
    """Reset robot arm to target position using smooth trajectory."""
    current_position_dict = robot_arm.bus.sync_read("Present_Position", num_retry=3)
    current_position = np.array(
        [current_position_dict[name] for name in current_position_dict], dtype=np.float32
    )
    trajectory = torch.from_numpy(
        np.linspace(current_position, target_position, 50)
    )  # NOTE: 30 is just an arbitrary number
    for pose in trajectory:
        action_dict = dict(zip(current_position_dict, pose, strict=False))
        robot_arm.bus.sync_write("Goal_Position", action_dict, num_retry=3)
        busy_wait(0.015)


class RobotEnv(gym.Env):
    """Gym environment for robotic control with human intervention support."""

    def __init__(
        self,
        robot,
        use_gripper: bool = False,
        display_cameras: bool = False,
        display_fps: float = 10.0,
        camera_crop_params: dict[str, tuple[int, int, int, int]] | None = None,
        reset_pose: list[float] | None = None,
        reset_time_s: float = 5.0,
    ) -> None:
        """Initialize robot environment with configuration options.

        Args:
            robot: Robot interface for hardware communication.
            use_gripper: Whether to include gripper in action space.
            display_cameras: Whether to show camera feeds during execution.
            display_fps: Maximum refresh rate for the display window. A value
                of zero disables throttling.
            camera_crop_params: Optional display-only ROI rectangles in
                ``(top, left, height, width)`` format.
            reset_pose: Joint positions for environment reset.
            reset_time_s: Time to wait during reset.
        """
        super().__init__()

        self.robot = robot
        self.display_cameras = display_cameras
        self.display_fps = max(0.0, float(display_fps))
        self._next_render_time = 0.0
        self.camera_crop_params = camera_crop_params or {}
        self._render_closed = False

        # Connect to the robot if not already connected.
        if not self.robot.is_connected:
            self.robot.connect()

        # Episode tracking.
        self.current_step = 0
        self.episode_data = None

        self._joint_names = [f"{key}.pos" for key in self.robot.bus.motors]
        self._image_keys = self.robot.cameras.keys()

        self.reset_pose = reset_pose
        self.reset_time_s = reset_time_s

        self.use_gripper = use_gripper

        self._joint_names = list(self.robot.bus.motors.keys())
        self._raw_joint_positions = None

        self._setup_spaces()

    def _get_observation(self) -> dict[str, Any]:
        """Get current robot observation including joint positions and camera images."""
        obs_dict = self.robot.get_observation()
        raw_joint_joint_position = {f"{name}.pos": obs_dict[f"{name}.pos"] for name in self._joint_names}
        joint_positions = np.array([raw_joint_joint_position[f"{name}.pos"] for name in self._joint_names])

        images = {key: obs_dict[key] for key in self._image_keys}

        return {"agent_pos": joint_positions, "pixels": images, **raw_joint_joint_position}

    def _setup_spaces(self) -> None:
        """Configure observation and action spaces based on robot capabilities."""
        current_observation = self._get_observation()

        observation_spaces = {}

        # Define observation spaces for images and other states.
        if current_observation is not None and "pixels" in current_observation:
            prefix = OBS_IMAGES
            observation_spaces = {
                f"{prefix}.{key}": gym.spaces.Box(
                    low=0, high=255, shape=current_observation["pixels"][key].shape, dtype=np.uint8
                )
                for key in current_observation["pixels"]
            }

        if current_observation is not None:
            agent_pos = current_observation["agent_pos"]
            observation_spaces[OBS_STATE] = gym.spaces.Box(
                low=0,
                high=10,
                shape=agent_pos.shape,
                dtype=np.float32,
            )

        self.observation_space = gym.spaces.Dict(observation_spaces)

        # Define the action space for joint positions along with setting an intervention flag.
        action_dim = 3
        bounds = {}
        bounds["min"] = -np.ones(action_dim)
        bounds["max"] = np.ones(action_dim)

        if self.use_gripper:
            action_dim += 1
            bounds["min"] = np.concatenate([bounds["min"], [0]])
            bounds["max"] = np.concatenate([bounds["max"], [2]])

        self.action_space = gym.spaces.Box(
            low=bounds["min"],
            high=bounds["max"],
            shape=(action_dim,),
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset environment to initial state.

        Args:
            seed: Random seed for reproducibility.
            options: Additional reset options.

        Returns:
            Tuple of (observation, info) dictionaries.
        """
        # Reset the robot
        # self.robot.reset()
        start_time = time.perf_counter()
        if self.reset_pose is not None:
            log_say("Reset the environment.", play_sounds=True)
            reset_follower_position(self.robot, np.array(self.reset_pose))
            log_say("Reset the environment done.", play_sounds=True)

        # Show camera preview during the remaining reset time so the user can
        # check whether objects are still in the camera's field of view.
        if self.display_cameras:
            remaining = self.reset_time_s - (time.perf_counter() - start_time)
            if remaining > 0:
                self._show_camera_until(remaining)
        else:
            busy_wait(self.reset_time_s - (time.perf_counter() - start_time))

        super().reset(seed=seed, options=options)

        # Reset episode tracking variables.
        self.current_step = 0
        self.episode_data = None
        obs = self._get_observation()
        self._raw_joint_positions = {f"{key}.pos": obs[f"{key}.pos"] for key in self._joint_names}
        return obs, {TeleopEvents.IS_INTERVENTION: False}

    def step(self, action) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute one environment step with given action."""
        joint_targets_dict = {f"{key}.pos": action[i] for i, key in enumerate(self.robot.bus.motors.keys())}

        # Debug: print joint target delta from current position
        if self._raw_joint_positions is not None:
            deltas = []
            for key in self.robot.bus.motors.keys():
                curr = self._raw_joint_positions.get(f"{key}.pos", 0)
                target = joint_targets_dict[f"{key}.pos"]
                if hasattr(target, 'item'):
                    target = target.item()
                if hasattr(curr, 'item'):
                    curr = curr.item()
                deltas.append(target - curr)
            max_delta = max(abs(d) for d in deltas)
            if max_delta > 2.0:
                print(f"\n[DEBUG] Joint deltas (deg): {[f'{d:.1f}' for d in deltas]} max={max_delta:.1f}")

        self.robot.send_action(joint_targets_dict)

        obs = self._get_observation()

        self._raw_joint_positions = {f"{key}.pos": obs[f"{key}.pos"] for key in self._joint_names}

        if self.display_cameras:
            # Reuse the observation already read this step; re-reading here would
            # do a second full motor sync-read + camera grab every frame.
            self.render(obs)

        self.current_step += 1

        reward = 0.0
        terminated = False
        truncated = False

        return (
            obs,
            reward,
            terminated,
            truncated,
            {TeleopEvents.IS_INTERVENTION: False},
        )

    def render(self, observation: dict[str, Any] | None = None) -> None:
        """Display robot camera feeds using pygame (no GTK dependency).

        Pass an already-fetched observation to avoid a redundant hardware read.
        The configured preprocessing ROI is drawn in green for scene alignment;
        the observation passed to the policy is unchanged.
        """
        import pygame

        if self._render_closed:
            return

        now = time.perf_counter()
        if self.display_fps > 0.0 and now < self._next_render_time:
            return
        if self.display_fps > 0.0:
            self._next_render_time = now + (1.0 / self.display_fps)

        # Keep the window responsive without consuming gamepad events used by
        # the teleoperator.
        pygame.event.pump()
        if pygame.event.peek(pygame.QUIT):
            self._render_closed = True
            return

        current_observation = observation if observation is not None else self._get_observation()
        if current_observation is not None and "pixels" in current_observation:
            # Lazy-init the per-camera window registry
            if not hasattr(self, "_render_windows"):
                self._render_windows: dict[str, pygame.Surface] = {}

            for key, img in current_observation["pixels"].items():
                if hasattr(img, "numpy"):
                    img = img.numpy()
                # img is (H, W, 3) RGB uint8
                h, w = img.shape[:2]

                # Create or reuse a dedicated window per camera key
                if key not in self._render_windows:
                    self._render_windows[key] = pygame.display.set_mode((w, h))
                    pygame.display.set_caption(f"Camera: {key}")

                surf = pygame.surfarray.make_surface(img.transpose(1, 0, 2))
                window = self._render_windows[key]
                window.blit(surf, (0, 0))

                crop_params = self.camera_crop_params.get(key)
                if crop_params is None:
                    crop_params = self.camera_crop_params.get(f"observation.images.{key}")
                if crop_params is not None:
                    top, left, height, width = (int(value) for value in crop_params)
                    x1 = max(0, min(left, w))
                    y1 = max(0, min(top, h))
                    x2 = max(x1, min(left + width, w))
                    y2 = max(y1, min(top + height, h))
                    if x2 > x1 and y2 > y1:
                        pygame.draw.rect(window, (0, 255, 0), (x1, y1, x2 - x1, y2 - y1), width=3)

                pygame.display.update()

    def _show_camera_until(self, duration_s: float) -> None:
        """Continuously grab and display camera frames for *duration_s* seconds.

        Keeps the pygame event loop alive so windows stay responsive and the user
        can reposition/move camera windows while checking the scene.
        """
        import pygame

        deadline = time.perf_counter() + duration_s
        while time.perf_counter() < deadline:
            # Process events so windows don't appear frozen/beachball
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return

            obs = self._get_observation()
            self.render(obs)
            # ~10 Hz refresh — fast enough for a live preview, light enough on CPU
            busy_wait(0.1)

    def close(self) -> None:
        """Close environment and disconnect robot."""
        if hasattr(self, "_render_windows") and self._render_windows:
            import pygame
            for win in self._render_windows.values():
                pygame.display.quit()
            self._render_windows.clear()
        if self.robot.is_connected:
            self.robot.disconnect()

    def get_raw_joint_positions(self) -> dict[str, float]:
        """Get raw joint positions."""
        return self._raw_joint_positions


def make_robot_env(cfg: HILSerlRobotEnvConfig) -> tuple[gym.Env, Any]:
    """Create robot environment from configuration.

    Args:
        cfg: Environment configuration.

    Returns:
        Tuple of (gym environment, teleoperator device).
    """
    # Check if this is a GymHIL simulation environment
    if cfg.name == "gym_hil":
        assert cfg.robot is None and cfg.teleop is None, "GymHIL environment does not support robot or teleop"
        import gym_hil  # noqa: F401

        # Extract gripper settings with defaults
        use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else True
        gripper_penalty = cfg.processor.gripper.gripper_penalty if cfg.processor.gripper is not None else 0.0

        env = gym.make(
            f"gym_hil/{cfg.task}",
            image_obs=True,
            render_mode="human",
            use_gripper=use_gripper,
            gripper_penalty=gripper_penalty,
        )

        return env, None

    # Real robot environment
    assert cfg.robot is not None, "Robot config must be provided for real robot environment"
    assert cfg.teleop is not None, "Teleop config must be provided for real robot environment"

    robot = make_robot_from_config(cfg.robot)
    teleop_device = make_teleoperator_from_config(cfg.teleop)
    teleop_device.connect()

    # Create base environment with safe defaults
    use_gripper = cfg.processor.gripper.use_gripper if cfg.processor.gripper is not None else True
    display_cameras = (
        cfg.processor.observation.display_cameras if cfg.processor.observation is not None else False
    )
    display_fps = (
        cfg.processor.observation.display_cameras_fps
        if cfg.processor.observation is not None
        else 10.0
    )
    camera_crop_params = (
        cfg.processor.image_preprocessing.crop_params_dict
        if cfg.processor.image_preprocessing is not None
        else None
    )
    reset_pose = cfg.processor.reset.fixed_reset_joint_positions if cfg.processor.reset is not None else None

    env = RobotEnv(
        robot=robot,
        use_gripper=use_gripper,
        display_cameras=display_cameras,
        display_fps=display_fps,
        camera_crop_params=camera_crop_params,
        reset_pose=reset_pose,
    )

    return env, teleop_device


def make_processors(
    env: gym.Env, teleop_device: Teleoperator | None, cfg: HILSerlRobotEnvConfig, device: str = "cpu"
) -> tuple[
    DataProcessorPipeline[EnvTransition, EnvTransition], DataProcessorPipeline[EnvTransition, EnvTransition]
]:
    """Create environment and action processors.

    Args:
        env: Robot environment instance.
        teleop_device: Teleoperator device for intervention.
        cfg: Processor configuration.
        device: Target device for computations.

    Returns:
        Tuple of (environment processor, action processor).
    """
    terminate_on_success = (
        cfg.processor.reset.terminate_on_success if cfg.processor.reset is not None else True
    )

    if cfg.name == "gym_hil":
        action_pipeline_steps = [
            InterventionActionProcessorStep(terminate_on_success=terminate_on_success),
            Torch2NumpyActionProcessorStep(),
        ]

        env_pipeline_steps = [
            Numpy2TorchActionProcessorStep(),
            VanillaObservationProcessorStep(),
            AddBatchDimensionProcessorStep(),
            DeviceProcessorStep(device=device),
        ]

        return DataProcessorPipeline(
            steps=env_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
        ), DataProcessorPipeline(
            steps=action_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
        )

    # Full processor pipeline for real robot environment
    # Get robot and motor information for kinematics
    motor_names = list(env.robot.bus.motors.keys())
    # Exclude gripper from kinematics: it doesn't affect the EE pose and the
    # teleop controls it independently. Including it causes IK instability/jitter.
    kin_joint_names = [n for n in motor_names if n != "gripper"]

    # Set up kinematics solver if inverse kinematics is configured
    kinematics_solver = None
    if cfg.processor.inverse_kinematics is not None:
        kinematics_solver = RobotKinematics(
            urdf_path=cfg.processor.inverse_kinematics.urdf_path,
            target_frame_name=cfg.processor.inverse_kinematics.target_frame_name,
            joint_names=kin_joint_names,
        )

    env_pipeline_steps = [VanillaObservationProcessorStep()]

    if cfg.processor.observation is not None:
        if cfg.processor.observation.add_joint_velocity_to_observation:
            env_pipeline_steps.append(JointVelocityProcessorStep(dt=1.0 / cfg.fps))
        if cfg.processor.observation.add_current_to_observation:
            env_pipeline_steps.append(MotorCurrentProcessorStep(robot=env.robot))

    if kinematics_solver is not None:
        env_pipeline_steps.append(
            ForwardKinematicsJointsToEEObservation(
                kinematics=kinematics_solver,
                motor_names=motor_names,
            )
        )

    if cfg.processor.image_preprocessing is not None:
        env_pipeline_steps.append(
            ImageCropResizeProcessorStep(
                crop_params_dict=cfg.processor.image_preprocessing.crop_params_dict,
                resize_size=cfg.processor.image_preprocessing.resize_size,
            )
        )

    # Add time limit processor if reset config exists
    if cfg.processor.reset is not None:
        env_pipeline_steps.append(
            TimeLimitProcessorStep(max_episode_steps=int(cfg.processor.reset.control_time_s * cfg.fps))
        )

    # Add gripper penalty processor if gripper config exists and enabled
    if cfg.processor.gripper is not None and cfg.processor.gripper.use_gripper:
        env_pipeline_steps.append(
            GripperPenaltyProcessorStep(
                penalty=cfg.processor.gripper.gripper_penalty,
                max_gripper_pos=cfg.processor.max_gripper_pos,
            )
        )

    if (
        cfg.processor.reward_classifier is not None
        and cfg.processor.reward_classifier.pretrained_path is not None
    ):
        env_pipeline_steps.append(
            RewardClassifierProcessorStep(
                pretrained_path=cfg.processor.reward_classifier.pretrained_path,
                device=device,
                success_threshold=cfg.processor.reward_classifier.success_threshold,
                success_reward=cfg.processor.reward_classifier.success_reward,
                terminate_on_success=terminate_on_success,
            )
        )

    env_pipeline_steps.append(AddBatchDimensionProcessorStep())
    env_pipeline_steps.append(DeviceProcessorStep(device=device))

    action_pipeline_steps = [
        AddTeleopEventsAsInfoStep(teleop_device=teleop_device),
    ]

    # Replace the entire delta-processing chain (GamepadController → ... → EE target)
    # with DirectJoystickToEEStep which reads joystick axes directly,
    # EXACTLY like set_reset_position.py — deadzone → step_size → EMA → EE target.
    if cfg.processor.inverse_kinematics is not None and kinematics_solver is not None:
        direct_ee_steps = [
            DirectJoystickToEEStep(
                kinematics=kinematics_solver,
                motor_names=motor_names,
                teleop_device=teleop_device,
                use_gripper=(
                    cfg.processor.gripper.use_gripper
                    if cfg.processor.gripper is not None
                    else True
                ),
                step_x=cfg.processor.inverse_kinematics.end_effector_step_sizes.get("x", 0.005),
                step_y=cfg.processor.inverse_kinematics.end_effector_step_sizes.get("y", 0.005),
                step_z=cfg.processor.inverse_kinematics.end_effector_step_sizes.get("z", 0.005),
                max_gripper_pos=cfg.processor.max_gripper_pos,
            ),
            EEBoundsAndSafety(
                end_effector_bounds=cfg.processor.inverse_kinematics.end_effector_bounds,
            ),
            JacobianIKRLStep(
                kinematics=kinematics_solver, motor_names=motor_names,
            ),
        ]
        action_pipeline_steps.extend(direct_ee_steps)
        action_pipeline_steps.append(RobotActionToPolicyActionProcessorStep(motor_names=motor_names))

    return DataProcessorPipeline(
        steps=env_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
    ), DataProcessorPipeline(
        steps=action_pipeline_steps, to_transition=identity_transition, to_output=identity_transition
    )


def step_env_and_process_transition(
    env: gym.Env,
    transition: EnvTransition,
    action: torch.Tensor,
    env_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    action_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
) -> EnvTransition:
    """
    Execute one step with processor pipeline.

    Args:
        env: The robot environment
        transition: Current transition state
        action: Action to execute
        env_processor: Environment processor
        action_processor: Action processor

    Returns:
        Processed transition with updated state.
    """

    # Create action transition
    transition[TransitionKey.ACTION] = action
    transition[TransitionKey.OBSERVATION] = (
        env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else {}
    )
    processed_action_transition = action_processor(transition)
    processed_action = processed_action_transition[TransitionKey.ACTION]

    obs, reward, terminated, truncated, info = env.step(processed_action)
    # info always set IS_INTERVENTION=False
    info.pop(TeleopEvents.IS_INTERVENTION, None)

    reward = reward + processed_action_transition[TransitionKey.REWARD]
    terminated = terminated or processed_action_transition[TransitionKey.DONE]
    truncated = truncated or processed_action_transition[TransitionKey.TRUNCATED]
    complementary_data = processed_action_transition[TransitionKey.COMPLEMENTARY_DATA].copy()
    new_info = processed_action_transition[TransitionKey.INFO].copy()
    new_info.update(info)

    new_transition = create_transition(
        observation=obs,
        action=processed_action,
        reward=reward,
        done=terminated,
        truncated=truncated,
        info=new_info,
        complementary_data=complementary_data,
    )
    new_transition = env_processor(new_transition)

    return new_transition


def _print_status_bar(state: str, episode_idx: int, total: int, episode_step: int,
                      episode_time: float, counts: dict, control_time_s: float = 0.0):
    """Print a clear status line showing current recording state."""
    state_icons = {
        "WAITING":   "\033[33m[WAITING]\033[0m   ",    # Yellow
        "RECORDING": "\033[32m[REC ●]\033[0m     ",     # Green
        "SAVING":    "\033[36m[SAVING...]\033[0m ",     # Cyan
        "RESETTING": "\033[35m[RESETTING]\033[0m ",     # Magenta
        "RERECORD":  "\033[31m[DISCARDING]\033[0m",     # Red
    }
    icon = state_icons.get(state, f"[{state}]")
    s = counts.get("success", 0)
    n = counts.get("near_success", 0)
    f = counts.get("failure", 0)
    saved = s + n + f

    parts = [
        icon,
        f"Ep {episode_idx + 1}/{total}",
    ]
    if state == "RECORDING":
        parts.append(f"step={episode_step}")
        if control_time_s > 0:
            remaining = max(0, control_time_s - episode_time)
            parts.append(f"time={episode_time:.0f}s/{control_time_s:.0f}s (left {remaining:.0f}s)")
        else:
            parts.append(f"time={episode_time:.1f}s")
    parts.append(f"| saved={saved} (Y:{s} B:{n} A:{f})")

    line = "  ".join(parts)
    # Overwrite current line
    print(f"\r{line}    ", end="", flush=True)


def _print_banner():
    """Print the controls banner."""
    print("\n" + "=" * 60)
    print("              OFFLINE DATA RECORDING")
    print("=" * 60)
    print("  LEFT STICK    : X-Y plane movement")
    print("  RIGHT STICK   : Z axis (up/down)")
    print("  LT / RT       : Open / Close gripper")
    print("-" * 60)
    print("  START (btn 7) : Start recording current episode")
    print("  Y     (btn 3) : SUCCESS   -> save to success/")
    print("  B     (btn 1) : NEAR      -> save to near_success/")
    print("  A     (btn 0) : FAILURE   -> save to failure/")
    print("  X     (btn 2) : RERECORD  -> discard & redo")
    print("=" * 60)


@dataclass
class DirectJoystickToEEStep(ProcessorStep):
    """
    Converts a control input (policy action OR human teleop) into an EE target
    for the robot, then passes it through EMA filtering and IK.

    When IS_INTERVENTION is False (default): uses the policy action tensor from
    the transition as a normalized [-1, 1] delta, scaled by step_sizes.
    When IS_INTERVENTION is True: reads the human teleop device (gamepad joystick
    or keyboard_ee) to get the delta.

    In both cases, the same EMA → FK → accumulate → EE target pipeline is used.
    """
    kinematics: RobotKinematics
    motor_names: list[str]
    teleop_device: Teleoperator | None = None
    step_x: float = 0.005
    step_y: float = 0.005
    step_z: float = 0.005
    deadzone: float = 0.1
    delta_filter_alpha: float = 0.3
    max_gripper_pos: float = 100.0
    use_gripper: bool = True

    # Internal state
    abs_target: np.ndarray | None = field(default=None, init=False, repr=False)
    filt_delta: np.ndarray = field(default_factory=lambda: np.zeros(3), init=False, repr=False)
    prev_enabled: bool = field(default=False, init=False, repr=False)
    _joystick: object = field(default=None, init=False, repr=False)

    def reset(self):
        self.abs_target = None
        self.filt_delta = np.zeros(3)
        self.prev_enabled = False

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

    def _get_joystick(self):
        """Lazily obtain a pygame joystick handle, or None if unavailable."""
        if self._joystick is not None:
            return self._joystick
        import pygame
        if self.teleop_device is not None:
            gp = getattr(self.teleop_device, "gamepad", None)
            js = getattr(gp, "joystick", None)
            if js is not None:
                self._joystick = js
                return js
        if not pygame.get_init():
            pygame.init()
        if not pygame.joystick.get_init():
            pygame.joystick.init()
        if pygame.joystick.get_count() > 0:
            js = pygame.joystick.Joystick(0)
            js.init()
            self._joystick = js
            return js
        return None

    def _read_human_input(self, observation: dict) -> tuple[list[float], float, float]:
        """Read delta from human teleop device (gamepad or keyboard_ee).

        Returns:
            (raw_action_3d, gripper_pos, gripper_action)
            raw_action_3d: normalized [-1, 1] values for x, y, z
        """
        import pygame

        joystick = self._get_joystick()
        if joystick is not None:
            pygame.event.pump()
            lx = joystick.get_axis(0)
            ly = joystick.get_axis(1)
            rz = joystick.get_axis(4)
            lx = 0.0 if abs(lx) < self.deadzone else lx
            ly = 0.0 if abs(ly) < self.deadzone else ly
            rz = 0.0 if abs(rz) < self.deadzone else rz
            raw_action = [float(-ly), float(-lx), float(-rz)]

            gripper_pos = float(observation.get("gripper.pos", 50.0))
            if not self.use_gripper:
                return raw_action, gripper_pos, 1.0
            lt = joystick.get_axis(2)
            rt = joystick.get_axis(5)
            gripper_action = 1.0
            if lt > 0.0:
                gripper_pos = min(gripper_pos + 2.0, self.max_gripper_pos)
                gripper_action = 2.0
            elif rt > 0.0:
                gripper_pos = max(gripper_pos - 2.0, 0.0)
                gripper_action = 0.0
            return raw_action, gripper_pos, gripper_action

        if self.teleop_device is not None and hasattr(self.teleop_device, "get_action"):
            action_dict = self.teleop_device.get_action()
            raw_action = [
                float(action_dict.get("delta_x", 0.0)),
                float(action_dict.get("delta_y", 0.0)),
                float(action_dict.get("delta_z", 0.0)),
            ]
            gripper_action = float(action_dict.get("gripper", 1.0))
            gripper_pos = float(observation.get("gripper.pos", 50.0))
            if gripper_action == 2.0:
                gripper_pos = min(gripper_pos + 2.0, self.max_gripper_pos)
            elif gripper_action == 0.0:
                gripper_pos = max(gripper_pos - 2.0, 0.0)
            return raw_action, gripper_pos, gripper_action

        return [0.0, 0.0, 0.0], float(observation.get("gripper.pos", 50.0)), 1.0

    def _read_policy_input(
        self, policy_action: torch.Tensor | None, observation: dict
    ) -> tuple[list[float], float, float]:
        """Extract delta from the policy action tensor.

        The policy outputs 3D values in [-1, 1] (tanh). An optional 4th
        dimension encodes the gripper command.

        Returns:
            (raw_action_3d, gripper_pos, gripper_action)
        """
        if policy_action is not None and isinstance(policy_action, torch.Tensor):
            a = policy_action.detach().cpu().flatten().numpy()
            raw_action = [float(a[0]), float(a[1]), float(a[2])]
            gripper_action = float(a[3]) if len(a) > 3 else 1.0
        else:
            raw_action = [0.0, 0.0, 0.0]
            gripper_action = 1.0

        gripper_pos = float(observation.get("gripper.pos", 50.0))
        if not self.use_gripper:
            return raw_action, gripper_pos, 1.0
        if gripper_action == 2.0:
            gripper_pos = min(gripper_pos + 2.0, self.max_gripper_pos)
        elif gripper_action == 0.0:
            gripper_pos = max(gripper_pos - 2.0, 0.0)

        return raw_action, gripper_pos, gripper_action

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        observation = new_transition.get(TransitionKey.OBSERVATION, {})
        info = new_transition.get(TransitionKey.INFO, {})
        is_intervention = info.get(TeleopEvents.IS_INTERVENTION, False)

        policy_action = new_transition.get(TransitionKey.ACTION)

        # --- Determine control source ---
        if is_intervention:
            raw_action, gripper_pos, gripper_action = self._read_human_input(observation)
        else:
            raw_action, gripper_pos, gripper_action = self._read_policy_input(policy_action, observation)

        # --- Convert normalized action to EE delta ---
        delta_p = np.array([
            raw_action[0] * self.step_x,
            raw_action[1] * self.step_y,
            raw_action[2] * self.step_z,
        ])

        # --- EMA filter (use weaker smoothing for policy to reduce lag) ---
        enabled = np.linalg.norm(delta_p) > 1e-6
        xy_active = abs(delta_p[0]) > 1e-6 or abs(delta_p[1]) > 1e-6
        z_active = abs(delta_p[2]) > 1e-6
        if enabled:
            alpha = self.delta_filter_alpha if is_intervention else 0.3
            self.filt_delta = alpha * delta_p + (1.0 - alpha) * self.filt_delta
        else:
            self.filt_delta = np.zeros(3)

        # Debug: print policy raw action and EE position
        if not is_intervention and enabled and hasattr(self, '_debug_count'):
            self._debug_count += 1
            if self._debug_count % 30 == 0:
                print(f"\n[POLICY] raw={[f'{x:.3f}' for x in raw_action]} "
                      f"delta_p={[f'{x:.5f}' for x in delta_p]} "
                      f"filt={[f'{x:.5f}' for x in self.filt_delta]}")
        if not hasattr(self, '_debug_count'):
            self._debug_count = 0

        # --- Current EE from FK on measured joints ---
        q_meas = np.array(
            [float(v) for k, v in observation.items()
             if isinstance(k, str) and k.endswith(".pos")],
            dtype=np.float64,
        )
        t_curr = self.kinematics.forward_kinematics(q_meas)

        # --- Initialize / reseed abs_target ---
        if self.abs_target is None:
            self.abs_target = t_curr.copy()
        if enabled and not self.prev_enabled:
            if xy_active and not z_active:
                self.abs_target[:3, 3][:2] = t_curr[:3, 3][:2]
            elif z_active and not xy_active:
                self.abs_target[2, 3] = t_curr[2, 3]
            else:
                self.abs_target[:3, 3] = t_curr[:3, 3]

        # --- Accumulate ---
        if enabled:
            self.abs_target[:3, 3] = self.abs_target[:3, 3] + self.filt_delta
        self.prev_enabled = enabled

        # --- Build EE action ---
        desired = t_curr.copy()
        desired[:3, 3] = self.abs_target[:3, 3]
        pos = desired[:3, 3]
        tw = Rotation.from_matrix(desired[:3, :3]).as_rotvec()
        ee_action: dict = {}
        ee_action["ee.x"] = float(pos[0])
        ee_action["ee.y"] = float(pos[1])
        ee_action["ee.z"] = float(pos[2])
        ee_action["ee.wx"] = float(tw[0])
        ee_action["ee.wy"] = float(tw[1])
        ee_action["ee.wz"] = float(tw[2])
        ee_action["ee.gripper_pos"] = float(gripper_pos)
        new_transition[TransitionKey.ACTION] = ee_action

        # XYZ is normalized to [-1, 1]; the optional gripper command uses 0/1/2.
        cd = dict(new_transition.get(TransitionKey.COMPLEMENTARY_DATA, {}))
        recorded_action = [raw_action[0], raw_action[1], raw_action[2]]
        if self.use_gripper:
            recorded_action.append(gripper_action)
        cd["teleop_action"] = torch.tensor(recorded_action, dtype=torch.float32)
        new_transition[TransitionKey.COMPLEMENTARY_DATA] = cd

        # --- Termination logic ---
        terminate_episode = info.get(TeleopEvents.TERMINATE_EPISODE, False)
        success = info.get(TeleopEvents.SUCCESS, False)
        new_transition[TransitionKey.DONE] = bool(terminate_episode) or success
        new_transition[TransitionKey.REWARD] = float(success)

        return new_transition


@dataclass
class JacobianIKRLStep(RobotActionProcessorStep):
    """
    Iterative Jacobian IK — same algorithm as set_reset_position.py.
    Reads measured joint positions, computes joint targets from EE target.
    """
    kinematics: RobotKinematics
    motor_names: list[str]
    ik_iters: int = 10
    damping: float = 0.01
    max_joint_step_deg: float = 5.0

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

    def action(self, action: RobotAction) -> RobotAction:
        observation = self._current_transition.get(TransitionKey.OBSERVATION, {}).copy()

        x = action.pop("ee.x")
        y = action.pop("ee.y")
        z = action.pop("ee.z")
        wx = action.pop("ee.wx")
        wy = action.pop("ee.wy")
        wz = action.pop("ee.wz")
        gripper_pos = action.pop("ee.gripper_pos")

        q_curr_deg = np.array(
            [float(v) for k, v in observation.items()
             if isinstance(k, str) and k.endswith(".pos")],
            dtype=np.float64,
        )

        t_des = np.eye(4, dtype=np.float64)
        t_des[:3, :3] = Rotation.from_rotvec([wx, wy, wz]).as_matrix()
        t_des[:3, 3] = [x, y, z]

        q_target = q_curr_deg.copy()
        for _ in range(self.ik_iters):
            t_iter = self.kinematics.forward_kinematics(q_target)
            err = t_des[:3, 3] - t_iter[:3, 3]
            if float(np.linalg.norm(err)) < 1e-4:
                break
            q_target = self.kinematics.jacobian_ik_position(q_target, err, damping=self.damping)

        # Clamp joint step to prevent jerky motion
        joint_delta = q_target - q_curr_deg
        joint_delta = np.clip(joint_delta, -self.max_joint_step_deg, self.max_joint_step_deg)
        q_target = q_curr_deg + joint_delta

        for i, name in enumerate(self.motor_names):
            if name != "gripper":
                action[f"{name}.pos"] = float(q_target[i])
            else:
                action["gripper.pos"] = float(gripper_pos)

        return action


def control_loop(
    env: gym.Env,
    env_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    action_processor: DataProcessorPipeline[EnvTransition, EnvTransition],
    teleop_device: Teleoperator,
    cfg: GymManipulatorConfig,
) -> None:
    """Main control loop for robot environment interaction.
    if cfg.mode == "record": then datasets will be created per category (success/near_success/failure)

    Args:
     env: The robot environment
     env_processor: Environment processor
     action_processor: Action processor
     teleop_device: Teleoperator device
     cfg: gym_manipulator configuration
    """
    dt = 1.0 / cfg.env.fps

    _print_banner()

    # Get control_time_s for countdown display
    control_time_s = 0.0
    if cfg.env.processor.reset is not None:
        control_time_s = cfg.env.processor.reset.control_time_s

    # Reset environment and processors
    print("\n\033[35m>>> Resetting robot to start position...\033[0m")
    obs, info = env.reset()
    complementary_data = (
        {"raw_joint_positions": info.pop("raw_joint_positions")} if "raw_joint_positions" in info else {}
    )
    env_processor.reset()
    action_processor.reset()

    # Process initial observation
    transition = create_transition(observation=obs, info=info, complementary_data=complementary_data)
    transition = env_processor(data=transition)

    # Determine if gripper is used
    use_gripper = cfg.env.processor.gripper.use_gripper if cfg.env.processor.gripper is not None else True

    datasets = {}
    # Episodes already on disk per category (for showing on-disk totals, not just
    # this session's new episodes, in the status bar).
    existing_counts = {"success": 0, "near_success": 0, "failure": 0}
    if cfg.mode == "record":

        # Register cleanup so datasets are finalized even on Ctrl+C
        def _finalize_datasets():
            if datasets:
                for ds in datasets.values():
                    ds.stop_image_writer()
                    ds.finalize()
        atexit.register(_finalize_datasets)
        action_features = teleop_device.action_features
        features = {
            ACTION: action_features,
            REWARD: {"dtype": "float32", "shape": (1,), "names": None},
            DONE: {"dtype": "bool", "shape": (1,), "names": None},
        }
        if use_gripper:
            features["complementary_info.discrete_penalty"] = {
                "dtype": "float32",
                "shape": (1,),
                "names": ["discrete_penalty"],
            }

        for key, value in transition[TransitionKey.OBSERVATION].items():
            if key == OBS_STATE:
                features[key] = {
                    "dtype": "float32",
                    "shape": value.squeeze(0).shape,
                    "names": None,
                }
            if "image" in key:
                features[key] = {
                    "dtype": "video",
                    "shape": value.squeeze(0).shape,
                    "names": ["channels", "height", "width"],
                }

        # Determine base root path
        from pathlib import Path
        if cfg.dataset.root is not None:
            base_root = Path(cfg.dataset.root)
        else:
            base_root = Path.home() / ".cache" / "huggingface" / "lerobot" / cfg.dataset.repo_id

        # Create or load datasets. If the target directory already holds recorded
        # data we LOAD and APPEND to it (never overwrite). We only recreate a
        # directory that is genuinely empty (no episodes and no parquet data), and
        # we refuse to delete anything that looks like real data.
        import json as _json

        def _has_recorded_data(root: Path) -> bool:
            info_path = root / "meta" / "info.json"
            if info_path.is_file():
                try:
                    if _json.loads(info_path.read_text()).get("total_episodes", 0) > 0:
                        return True
                except Exception:
                    pass
            data_dir = root / "data"
            return data_dir.is_dir() and any(data_dir.rglob("*.parquet"))

        for cat in ["success", "near_success", "failure"]:
            cat_root = base_root / cat
            cat_repo_id = cfg.dataset.repo_id + f"_{cat}"
            loaded_existing = False
            if cat_root.is_dir() and _has_recorded_data(cat_root):
                # Existing data -> append. If loading fails, STOP rather than risk
                # clobbering it.
                try:
                    datasets[cat] = LeRobotDataset.resume(cat_repo_id, root=cat_root)
                    datasets[cat].start_image_writer(num_processes=0, num_threads=4)
                    n_eps = datasets[cat].meta.total_episodes
                    existing_counts[cat] = n_eps
                    print(f"\033[33m  Loaded existing [{cat}]: {n_eps} episodes — appending\033[0m")
                    loaded_existing = True
                except Exception as e:
                    print(f"\033[31m  Failed to load existing [{cat}] at {cat_root}: {e}\033[0m")
                    print(f"\033[31m  Refusing to overwrite. Back up or move it, then retry.\033[0m")
                    raise
            elif cat_root.is_dir():
                # Directory exists but has no recorded episodes -> safe to recreate.
                print(f"\033[33m  Existing [{cat}] is empty — recreating\033[0m")
                shutil.rmtree(cat_root)
            if not loaded_existing:
                datasets[cat] = LeRobotDataset.create(
                    cat_repo_id,
                    cfg.env.fps,
                    root=cat_root,
                    use_videos=True,
                    image_writer_threads=4,
                    image_writer_processes=0,
                    features=features,
                )

        print(f"\nDataset paths:")
        print(f"  Success:      {base_root / 'success'}")
        print(f"  Near success: {base_root / 'near_success'}")
        print(f"  Failure:      {base_root / 'failure'}")

    episode_idx = 0
    episode_step = 0
    episode_start_time = time.perf_counter()
    episode_frames = []
    episode_label = None
    # Seed with on-disk totals so the status bar shows existing + this session's
    # new episodes. episode_idx (below) stays session-relative for the "Ep X/Y"
    # progress against num_episodes_to_record.
    episode_counts = {**existing_counts, "rerecord": 0}

    # Recording state: start in WAITING, user presses START to begin recording
    is_recording = False
    has_gamepad = hasattr(teleop_device, "gamepad") and teleop_device.gamepad is not None
    # Seed the START edge detector with the button's current state (not False) and
    # flush any events queued during setup, so a START held at launch can't latch a
    # spurious "begin recording" on the first iteration.
    if has_gamepad:
        import pygame
        pygame.event.clear()
        pygame.event.pump()
        _prev_btn_start = bool(teleop_device.gamepad.joystick.get_button(7))
    else:
        _prev_btn_start = False
    consecutive_errors = 0  # transient serial/camera failures; bail out if the bus is dead

    print(f"\n\033[33m>>> Ep {episode_idx + 1}/{cfg.dataset.num_episodes_to_record}: "
          f"Press START to begin recording\033[0m")
    _print_status_bar("WAITING", episode_idx, cfg.dataset.num_episodes_to_record,
                      0, 0.0, episode_counts, control_time_s)

    while episode_idx < cfg.dataset.num_episodes_to_record:
        step_start_time = time.perf_counter()

        # --- Detect START press via polling with rising-edge detection ---
        # GamepadController's event-based START toggle would set
        # intervention_flag=False (breaking control). We poll the button
        # directly instead. pygame.event.pump() refreshes hardware state
        # without consuming events from the queue.
        if has_gamepad:
            import pygame
            pygame.event.pump()
            btn_start = teleop_device.gamepad.joystick.get_button(7)
            if btn_start and not _prev_btn_start and not is_recording:
                is_recording = True
                episode_start_time = time.perf_counter()
                episode_step = 0
                episode_frames = []
                # Restart the env processor so the control-time limit (and the
                # joint-velocity baseline) count from the moment recording begins,
                # not from when the robot finished resetting. Without this, time
                # spent in WAITING is silently subtracted from the episode budget.
                env_processor.reset()
                print(f"\n\033[32m>>> REC started! Control the robot, then press Y/B/A/X to end.\033[0m")
            _prev_btn_start = btn_start

        # Create a neutral action (no movement)
        neutral_action = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
        if use_gripper:
            neutral_action = torch.cat([neutral_action, torch.tensor([1.0])])  # Gripper stay

        # Use the new step function. Serial (ConnectionError/RuntimeError) and
        # camera (TimeoutError) glitches must not kill an in-progress recording:
        # skip the frame and retry. Only a persistently dead bus aborts the run.
        try:
            _step_t0 = time.perf_counter()
            transition = step_env_and_process_transition(
                env=env,
                transition=transition,
                action=neutral_action,
                env_processor=env_processor,
                action_processor=action_processor,
            )
            # Heartbeat: a healthy step is ~dt. If the env step (robot serial +
            # camera read + IK) ever blocks, this prints how long it stalled so a
            # freeze is pinpointable instead of silent.
            _step_dur = time.perf_counter() - _step_t0
            if _step_dur > max(0.5, 5 * dt):
                print(f"\n[SLOW] env step took {_step_dur:.2f}s "
                      f"(expected ~{dt:.3f}s) — robot serial or camera stalled")
            consecutive_errors = 0
        except (ConnectionError, RuntimeError, TimeoutError) as e:
            consecutive_errors += 1
            print(f"\n[WARN] step failed ({consecutive_errors}/10), skipping frame: {e}")
            if consecutive_errors >= 10:
                print("\n[ERROR] Too many consecutive hardware errors; stopping recording.")
                break
            busy_wait(dt - (time.perf_counter() - step_start_time))
            continue
        terminated = transition.get(TransitionKey.DONE, False)
        truncated = transition.get(TransitionKey.TRUNCATED, False)

        info = transition.get(TransitionKey.INFO, {})

        # Before START: only the START button matters. Ignore end-episode buttons
        # (Y/B/A/X) and the time limit so a stray press in WAITING doesn't trigger a
        # disruptive robot reset. The user can freely reposition, then press START.
        if not is_recording:
            terminated = False
            truncated = False
            info = {}

        # Only record frames when actively recording
        if is_recording and cfg.mode == "record":
            observations = {
                k: v.squeeze(0).cpu()
                for k, v in transition[TransitionKey.OBSERVATION].items()
                if isinstance(v, torch.Tensor)
            }
            # Use teleop_action if available, otherwise use the action from the transition
            action_to_record = transition[TransitionKey.COMPLEMENTARY_DATA].get(
                "teleop_action", transition[TransitionKey.ACTION]
            )
            frame = {
                **observations,
                ACTION: action_to_record.cpu(),
                REWARD: np.array([transition[TransitionKey.REWARD]], dtype=np.float32),
                DONE: np.array([terminated or truncated], dtype=bool),
            }
            if use_gripper:
                discrete_penalty = transition[TransitionKey.COMPLEMENTARY_DATA].get("discrete_penalty", 0.0)
                frame["complementary_info.discrete_penalty"] = np.array([discrete_penalty], dtype=np.float32)

            frame["task"] = cfg.dataset.task
            episode_frames.append(frame)
            episode_step += 1

        # Detect label from info (set by button press that also triggers termination)
        if info.get(TeleopEvents.SUCCESS, False):
            episode_label = "success"
        elif info.get(TeleopEvents.NEAR_SUCCESS, False):
            episode_label = "near_success"
        elif info.get(TeleopEvents.RERECORD_EPISODE, False):
            episode_label = "rerecord"
        elif terminated and episode_label is None:
            episode_label = "failure"

        # Update status bar during recording
        if is_recording:
            elapsed = time.perf_counter() - episode_start_time
            _print_status_bar("RECORDING", episode_idx, cfg.dataset.num_episodes_to_record,
                              episode_step, elapsed, episode_counts, control_time_s)

        # Handle episode termination
        if terminated or truncated:
            episode_time = time.perf_counter() - episode_start_time
            # Default to failure if no label was set (timeout)
            if episode_label is None:
                episode_label = "failure"

            if cfg.mode == "record" and datasets:
                if episode_label == "rerecord":
                    _print_status_bar("RERECORD", episode_idx, cfg.dataset.num_episodes_to_record,
                                      episode_step, episode_time, episode_counts, control_time_s)
                    print(f"\n\033[31m>>> RERECORD: discarded {len(episode_frames)} frames\033[0m")
                    episode_counts["rerecord"] += 1
                    episode_frames = []
                elif not is_recording:
                    # Timeout happened before user pressed START — just reset, don't count
                    print(f"\n\033[33m>>> Timeout before recording started, resetting...\033[0m")
                    episode_frames = []
                else:
                    # Save data
                    _print_status_bar("SAVING", episode_idx, cfg.dataset.num_episodes_to_record,
                                      episode_step, episode_time, episode_counts, control_time_s)

                    # Set reward=1 for success episodes in the last frame
                    if episode_label == "success" and episode_frames:
                        episode_frames[-1][REWARD] = np.array([1.0], dtype=np.float32)

                    target_dataset = datasets[episode_label]
                    for frame in episode_frames:
                        target_dataset.add_frame(frame)
                    target_dataset.save_episode()

                    episode_idx += 1
                    episode_counts[episode_label] += 1

                    label_colors = {"success": "\033[32m", "near_success": "\033[36m", "failure": "\033[31m"}
                    color = label_colors.get(episode_label, "")
                    print(f"\n{color}>>> Ep {episode_idx}: {episode_label.upper()} "
                          f"({len(episode_frames)} frames, {episode_time:.1f}s) "
                          f"-> saved to {episode_label}/\033[0m")

                    s = episode_counts["success"]
                    n = episode_counts["near_success"]
                    f = episode_counts["failure"]
                    total_saved = s + n + f
                    print(f"    Totals: saved={total_saved} | "
                          f"Y(success)={s}  B(near)={n}  A(fail)={f}  "
                          f"X(rerecord)={episode_counts['rerecord']}")
                    episode_frames = []
            else:
                episode_idx += 1

            # Reset state for next episode
            episode_step = 0
            episode_label = None
            is_recording = False

            # Reset robot
            if episode_idx < cfg.dataset.num_episodes_to_record:
                _print_status_bar("RESETTING", episode_idx, cfg.dataset.num_episodes_to_record,
                                  0, 0.0, episode_counts, control_time_s)
                print(f"\n\033[35m>>> Resetting robot...\033[0m")

                obs, info = env.reset()
                env_processor.reset()
                action_processor.reset()

                transition = create_transition(observation=obs, info=info)
                transition = env_processor(transition)

                episode_start_time = time.perf_counter()
                # Reset the START edge detector cleanly. Any START press/hold that
                # happened DURING reset (e.g. while the camera-preview loop was
                # draining pygame events) must not be mistaken for a fresh press:
                # flush the queued events, then seed _prev_btn_start with the button's
                # CURRENT state so a held button requires a release+press to fire an
                # edge. Seeding False here would latch a spurious edge on the next
                # iteration if START was still held across the reset->WAITING boundary.
                if has_gamepad:
                    import pygame
                    pygame.event.clear()
                    pygame.event.pump()
                    _prev_btn_start = bool(teleop_device.gamepad.joystick.get_button(7))
                else:
                    _prev_btn_start = False

                print(f"\033[33m>>> Ep {episode_idx + 1}/{cfg.dataset.num_episodes_to_record}: "
                      f"Press START to begin recording\033[0m")
                _print_status_bar("WAITING", episode_idx, cfg.dataset.num_episodes_to_record,
                                  0, 0.0, episode_counts, control_time_s)

        # Maintain fps timing
        busy_wait(dt - (time.perf_counter() - step_start_time))

    # Finalize datasets (flush & encode videos)
    if datasets:
        for ds in datasets.values():
            ds.stop_image_writer()
            ds.finalize()

    # Print summary
    print("\n" + "=" * 60)
    print("              RECORDING COMPLETE!")
    print("=" * 60)
    print(f"  Total episodes saved: {sum(episode_counts[k] for k in ['success', 'near_success', 'failure'])}")
    print(f"    \033[32mSUCCESS\033[0m     : {episode_counts['success']}")
    print(f"    \033[36mNEAR_SUCCESS\033[0m: {episode_counts['near_success']}")
    print(f"    \033[31mFAILURE\033[0m     : {episode_counts['failure']}")
    print(f"    RERECORD    : {episode_counts['rerecord']}")
    print(f"\n  Data saved to:")
    print(f"    {cfg.dataset.root}/success/")
    print(f"    {cfg.dataset.root}/near_success/")
    print(f"    {cfg.dataset.root}/failure/")
    print("=" * 60 + "\n")

    if datasets and cfg.dataset.push_to_hub:
        logging.info("Pushing datasets to hub")
        for ds in datasets.values():
            ds.push_to_hub()

    if cfg.mode == "record":
        # Bypass interpreter finalization after a successful recording.  All
        # parquet writers are closed, videos encoded, and image-writer threads
        # joined above, so nothing is lost by skipping the normal shutdown.
        # Letting pyav/SVT, OpenCV or torch tear down during CPython's
        # finalization window can abort the whole process with
        # "FATAL: exception not rethrown" (SIGABRT) even though the data is
        # complete — which the parent pipeline then mistakes for a failure.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def replay_trajectory(
    env: gym.Env, action_processor: DataProcessorPipeline, cfg: GymManipulatorConfig
) -> None:
    """Replay recorded trajectory on robot environment."""
    assert cfg.dataset.replay_episode is not None, "Replay episode must be provided for replay"

    dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=[cfg.dataset.replay_episode],
        download_videos=False,
    )
    episode_frames = dataset.hf_dataset.filter(lambda x: x["episode_index"] == cfg.dataset.replay_episode)
    actions = episode_frames.select_columns(ACTION)

    _, info = env.reset()

    for action_data in actions:
        start_time = time.perf_counter()
        transition = create_transition(
            observation=env.get_raw_joint_positions() if hasattr(env, "get_raw_joint_positions") else {},
            action=action_data[ACTION],
        )
        transition = action_processor(transition)
        env.step(transition[TransitionKey.ACTION])
        busy_wait(1 / cfg.env.fps - (time.perf_counter() - start_time))


@parser.wrap()
def main(cfg: GymManipulatorConfig) -> None:
    """Main entry point for gym manipulator script."""
    env, teleop_device = make_robot_env(cfg.env)
    env_processor, action_processor = make_processors(env, teleop_device, cfg.env, cfg.device)

    print("Environment observation space:", env.observation_space)
    print("Environment action space:", env.action_space)
    print("Environment processor:", env_processor)
    print("Action processor:", action_processor)

    if cfg.mode == "replay":
        replay_trajectory(env, action_processor, cfg)
        exit()

    control_loop(env, env_processor, action_processor, teleop_device, cfg)


if __name__ == "__main__":
    main()
