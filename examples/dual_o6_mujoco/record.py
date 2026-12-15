"""Record a dual-arm O6 simulation with joint sliders or a short scripted motion."""

import argparse
import math
import time
from pathlib import Path

from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from linker_lerobot.robots import DualO6Mujoco, DualO6MujocoConfig


def step(robot, dataset, obs, targets, task):
    # A row pairs the observation before the physics step with the accepted target.
    sent = robot.send_action(targets)
    if dataset is not None:
        dataset.add_frame(
            {
                **build_dataset_frame(dataset.features, obs, "observation"),
                **build_dataset_frame(dataset.features, sent, "action"),
                "task": task,
            }
        )


def scripted_episode(robot, dataset, frames, task, initial_positions=None):
    robot.reset(initial_positions)
    obs = robot.get_observation()
    start = {key: obs[key] for key in robot.action_features}
    limits = robot.action_limits
    for idx in range(frames):
        # Open/close both hands and move the wrists within a small part of their travel.
        phase = (1 - math.cos(2 * math.pi * idx / (frames - 1))) / 2
        targets = start.copy()
        for key in start:
            if "_hand." in key or "joint_7." in key:
                low, high = limits[key]
                endpoint = high if high - start[key] > start[key] - low else low
                targets[key] += (endpoint - start[key]) * 0.2 * phase
        step(robot, dataset, obs, targets, task)
        obs = robot.get_observation()
    dataset.save_episode()


def teach(robot, dataset, fps, task, initial_positions=None):
    import tkinter as tk

    from PIL import Image, ImageTk

    window = tk.Tk()
    window.title("MuJoCo - Dual arm + O6")
    control = tk.Frame(window)
    control.pack()
    camera_panel = tk.Frame(window)
    camera_panel.pack()
    cameras = {}
    for i, name in enumerate(robot.cameras):
        tk.Label(camera_panel, text=name).grid(row=0, column=i)
        cameras[name] = tk.Label(camera_panel)
        cameras[name].grid(row=1, column=i)
    sliders = {}
    for side_index, side in enumerate(("left", "right")):
        keys = [key for key in robot.action_features if key.startswith(f"{side}_")]
        panel = tk.LabelFrame(control, text=side.capitalize())
        panel.grid(row=0, column=side_index)
        for i, key in enumerate(keys):
            lo, hi = robot.action_limits[key]
            tk.Label(panel, text=key.split(".")[1]).grid(row=i, column=0, sticky="e")
            slider = tk.Scale(panel, from_=lo, to=hi, resolution=0.001, orient="horizontal", length=180)
            slider.grid(row=i, column=1)
            sliders[key] = slider

    def reset():
        robot.reset(initial_positions)
        obs = robot.get_observation()
        for key, slider in sliders.items():
            slider.set(obs[key])

    reset()
    status = tk.StringVar(value="Ready")
    buttons = tk.Frame(window)
    buttons.pack()
    choice = None

    def select(value):
        nonlocal choice
        choice = value

    tk.Button(buttons, text="Record", command=lambda: select("record")).pack(side="left")
    tk.Button(buttons, text="Save episode", command=lambda: select("save")).pack(side="left")
    tk.Button(buttons, text="Discard / reset", command=lambda: select("discard")).pack(side="left")
    tk.Label(buttons, textvariable=status).pack(side="left")
    window.protocol("WM_DELETE_WINDOW", lambda: select("close"))
    recording = False
    count = 0
    try:
        while True:
            tick = time.monotonic()
            window.update()
            if choice == "close":
                break
            if choice == "record" and not recording:
                if initial_positions is not None:
                    reset()
                recording = True
            if choice == "discard" or (choice == "save" and count):
                if choice == "save":
                    dataset.save_episode()
                elif count:
                    dataset.clear_episode_buffer()
                recording = False
                count = 0
                reset()
            choice = None
            obs = robot.get_observation()
            for name, label in cameras.items():
                img = Image.fromarray(obs[name])
                img.thumbnail((256, 192))
                label.image = ImageTk.PhotoImage(img)
                label.configure(image=label.image)
            step(robot, dataset if recording else None, obs, {k: s.get() for k, s in sliders.items()}, task)
            if recording:
                count += 1
            status.set(f"{dataset.num_episodes} saved · " + (f"Recording {count}" if recording else "Ready"))
            time.sleep(max(0, 1 / fps - (time.monotonic() - tick)))
    finally:
        if count:
            dataset.clear_episode_buffer()
        window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--workcell", type=Path, help="Optional MuJoCo asset mapping TOML")
    parser.add_argument(
        "--initial-pose", type=Path, help="Initial pose JSON with named radian joint positions"
    )
    parser.add_argument("--root", type=Path, required=True, help="New directory for the local dataset")
    parser.add_argument("--repo-id", default="local/dual_o6")
    parser.add_argument("--task", help="Task instruction stored with each episode")
    parser.add_argument("--fps", type=int, default=30)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--push-ball", action="store_true", help="Record a scripted right-hand push of the yellow ball"
    )
    mode.add_argument("--scripted", action="store_true", help="Record a repeatable joint-motion smoke test")
    parser.add_argument(
        "--frames", type=int, help="Frames per scripted episode (joint motion: 90, push: 9 seconds at --fps)"
    )
    parser.add_argument("--episodes", type=int, default=1, help="Number of scripted episodes")
    args = parser.parse_args()
    if args.frames is None:
        args.frames = 9 * args.fps if args.push_ball else 90
    if args.root.exists():
        parser.error(f"Dataset directory already exists: {args.root}")
    if args.fps <= 0 or args.frames < 2 or args.episodes < 1:
        parser.error("Use positive fps and episodes, and at least two frames")
    if not (args.scripted or args.push_ball) and not args.task:
        parser.error("Supply --task to label your demonstrations")
    robot = DualO6Mujoco(DualO6MujocoConfig(urdf_path=args.urdf, workcell=args.workcell, fps=args.fps))
    features = {
        **hw_to_dataset_features(robot.action_features, "action"),
        **hw_to_dataset_features(robot.observation_features, "observation"),
    }
    initial_positions = None
    if args.initial_pose is not None:
        from linker_lerobot.sim_workbench.poses import load_pose_file

        pose = load_pose_file(args.initial_pose, urdf=args.urdf, workcell=args.workcell)
        initial_positions = pose["positions"]
    robot.connect()
    try:
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            root=args.root,
            fps=args.fps,
            robot_type=robot.name,
            features=features,
            rgb_encoder=RGBEncoderConfig(vcodec="h264"),
            encoder_threads=2,
        )
        try:
            if args.push_ball:
                from push_ball import push_ball_episode

                for _ in range(args.episodes):
                    push_ball_episode(
                        robot,
                        dataset,
                        args.frames,
                        args.task or "Push the yellow ball with the right hand.",
                        step,
                        initial_positions,
                    )
            elif args.scripted:
                for _ in range(args.episodes):
                    scripted_episode(
                        robot,
                        dataset,
                        args.frames,
                        args.task or "Move the wrists and fingers.",
                        initial_positions,
                    )
            else:
                teach(robot, dataset, args.fps, args.task, initial_positions)
        finally:
            dataset.finalize()
        print(f"Saved {dataset.num_episodes} episodes to {args.root}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
