"""Minimal script: teleoperate robot arm with gamepad, save joint positions to config.

Usage:
    python -m src.lerobot.rl.set_reset_position --config_path env_config.json
"""

import argparse
import json
import time

import numpy as np
import pygame

from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.config import RobotConfig
from lerobot.robots.so100_follower import SO100FollowerConfig  # noqa: F401 - registers subclass
from lerobot.robots.utils import make_robot_from_config
from lerobot.robots.so101_follower import SO101FollowerConfig  # noqa: F401 - registers subclass
from lerobot.utils.robot_utils import busy_wait


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config_path", default="env_config.json")
    args = ap.parse_args()

    with open(args.config_path) as f:
        config = json.load(f)

    env_cfg = config["env"]
    fps = env_cfg["fps"]
    dt = 1.0 / fps

    # Build robot from config (without cameras - we handle cameras separately)
    import lerobot.cameras.opencv  # noqa: F401
    import draccus
    robot_raw = dict(env_cfg["robot"])
    camera_configs = robot_raw.pop("cameras", {})
    robot_cfg = draccus.decode(RobotConfig, robot_raw)
    robot = make_robot_from_config(robot_cfg)
    if not robot.is_connected:
        robot.connect(calibrate=False)

    # Load calibration manually (file may be under a different robot name/id)
    if not robot.bus.calibration:
        from pathlib import Path
        from lerobot.motors import MotorCalibration
        calib_search_paths = [
            robot.calibration_fpath,
            Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/follower.json",
            Path.home() / ".cache/huggingface/lerobot/calibration/robots/so101_follower/follower.json",
            Path.home() / ".cache/huggingface/lerobot/calibration/robots/so100_follower/follower.json",
        ]
        for calib_path in calib_search_paths:
            if calib_path.is_file():
                import draccus as _draccus
                with open(calib_path) as f:
                    calib = _draccus.load(dict[str, MotorCalibration], f)
                robot.bus.calibration = calib
                print(f"Calibration loaded from {calib_path}")
                break
        else:
            print("WARNING: No calibration file found, positions may be raw values")

    # Write calibration to servos to ensure homing offsets match
    if robot.bus.calibration:
        robot.bus.disable_torque()
        robot.bus.write_calibration(robot.bus.calibration)
        robot.bus.enable_torque()
        print("Calibration written to servos")

    motor_names = list(robot.bus.motors.keys())
    print(f"Robot connected, motors: {motor_names}")

    # Setup cameras separately using device path
    cameras = {}
    if camera_configs:
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
        for cam_name, cam_cfg in camera_configs.items():
            index_or_path = cam_cfg["index_or_path"]
            # Use device path if index fails
            if isinstance(index_or_path, int):
                index_or_path = f"/dev/video{index_or_path}"
            cam = OpenCVCamera(OpenCVCameraConfig(
                index_or_path=index_or_path,
                width=cam_cfg.get("width", 640),
                height=cam_cfg.get("height", 480),
                fps=cam_cfg.get("fps", 30),
            ))
            cam.connect()
            cameras[cam_name] = cam
            print(f"Camera '{cam_name}' connected ({index_or_path})")

    # Setup kinematics
    ik_cfg = env_cfg["processor"]["inverse_kinematics"]
    kinematics = RobotKinematics(
        urdf_path=ik_cfg["urdf_path"],
        target_frame_name=ik_cfg["target_frame_name"],
        joint_names=motor_names,
    )

    step_x = ik_cfg["end_effector_step_sizes"]["x"]
    step_y = ik_cfg["end_effector_step_sizes"]["y"]
    step_z = ik_cfg["end_effector_step_sizes"].get("z", 0.005)
    if step_z == 0:
        step_z = 0.005

    # Gripper config
    use_gripper = env_cfg["processor"]["gripper"]["use_gripper"]
    max_gripper_pos = env_cfg["processor"].get("max_gripper_pos", 100.0)

    # Init pygame for gamepad and camera display
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("ERROR: No gamepad detected!")
        robot.disconnect()
        return

    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"Gamepad: {joystick.get_name()} (axes={joystick.get_numaxes()}, buttons={joystick.get_numbuttons()})")

    # Create display window for camera preview
    screen = None
    if cameras:
        cam_cfg_raw = env_cfg["robot"]["cameras"]
        first_cam = list(cam_cfg_raw.values())[0]
        w, h = first_cam.get("width", 640), first_cam.get("height", 480)
        screen = pygame.display.set_mode((w, h))
        pygame.display.set_caption("Camera Preview")

    # Read initial state
    pos_dict = robot.bus.sync_read("Present_Position", num_retry=3)
    current_joints = np.array([pos_dict[name] for name in motor_names], dtype=np.float64)
    gripper_pos = float(pos_dict.get("gripper", 50.0))

    # Initialize absolute EE target from current FK pose
    ee_pose = kinematics.forward_kinematics(current_joints)
    abs_target = ee_pose.copy()  # Full 4x4 transform (position + orientation)

    print(f"\nInitial joints: {[round(float(v), 2) for v in current_joints]}")
    print(f"Initial EE:    x={abs_target[0,3]:.4f} y={abs_target[1,3]:.4f} z={abs_target[2,3]:.4f}")

    print("\n=== Set Reset Position ===")
    print("  Left stick  : X-Y movement")
    print("  Right stick : Z movement (up/down)")
    print("  LT / RT     : Open / Close gripper")
    print("")
    print("  Y (button 3): SAVE position and exit")
    print("  X (button 2): PRINT current position")
    print("  A (button 0): EXIT without saving")
    print("==========================\n")

    # --- State variables matching Lerobot_RL pipeline ---
    deadzone = 0.1
    done = False
    filt_delta = np.zeros(3)
    delta_filter_alpha = 0.3
    prev_enabled = False
    ik_iters = 10
    _last_goal = current_joints.copy()  # Seed IK from previous commanded joints
    # Max change per joint per control step (deg). Rate-limits the command so a
    # singular/unreachable IK solution can't order a violent jump that stalls a
    # servo and trips Feetech overload protection (torque cut -> arm goes limp).
    max_joint_step_deg = 8.0
    serial_errors = 0  # consecutive serial failures; bail out if the bus is dead

    try:
        while not done:
            t0 = time.perf_counter()

            # Drain the event queue instead of polling get_button(). The loop is
            # slow and variable-rate (multiple serial sync_read/sync_write +
            # camera reads per iteration), so polling the instantaneous button
            # state drops any press that starts and ends within one loop period.
            # JOYBUTTONDOWN events are queued by SDL, so a quick tap is never
            # missed.
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    print("Window closed, exiting without saving.")
                    done = True
                elif event.type == pygame.JOYBUTTONDOWN:
                    if event.button == 3:  # Y - SAVE position and exit
                        pos_dict = robot.bus.sync_read("Present_Position", num_retry=3)
                        joint_values = [round(float(pos_dict[name]), 4) for name in pos_dict]
                        print(f"\n>>> Joint positions: {joint_values}")

                        config["env"]["processor"]["reset"]["fixed_reset_joint_positions"] = joint_values
                        with open(args.config_path, "w") as f:
                            json.dump(config, f, indent=2)
                            f.write("\n")
                        print(f">>> Saved to {args.config_path}")
                        done = True

                    elif event.button == 2:  # X - PRINT current position
                        pos_dict = robot.bus.sync_read("Present_Position", num_retry=3)
                        joint_values = [round(float(pos_dict[name]), 4) for name in pos_dict]
                        print(f"[Current] {joint_values}")

                    elif event.button == 0:  # A - EXIT without saving
                        print("Exiting without saving.")
                        done = True

            if done:
                break

            # --- Step 1: Read joystick axes with deadzone ---
            lx = joystick.get_axis(0)
            ly = joystick.get_axis(1)
            rz = joystick.get_axis(4)

            lx = 0.0 if abs(lx) < deadzone else lx
            ly = 0.0 if abs(ly) < deadzone else ly
            rz = 0.0 if abs(rz) < deadzone else rz

            # --- Step 2: Scale by end_effector_step_sizes ---
            delta_p = np.array([-ly * step_x, -lx * step_y, -rz * step_z])

            # Gripper: LT(axis2) open, RT(axis5) close
            lt = joystick.get_axis(2)
            rt = joystick.get_axis(5)

            if use_gripper:
                if lt > 0.0:
                    gripper_pos = min(gripper_pos + 2.0, max_gripper_pos)
                elif rt > 0.0:
                    gripper_pos = max(gripper_pos - 2.0, 0.0)

            # --- Step 3: EMA filter (EEReferenceAndDelta logic) ---
            enabled = np.linalg.norm(delta_p) > 1e-6
            xy_active = abs(delta_p[0]) > 1e-6 or abs(delta_p[1]) > 1e-6
            z_active = abs(delta_p[2]) > 1e-6

            if enabled:
                filt_delta = delta_filter_alpha * delta_p + (1.0 - delta_filter_alpha) * filt_delta
            else:
                filt_delta = np.zeros(3)

            # --- Step 4: Rising-edge reseed (per-axis to prevent gravity ratchet) ---
            if enabled and not prev_enabled:
                pos_dict = robot.bus.sync_read("Present_Position", num_retry=3)
                current_joints = np.array([pos_dict[name] for name in motor_names], dtype=np.float64)
                t_curr = kinematics.forward_kinematics(current_joints)
                _last_goal = current_joints.copy()
                if xy_active and not z_active:
                    abs_target[:3, 3][:2] = t_curr[:3, 3][:2]
                elif z_active and not xy_active:
                    abs_target[2, 3] = t_curr[2, 3]
                else:
                    abs_target[:3, 3] = t_curr[:3, 3]

            # --- Step 5: Accumulate into absolute target (NO bounds clip during human teleoperation) ---
            if enabled:
                abs_target[:3, 3] = abs_target[:3, 3] + filt_delta

            prev_enabled = enabled

            # --- Step 6: Build desired pose (current orientation + abs_target position) ---
            try:
                pos_dict = robot.bus.sync_read("Present_Position", num_retry=3)
                serial_errors = 0
            except (ConnectionError, RuntimeError) as e:
                serial_errors += 1
                print(f"[WARN] serial read failed ({serial_errors}/5): {e}")
                if serial_errors >= 5:
                    print("[ERROR] Lost communication with the arm. Exiting.")
                    break
                continue
            current_joints = np.array([pos_dict[name] for name in motor_names], dtype=np.float64)
            t_curr = kinematics.forward_kinematics(current_joints)

            desired = t_curr.copy()
            desired[:3, 3] = abs_target[:3, 3]

            # --- Step 7: Iterative Jacobian IK (seed from _last_goal, not measured joints) ---
            t_des = desired

            ik_seed = _last_goal.copy()
            q_target = ik_seed.copy()
            for _ in range(ik_iters):
                t_iter = kinematics.forward_kinematics(q_target)
                err = t_des[:3, 3] - t_iter[:3, 3]
                if float(np.linalg.norm(err)) < 1e-4:
                    break
                q_target = kinematics.jacobian_ik_position(q_target, err, damping=0.01)

            # Guard against a diverged/singular IK solution.
            if not np.all(np.isfinite(q_target)):
                print("[WARN] IK produced non-finite joints; holding last command.")
                q_target = _last_goal.copy()
                abs_target[:3, 3] = t_curr[:3, 3]  # resync target to avoid a stuck runaway

            # Velocity clamp: never command more than max_joint_step_deg away from
            # the *measured* pose, so we can't stall a servo into overload protection.
            q_target = np.clip(
                q_target,
                current_joints - max_joint_step_deg,
                current_joints + max_joint_step_deg,
            )
            _last_goal = q_target.copy()

            # --- Step 8: Send to servos ---
            action_dict = {}
            for i, name in enumerate(motor_names):
                if name != "gripper":
                    action_dict[name] = float(q_target[i])
            if use_gripper:
                action_dict["gripper"] = gripper_pos

            try:
                robot.bus.sync_write("Goal_Position", action_dict, num_retry=3)
                serial_errors = 0
            except (ConnectionError, RuntimeError) as e:
                serial_errors += 1
                print(f"[WARN] serial write failed ({serial_errors}/5): {e}")
                if serial_errors >= 5:
                    print("[ERROR] Lost communication with the arm. Exiting.")
                    break

            # Display camera feeds via pygame. A dropped/late frame must never kill
            # the control loop, so a read failure here is non-fatal.
            if screen:
                for cam_name, cam in cameras.items():
                    try:
                        frame = cam.async_read()
                    except (TimeoutError, RuntimeError) as e:
                        print(f"[WARN] camera '{cam_name}' read failed: {e}")
                        continue
                    if frame is not None:
                        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
                        screen.blit(surf, (0, 0))
                        pygame.display.flip()

            busy_wait(dt - (time.perf_counter() - t0))

    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        import traceback
        print(f"\n[ERROR] Control loop crashed: {e}")
        traceback.print_exc()
    finally:
        for cam in cameras.values():
            cam.disconnect()
        pygame.quit()
        if robot.is_connected:
            robot.disconnect()
        print("Done.")


if __name__ == "__main__":
    main()
