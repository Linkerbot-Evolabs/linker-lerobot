"""Record and evaluate one right-hand push in the default dual-arm O6 workcell."""

from linker_lerobot.sim_workbench.motion import PushMotion


def push_ball_episode(robot, dataset, frames, task, step, initial_positions=None):
    robot.reset(initial_positions)
    obs = robot.get_observation()
    targets = {key: obs[key] for key in robot.action_features}
    motion = PushMotion(robot, targets, frames)
    for _ in range(frames):
        motion.apply(targets)
        step(robot, dataset, obs, targets, task)
        result = motion.observe(robot)
        obs = robot.get_observation()
    if not result["success"]:
        dataset.clear_episode_buffer()
        raise RuntimeError(f"Push did not reach 0.050 m with middle fingertip contact: {result}")
    dataset.save_episode()
    print(
        f"Right middle fingertip contacted yellow_ball; horizontal ball travel {result['distance_m']:.4f} m."
    )
