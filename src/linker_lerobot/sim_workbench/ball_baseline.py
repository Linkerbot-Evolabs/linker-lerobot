"""Run the fixed-layout dual-arm O6 controller and report the independent contact score."""

import argparse
import json
from pathlib import Path

import mujoco

from linker_lerobot.robots.dual_o6_scene import BOX_SCENES, load_model, reset_scene
from linker_lerobot.sim_workbench.ball_motion import BallMotion, run_ball_baseline
from linker_lerobot.sim_workbench.ball_task import BallInBoxScore
from linker_lerobot.sim_workbench.config import WorkbenchConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--report", type=Path, help="Write the task verdict and stage measurements to this JSON file."
    )
    args = parser.parse_args()
    config = WorkbenchConfig.read(args.config)
    if config.scene not in BOX_SCENES:
        parser.error("Select the ball_in_box or durian_in_box scene in the workbench config.")
    model = load_model(config.urdf, scene=config.scene, workcell=config.workcell)
    data = mujoco.MjData(model)
    reset_scene(model, data)
    score = BallInBoxScore(model, data)
    motion = BallMotion(model, data, on_step=lambda: score.update(data))
    run_ball_baseline(motion, data.body("yellow_ball").xpos.copy(), score.center.copy(), score.rim_z)
    result = {
        "scene": config.scene,
        "controller": "scripted",
        "sim_time_s": round(data.time, 3),
        **score.status,
    }
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
