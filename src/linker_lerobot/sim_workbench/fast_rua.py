"""Run Fast-RUA on the simulated dual-arm O6 table-to-box task."""

import argparse
import json
import math
import os
from pathlib import Path

from linker_lerobot.robots.dual_o6_scene import BOX_SCENES
from linker_lerobot.sim_workbench.config import WorkbenchConfig

SMOKE_CELL = """rgb = robot.image("base")
depth = robot.depth("base")
assert rgb.shape == (*depth.shape, 3)
assert np.isfinite(depth).any()
state = robot.state()
assert len(state["grasp_center"]) == 3
pixel = (rgb.shape[1] // 2, rgb.shape[0] // 2)
spot = robot.to_world("base", pixel)
assert spot.xyz is not None
assert np.allclose(robot.to_pixel(spot.xyz, "base"), pixel, atol=1.0)
robot.wait(1)
robot.look("base", grid=True)
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Workbench TOML supplying the URDF and scene")
    parser.add_argument("--urdf", type=Path, help="dual-arm O6 workcell URDF (overrides --config)")
    parser.add_argument(
        "--scene",
        choices=BOX_SCENES,
        help="Override the workbench task (default without config: durian_in_box)",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/fast_rua"))
    parser.add_argument("--api-base", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="fast-rua-qwen27b")
    parser.add_argument("--sam3-url", help="Upstream SAM3 service, defaults to :18300 for a model episode")
    parser.add_argument("--max-turns", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--budget-s", type=float, default=600.0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke", action="store_true", help="Exercise RGB-D, sandbox and motion without model calls"
    )
    mode.add_argument(
        "--script", type=Path, help="Run Python cells separated by # %%%% through the native sandbox"
    )
    args = parser.parse_args(argv)
    try:
        config = WorkbenchConfig.read(args.config) if args.config else None
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"Invalid workbench config {args.config}: {exc}")
    urdf = args.urdf or (config.urdf if config else None)
    scene = args.scene or (config.scene if config else "durian_in_box")
    if urdf is None:
        parser.error("Supply --config or --urdf")
    if not urdf.is_file():
        parser.error(f"URDF not found: {urdf}")
    if scene not in BOX_SCENES:
        parser.error(f"Unsupported Fast-RUA scene {scene!r}. Choose one of: {', '.join(BOX_SCENES)}")
    if args.script and not args.script.is_file():
        parser.error(f"Cell script not found: {args.script}")
    limits = (args.width, args.height, args.max_turns, args.max_tokens, args.budget_s)
    if min(limits) <= 0 or not math.isfinite(args.budget_s):
        parser.error("Image dimensions, budgets and token limit must be positive and finite")
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        from rua_harness.runtime.episode import Episode, Settings
    except ModuleNotFoundError as exc:
        if exc.name == "rua_harness":
            parser.error("Add Fast-RUA/harness/src to PYTHONPATH for the native Fast-RUA runtime.")
        raise
    from .fast_rua_session import WorkcellSession

    scripted = bool(args.script or args.smoke)
    sam_url = args.sam3_url if args.sam3_url is not None else ("" if scripted else "http://127.0.0.1:18300")
    settings = Settings(
        api_base=args.api_base,
        model=args.model,
        sam3_url=sam_url,
        depth=True,
        reasoning_effort="",
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        budget_s=args.budget_s,
        images_max=8,
        images_low=6,
        stream=False,
        ladder=False,
        api_key_file="",
        script=str(args.script.resolve()) if args.script else "",
    )
    session = WorkcellSession(
        urdf.resolve(), args.width, args.height, scene=scene,
        workcell=config.workcell if config and not args.urdf else None,
    )
    episode = Episode(session, settings, args.output)
    if args.smoke:
        script = (episode.rec.dir / "smoke.py").resolve()
        script.write_text(SMOKE_CELL, encoding="utf-8")
        settings.script = str(script)
    episode.run()
    result_path = episode.rec.dir / "result.json"
    result = json.loads(result_path.read_text())
    print(
        json.dumps(
            {
                "result": str(result_path),
                "success": result["success"],
                "end": result["end"],
                "errors": result["errors"],
            },
            ensure_ascii=False,
        )
    )
    if result["errors"] or result["end"] in {"error", "gateway_error"}:
        return 2
    if args.smoke:
        record = episode.rec.dir / "cells.jsonl"
        cells = [json.loads(line) for line in record.read_text().splitlines()] if record.exists() else []
        return (
            0
            if len(cells) == 1 and not cells[0]["error"] and cells[0]["step_after"] > cells[0]["step_before"]
            else 2
        )
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
