"""Offline hand quantization/reversals; reversal alone is not a task failure."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from linker_lerobot.hand_diagnostics import QuantizedJoint


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--start-s", type=float, default=2)
    p.add_argument("--end-s", type=float, default=20)
    args = p.parse_args(argv)
    from linker_lerobot.robots.hand import joint_tables

    if not 0 <= args.start_s < args.end_s:
        raise ValueError("Invalid comparison window")
    if args.output_dir.resolve() == args.recording.resolve():
        raise ValueError("Preserve original recording")
    manifest = json.loads((args.recording / "manifest.json").read_text())
    robot = manifest["preset"]["robot"]
    trackers = {}
    summary = {}
    origins = {}
    previous = {}
    for side in ["right", "left"]:
        if robot.get("side", "right") not in (side, "both"):
            continue
        hand = robot.get(side + "_hand") or robot.get("hand", {})
        # O6/L6 are direct independent SDK axes. Coupled hands require their own native mapping.
        if hand.get("model") not in ("o6", "l6"):
            raise ValueError("Quantization audit currently supports O6/L6")
        for spec in joint_tables.joint_specs(hand["model"]):
            for layer in ("model", "sent", "feedback"):
                trackers[(side + "_hand." + spec.name + ".pos", layer)] = (spec, {})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (
        (args.recording / "joint_trajectories.csv").open() as f,
        (args.output_dir / "hand-quantization.csv").open("w", newline="") as out,
    ):
        writer = csv.DictWriter(
            out,
            fieldnames=[
                "mono_ns",
                "time_s",
                "session_id",
                "joint",
                "layer",
                "sdk_unit",
                "sdk_delta",
                "sdk_reversal",
                "sdk_same_target",
                "quantization_error_sdk_units",
            ],
        )
        writer.writeheader()
        for row in csv.DictReader(f):
            sid = row["session_id"]
            ns = int(row["mono_ns"])
            origins.setdefault(sid, ns)
            elapsed = (ns - origins[sid]) / 1e9
            for layer, field in [("model", "model_target"), ("sent", "sent"), ("feedback", "measured")]:
                entry = trackers.get((row["joint"], layer))
                if entry is None or not row.get(field):
                    continue
                spec, per_session = entry
                tracker = per_session.setdefault(sid, QuantizedJoint(spec.lower, spec.upper, spec.invert))
                key = (sid, row["joint"], layer)
                before = previous.get(key)
                generation = row["block_id"].rsplit(":", 2)[-2] if row["block_id"] else None
                reset = row["source"] != "policy" or (
                    before and (ns - before[0] >= 66_666_666 or generation != before[1])
                )
                result = tracker.update(float(row[field]), reset=reset)
                previous[key] = (ns, generation)
                writer.writerow(
                    {
                        "mono_ns": ns,
                        "time_s": elapsed,
                        "session_id": sid,
                        "joint": row["joint"],
                        "layer": layer,
                        **result,
                    }
                )
                if args.start_s <= elapsed <= args.end_s and row["source"] == "policy":
                    stats = (
                        summary.setdefault(sid, {}).setdefault(row["joint"], {}).setdefault(layer, Counter())
                    )
                    stats["samples"] += 1
                    stats["reversals"] += result["sdk_reversal"]
                    stats["unchanged_units"] += result["sdk_same_target"]
    report = {
        "source": str(args.recording.resolve()),
        "window_s": [args.start_s, args.end_s],
        "sessions": summary,
        "limitations": [
            "Quantized published targets estimate the SDK input; asynchronous driver queue coalescing may omit some samples.",
            "Reversals include intentional grasp/release. Label task/video events before calling them extra openings.",
            "Feedback quantization does not measure motor current or force.",
        ],
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0
