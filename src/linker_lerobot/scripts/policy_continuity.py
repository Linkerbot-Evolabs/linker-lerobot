"""Analyze recorded command continuity without ROS, model inference or robot IO."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from linker_lerobot.continuity import JointContinuity


def analyze_recording(directory, output, *, session_id=None, start_s=2.0, end_s=22.0):
    directory, output = Path(directory), Path(output)
    if directory.resolve() == output.resolve():
        raise ValueError("Write derived continuity results outside the original recording")
    if not np.isfinite(start_s) or not np.isfinite(end_s) or not 0 <= start_s < end_s:
        raise ValueError("Require finite 0 <= start_s < end_s")
    summary = json.loads((directory / "summary.json").read_text())
    if session_id is None:
        sessions = [key for key, value in summary["sessions"].items() if value["events"].get("prediction")]
        if len(sessions) != 1:
            raise ValueError("Select --session-id when the recording has multiple inference sessions")
        session_id = sessions[0]
    starts = []
    with (directory / "request_timing.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("session_id") == session_id and row.get("observed_ns") is not None:
                starts.append(row["observed_ns"])
    if not starts:
        raise ValueError("No original observation time found for selected session")
    origin = min(starts)
    manifest = json.loads((directory / "manifest.json").read_text())
    period_ns = int(1e9 / manifest["preset"]["fps"])
    output.mkdir(parents=True, exist_ok=True)
    trackers = defaultdict(JointContinuity)
    metrics = defaultdict(list)
    fields = [
        "mono_ns",
        "time_s",
        "joint",
        "source",
        "block_id",
        "chunk_switch",
        "switch_window",
        "continuity_reset",
    ]
    fields += [
        f"{layer}_{order}"
        for layer in ("model", "command", "feedback")
        for order in ("velocity", "acceleration", "jerk")
    ]
    count = 0
    with (
        (directory / "joint_trajectories.csv").open() as source,
        (output / "continuity.csv").open("w", newline="") as target,
    ):
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in csv.DictReader(source):
            if row["session_id"] != session_id:
                continue
            mono = int(row["mono_ns"])
            block = row["block_id"]
            group = row["joint"].split(".")[0]
            elapsed = (mono - origin) / 1e9
            result = trackers[row["joint"]].update(
                mono,
                block=block,
                generation=block.rsplit(":", 2)[-2] if block else None,
                source=row["source"],
                gap_reset=row.get("continuity_reset") == "True",
                period_ns=period_ns,
                values={
                    layer: float(row[field])
                    if row.get(field)
                    and not (
                        layer == "command" and row.get("execution_representation") == "trajectory_main_goal"
                    )
                    else None
                    for layer, field in (
                        ("model", "model_target"),
                        ("command", "sent"),
                        ("feedback", "measured"),
                    )
                },
            )
            writer.writerow(
                {
                    "mono_ns": mono,
                    "time_s": elapsed,
                    "joint": row["joint"],
                    "source": row["source"],
                    "block_id": block,
                    **result,
                }
            )
            count += 1
            if start_s <= elapsed <= end_s:
                for name, value in result.items():
                    if type(value) in (int, float):
                        metrics[f"{group}.{name}"].append(abs(value))
                        if result["switch_window"]:
                            metrics[f"{group}.switch_window.{name}"].append(abs(value))
    report = {
        "session_id": session_id,
        "source": str(directory.resolve()),
        "rows": count,
        "window_s": [start_s, end_s],
        "units": {"velocity": "rad/s", "acceleration": "rad/s^2", "jerk": "rad/s^3"},
        "metrics": {
            name: {
                "count": len(values),
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
                "max": float(max(values)),
                "rms": float(np.sqrt(np.mean(np.square(values)))),
            }
            for name, values in metrics.items()
        },
        "limitations": [
            "Publication-clock derivatives of sampled positions are estimates, not actuator dynamics.",
            "Switch windows cover the switch sample and two following publications. Holds, generation changes and >=2-period gaps reset derivatives.",
            "Group statistics pool absolute per-joint values; they are not percentiles of the largest joint each tick.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--session-id")
    parser.add_argument("--start-s", type=float, default=2.0)
    parser.add_argument("--end-s", type=float, default=22.0)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            analyze_recording(
                args.recording,
                args.output_dir,
                session_id=args.session_id,
                start_s=args.start_s,
                end_s=args.end_s,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0
