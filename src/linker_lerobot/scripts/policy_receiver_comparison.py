"""Compare three execution modes through native JTC, using fixed logged arrivals.

Only offline math. Simulated SDK approvals and unchanged recorded plant feedback
cannot establish task success, physical jitter reduction or real tracking delay.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from linker_lerobot.scripts.policy_receiver_replay import replay_receiver
from linker_lerobot.trajectory import ArmTrajectory


def stats(x):
    return {
        "p95": float(np.percentile(abs(x), 95)),
        "rms": float(np.sqrt(np.mean(x * x))),
        "max": float(np.max(abs(x))),
    }


def compare(directory, probe, start_s=2, end_s=20):
    report = {
        "physical_rollout": False,
        "window_s": [start_s, end_s],
        "modes": {},
        "limitations": [
            "SDK approvals are simulated; original prediction arrivals and feedback are fixed.",
            "Position finite differences of the controller reference are sampled estimates, not actuator jerk.",
            "Reference-delay estimate is only a replay screening metric; annotate grasp/release and measure feedback on hardware.",
        ],
    }
    all_wires = {
        mode: [json.loads(s) for s in (directory / f"{mode}-wire.jsonl").read_text().splitlines()]
        for mode in ("legacy", "time_aligned", "timed_cubic")
    }
    end_s = min(
        end_s, *((wire[-1]["publish_ns"] - wire[0]["publish_ns"]) / 1e9 for wire in all_wires.values())
    )
    if end_s <= start_s:
        raise ValueError("Not enough common pre-stop history for receiver comparison")
    report["window_s"] = [start_s, end_s]
    series = {}
    for mode in ("legacy", "time_aligned", "timed_cubic"):
        wire = all_wires[mode]
        result, rows = replay_receiver(wire, probe)
        out = directory / f"native-{mode}"
        out.mkdir(exist_ok=True)
        with (out / "reference.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        t = np.array([r["mono_ns"] for r in rows], dtype=np.int64)
        keys = sorted(k for k in rows[0] if k.startswith("q"))
        q = np.array([[r[k] for k in keys] for r in rows])
        mask = ((t - t[0]) / 1e9 >= start_s) & ((t - t[0]) / 1e9 <= end_s)
        for label, order in [("velocity", 1), ("acceleration", 2), ("jerk", 3)]:
            deriv = np.diff(q, n=order, axis=0) / 0.01**order
            result[f"reference_{label}_estimate"] = stats(deriv[mask[order:]])
        result["reference_step"] = stats(np.diff(q, axis=0)[mask[1:]])
        if mode == "timed_cubic":
            previous = None
            seams_q = []
            seams_v = []
            for row in wire:
                if not row.get("trajectory"):
                    previous = None
                    continue
                plan = ArmTrajectory.from_payload(row["trajectory"])
                if previous:
                    for ns in (row["publish_ns"], plan.handover_ns):
                        a, b = previous.sample(ns), plan.sample(ns)
                        seams_q.append(float(max(abs(a[0] - b[0]))))
                        seams_v.append(float(max(abs(a[1] - b[1]))))
                previous = plan
            result["seam_position_error_max_rad"] = max(seams_q, default=0)
            result["seam_velocity_error_max_rad_s"] = max(seams_v, default=0)
        series[mode] = (t, q)
        report["modes"][mode] = result
    bt, bq = series["legacy"]
    for mode in ("time_aligned", "timed_cubic"):
        t, q = series[mode]
        lags = []
        # 2-second moving sections, same clock, positive lag means candidate trails legacy.
        for begin in np.arange(start_s, end_s - 2 + 1e-6, 2):
            mask = ((bt - bt[0]) / 1e9 >= begin) & ((bt - bt[0]) / 1e9 < begin + 2)
            for joint in range(bq.shape[1]):
                ref = bq[mask, joint]
                if len(ref) < 100 or np.ptp(ref) < 0.003:
                    continue
                candidates = []
                for lag in range(-100, 101, 5):
                    sampled = np.interp((bt[mask] - bt[0]) / 1e9 + lag / 1000, (t - bt[0]) / 1e9, q[:, joint])
                    candidates.append((float(np.mean((sampled - ref) ** 2)), lag))
                lags.append(min(candidates)[1])
        report["modes"][mode]["reference_delay_vs_legacy_ms"] = {
            "windows": len(lags),
            "p50": float(np.percentile(lags, 50)) if lags else None,
            "p95": float(np.percentile(lags, 95)) if lags else None,
            "search_bound_ms": 100,
        }
    (directory / "receiver-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay", type=Path)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--start-s", type=float, default=2)
    p.add_argument("--end-s", type=float, default=20)
    args = p.parse_args(argv)
    print(json.dumps(compare(args.replay, args.probe, args.start_s, args.end_s), indent=2))
    return 0
