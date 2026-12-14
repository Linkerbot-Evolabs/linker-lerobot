"""Replay wire targets through the installed JTC library, without creating nodes."""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

from linker_lerobot.trajectory import CONTROL_NS, ArmTrajectory


def replay_receiver(wire, executable, *, initial=None, stop_ns=None):
    if not wire:
        raise ValueError("receiver replay needs wire commands, including initial holds")
    first = wire[0]
    initial = initial if initial is not None else first.get("positions")
    if initial is None:
        initial = ArmTrajectory.from_payload(first["trajectory"]).knots[0].q
    start = first["publish_ns"]
    stop = stop_ns if stop_ns is not None else wire[-1]["publish_ns"] + 400_000_000
    lines = [f"{len(initial)} {start} {stop} {CONTROL_NS}", " ".join(map(str, initial)), str(len(wire))]
    for row in wire:
        if row.get("trajectory"):
            plan = ArmTrajectory.from_payload(row["trajectory"])
            epoch = plan.knots[0].ns  # Common offset removed from BOTH clocks, not retimed.
            lines.append(f"{row['publish_ns']} {epoch} {len(plan.knots)}")
            for knot in plan.knots:
                lines.append(
                    f"{knot.ns - epoch} " + " ".join(map(str, knot.q)) + " 1 " + " ".join(map(str, knot.v))
                )
        else:
            lines.append(f"{row['publish_ns']} {row['publish_ns']} 1")
            lines.append(
                str(row.get("time_from_start_ns", 50_000_000))
                + " "
                + " ".join(map(str, row["positions"]))
                + " 0"
            )
    result = subprocess.run(
        [str(Path(executable).resolve())],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    rows = [
        {key: int(value) if key == "mono_ns" else float(value) for key, value in row.items()}
        for row in csv.DictReader(io.StringIO(result.stdout))
    ]
    errors_q, errors_v = [], []
    cursor = 0
    for row in rows:
        while cursor + 1 < len(wire) and wire[cursor + 1]["publish_ns"] <= row["mono_ns"]:
            cursor += 1
        if wire[cursor].get("trajectory"):
            plan = ArmTrajectory.from_payload(wire[cursor]["trajectory"])
            q, v, _ = plan.sample(row["mono_ns"])
            errors_q.append(max(abs(q[i] - row[f"q{i}"]) for i in range(len(initial))))
            errors_v.append(max(abs(v[i] - row[f"v{i}"]) for i in range(len(initial))))
    return {
        "samples": len(rows),
        "curve_samples": len(errors_q),
        "max_approved_reference_q_error_rad": max(errors_q, default=None),
        "max_approved_reference_v_error_rad_s": max(errors_v, default=None),
        "physical_rollout": False,
    }, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wire", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    wire = [json.loads(line) for line in args.wire.read_text().splitlines()]
    report, rows = replay_receiver(wire, args.probe)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "reference.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return (
        0
        if report["max_approved_reference_q_error_rad"] is None
        or (
            report["max_approved_reference_q_error_rad"] <= 1e-4
            and report["max_approved_reference_v_error_rad_s"] <= 1e-3
        )
        else 1
    )
