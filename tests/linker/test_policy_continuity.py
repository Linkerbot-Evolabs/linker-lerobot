"""Analytic signals validate units, nonuniform timing and discontinuity resets."""

import csv

import pytest

from linker_lerobot.continuity import JointContinuity
from linker_lerobot.scripts.policy_diagnostics import Analysis
from tests.linker.test_policy_diagnostics import tick


def feed(tracker, seconds, *, block="s:1:1", generation=1, source="policy", period_ns=100_000_000):
    return tracker.update(
        int(seconds * 1e9),
        block=block,
        generation=generation,
        source=source,
        period_ns=period_ns,
        values={"command": seconds**3, "model": 2 * seconds**3, "feedback": 0.5 * seconds**3},
    )


def test_nonuniform_cubic_has_correct_third_derivative_and_switch_window():
    tracker = JointContinuity()
    for i, t in enumerate([1.0, 1.09, 1.2, 1.3]):
        result = feed(tracker, t, block="s:1:2" if i == 3 else "s:1:1")
    assert result["command_jerk"] == pytest.approx(6.0)
    assert result["model_jerk"] == pytest.approx(12.0)
    assert result["feedback_jerk"] == pytest.approx(3.0)
    assert result["chunk_switch"] and result["switch_window"]
    assert feed(tracker, 1.4, block="s:1:2")["switch_window"]
    assert feed(tracker, 1.5, block="s:1:2")["switch_window"]
    assert not feed(tracker, 1.6, block="s:1:2")["switch_window"]


@pytest.mark.parametrize("cause", ["gap", "hold", "generation", "time_regression"])
def test_no_derivatives_across_execution_discontinuity(cause):
    tracker = JointContinuity()
    for t in [1.0, 1.1, 1.2, 1.3]:
        feed(tracker, t)
    args = {"seconds": 1.4}
    if cause == "gap":
        args["seconds"] = 1.6
    if cause == "hold":
        args["source"] = "hold"
    if cause == "generation":
        args["generation"] = 2
    if cause == "time_regression":
        args["seconds"] = 1.2
    result = feed(tracker, **args)
    assert result["continuity_reset"] and "command_velocity" not in result
    assert not result["chunk_switch"]


def test_recorder_exports_actual_sent_derivatives_and_session_scoped_summary(tmp_path):
    analysis = Analysis(tmp_path)
    for i in range(5):
        t = 1 + i * 0.03
        event = tick(t=int(t * 1e9), old_id=1 if i < 3 else 2, sent=t**3)
        event["dispatch"]["right_arm"]["policy_trace"].update(
            period_ns=30_000_000, action={"right_arm.j.pos": 2 * t**3}
        )
        analysis.consume(event)
    analysis.close(tmp_path)
    rows = list(csv.DictReader((tmp_path / "joint_trajectories.csv").open()))
    assert float(rows[3]["command_jerk"]) == pytest.approx(6.0)
    assert float(rows[3]["model_jerk"]) == pytest.approx(12.0)
    assert rows[3]["chunk_switch"] == "True"
    summary = analysis.summary()["sessions"]["s"]["continuity_abs"]
    assert summary["right_arm.j.pos.switch_window.command_jerk"]["max"] == pytest.approx(6.0)


def test_offline_analysis_reconstructs_derivatives_without_rewriting_recording(tmp_path):
    import json

    from linker_lerobot.scripts.policy_continuity import analyze_recording

    source = tmp_path / "recording"
    source.mkdir()
    (source / "summary.json").write_text(json.dumps({"sessions": {"s": {"events": {"prediction": 1}}}}))
    (source / "manifest.json").write_text(json.dumps({"preset": {"fps": 30}}))
    (source / "request_timing.jsonl").write_text(
        json.dumps({"session_id": "s", "observed_ns": 1_000_000_000}) + "\n"
    )
    fields = ["mono_ns", "session_id", "joint", "source", "block_id", "model_target", "sent", "measured"]
    with (source / "joint_trajectories.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i in range(5):
            t = 1 + i * 0.03
            writer.writerow(
                dict(
                    zip(
                        fields,
                        [
                            int(t * 1e9),
                            "s",
                            "right_arm.j.pos",
                            "policy",
                            f"s:1:{1 if i < 3 else 2}",
                            2 * t**3,
                            t**3,
                            0.5 * t**3,
                        ],
                        strict=True,
                    )
                )
            )
    before = {f.name: f.read_bytes() for f in source.iterdir()}
    report = analyze_recording(source, tmp_path / "derived", start_s=0, end_s=1)
    assert report["metrics"]["right_arm.switch_window.command_jerk"]["p95"] == pytest.approx(6.0)
    assert before == {f.name: f.read_bytes() for f in source.iterdir()}
    with pytest.raises(ValueError, match="outside"):
        analyze_recording(source, source)
