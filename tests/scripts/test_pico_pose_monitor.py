"""Timestamp alignment and frame-direction diagnostics without ROS or a robot."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SPEC = importlib.util.spec_from_file_location(
    "pico_pose_monitor", Path(__file__).resolve().parents[2] / "scripts/pico_pose_monitor.py"
)
monitor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(monitor)
MAPPING = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]


def input_frame(stamp):
    return {"source_timestamp_ns": stamp, "pose": monitor.pose([0, 0, 0], [0, 0, 0, 1])}


def acknowledgement(stamp, sequence=1, published=1):
    return {
        "session_id": "session",
        "sequence": sequence,
        "input_timestamp_ns": stamp,
        "header": {"stamp": {"sec": 0, "nanosec": published}},
    }


def sample(t, pico=(0, 0, 0), actual=(0, 0, 0), command=None, *, engaged=True, session="a", epoch="a"):
    return {
        "t_s": t,
        "received_monotonic_ns": int(t * 1e9),
        "pico": {"pose": monitor.pose(pico, [0, 0, 0, 1]), "epoch": epoch, "generation": 1},
        "measured_pose": monitor.pose(actual, [0, 0, 0, 1]),
        "commanded_pose": monitor.pose(command if command is not None else actual, [0, 0, 0, 1]),
        "control": {
            "ready": True,
            "enabled": True,
            "engaged": engaged,
            "session_id": session,
            "status": "tracking" if engaged else "hold",
        },
    }


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.pairs = []
        self.matcher = monitor.Pairer(lambda p, a: self.pairs.append((p, a)))

    def test_pairs_exact_source_stamp_with_reordered_arrival_and_multiple_commands(self):
        self.matcher.accepted(acknowledgement(10), 100)
        self.matcher.pico(input_frame(11), 110)
        self.assertEqual(self.pairs, [])
        # Receive the matching older frame in a fresh matcher, without a source-clock rollback.
        self.matcher = monitor.Pairer(lambda p, a: self.pairs.append((p, a)))
        self.matcher.accepted(acknowledgement(10), 100)
        self.matcher.pico(input_frame(10), 110)
        self.matcher.accepted(acknowledgement(10, 2, 2), 120)
        self.assertEqual(len(self.pairs), 2)
        self.assertTrue(all(p["source_timestamp_ns"] == a["input_timestamp_ns"] for p, a in self.pairs))

    def test_same_command_sequence_keeps_new_feedback_but_deduplicates_same_message(self):
        self.matcher.pico(input_frame(10), 100)
        self.matcher.accepted(acknowledgement(10, published=1), 110)
        self.matcher.accepted(acknowledgement(10, published=1), 120)
        self.matcher.accepted(acknowledgement(10, published=2), 130)
        self.assertEqual(len(self.pairs), 2)
        self.assertEqual(self.matcher.counts["duplicate_acknowledgements"], 1)

    def test_stale_or_missing_frames_never_pair_with_an_unrelated_latest_pose(self):
        self.matcher.pico(input_frame(10), 0)
        self.matcher.accepted(acknowledgement(10), 600_000_000)
        self.matcher.accepted(acknowledgement(11, 2, 2), 600_000_001)
        self.matcher.drain(1_200_000_000)
        self.assertEqual(self.pairs, [])
        self.assertEqual(self.matcher.counts["stale_pair"], 1)
        self.assertEqual(self.matcher.counts["missing_input"], 1)

    def test_connection_epoch_and_source_clock_reset_cannot_reuse_old_frames(self):
        self.matcher.diagnostics({"connection_epoch": "first"})
        self.matcher.pico(input_frame(20), 100)
        self.matcher.diagnostics({"connection_epoch": "second"})
        self.matcher.accepted(acknowledgement(20), 120)
        self.assertEqual(self.pairs, [])
        self.matcher.pico(input_frame(30), 130)
        self.matcher.pico(input_frame(5), 140)
        self.assertEqual(self.matcher.counts["input_clock_rollbacks"], 1)
        self.assertNotIn(30, self.matcher.inputs)
        self.assertEqual(len(self.matcher.pending), 0)


class AnalysisTests(unittest.TestCase):
    def test_translation_distinguishes_correct_target_from_wrong_measured_direction(self):
        rows = [sample(0), sample(0.1, pico=(0, 0, -0.1), actual=(0, 0, -0.05), command=(0.06, 0, 0))]
        result = monitor.summarize(rows, {"reference_mapping": MAPPING})
        motion = result["segments"][0]["translation"]
        self.assertEqual(motion["reference_robot_xyz"], [100, 0, 0])
        self.assertEqual(motion["measured_direction_error_deg"], 90)
        self.assertEqual(motion["commanded_direction_error_deg"], 0)

    def test_rotation_is_spatial_and_quaternion_sign_does_not_change_pose(self):
        initial = Rotation.from_euler("z", 90, degrees=True)
        final = Rotation.from_rotvec([0.2, 0, 0]) * initial
        a = monitor.pose([0, 0, 0], initial.as_quat())
        b = monitor.pose([0, 0, 0], final.as_quat())
        np.testing.assert_allclose(monitor.delta(a, b, "rotation"), [0.2, 0, 0], atol=1e-12)
        opposite_sign = monitor.pose([0, 0, 0], -initial.as_quat())
        np.testing.assert_allclose(monitor.delta(a, opposite_sign, "rotation"), 0, atol=1e-12)

    def test_rotation_detects_the_expected_negative_robot_x_axis(self):
        a, b = sample(0), sample(0.1)
        b["pico"]["pose"] = monitor.pose([0, 0, 0], Rotation.from_rotvec([0, 0, 0.2]).as_quat())
        b["measured_pose"] = monitor.pose([0, 0, 0], Rotation.from_rotvec([-0.1, 0, 0]).as_quat())
        b["commanded_pose"] = b["measured_pose"]
        motion = monitor.summarize([a, b], {"reference_mapping": MAPPING})["segments"][0]["rotation"]
        self.assertLess(motion["reference_robot_xyz"][0], 0)
        self.assertEqual(motion["measured_direction_error_deg"], 0)

    def test_releases_sessions_epochs_and_long_gaps_split_segments(self):
        rows = [
            sample(0),
            sample(0.1, engaged=False),
            sample(0.2),
            sample(0.3, session="b"),
            sample(0.4, session="b", epoch="b"),
            sample(1.1, session="b", epoch="b"),
        ]
        result = monitor.summarize(rows, {"reference_mapping": MAPPING})
        self.assertEqual(len(result["segments"]), 5)
        self.assertEqual(result["meaningful_segments"], 0)

    def test_capture_starting_during_grip_is_marked_partial(self):
        metadata = {"reference_mapping": MAPPING}
        partial = monitor.summarize([sample(0), sample(0.1)], metadata)["segments"][0]
        self.assertTrue(partial["partial_start"])
        self.assertTrue(partial["partial_end"])
        full = monitor.summarize(
            [sample(0, engaged=False), sample(0.1), sample(0.2), sample(0.3, engaged=False)], metadata
        )["segments"][0]
        self.assertFalse(full["partial_start"])
        self.assertFalse(full["partial_end"])

    def test_no_measured_motion_is_not_reported_as_correct_alignment(self):
        rows = [sample(0), sample(0.1, pico=(0, 0, -0.05))]
        result = monitor.summarize(rows, {"reference_mapping": MAPPING})
        self.assertIsNone(result["segments"][0]["translation"]["measured_direction_error_deg"])

    def test_report_roundtrip_keeps_raw_units_and_capture_limitations(self):
        rows = [sample(0), sample(0.1, pico=(0, 0, -0.05), actual=(0.02, 0, 0))]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = monitor.write_report(root, rows, {"reference_mapping": MAPPING}, {"matched": 2})
            self.assertEqual(json.loads((root / "summary.json").read_text()), result)
            text = (root / "report.md").read_text()
            self.assertIn("并非控制器矩阵回读", text)
            self.assertIn("X:+50.00", text)
            self.assertIn("X:+20.00", text)


def rotation_rows(robot_from_pico, start=0.0):
    """One released-gripped-released segment per Pico axis, 25° each, TCP following robot_from_pico."""
    rows, t = [], start
    initial = Rotation.from_euler("xyz", [10, -20, 30], degrees=True)
    for axis in np.eye(3):
        omega = np.radians(25) * axis
        rows.append(sample(t, engaged=False))
        for fraction in (0, 0.5, 1, 1):
            t += 0.1
            row = sample(t)
            row["pico"]["pose"] = monitor.pose(
                [0, 0, 0], (Rotation.from_rotvec(omega * fraction) * initial).as_quat()
            )
            robot = Rotation.from_rotvec(np.asarray(robot_from_pico) @ omega * fraction * 0.6)
            row["measured_pose"] = row["commanded_pose"] = monitor.pose([0, 0, 0], robot.as_quat())
            rows.append(row)
        t += 0.1
    rows.append(sample(t, engaged=False))
    return rows


class RotationDiagnosisTests(unittest.TestCase):
    def test_rotation_following_the_preset_has_no_mapping_finding(self):
        result = monitor.summarize(rotation_rows(MAPPING), {"reference_mapping": MAPPING})
        analysis = result["rotation_analysis"]
        self.assertEqual(analysis["pico_axes_exercised"], ["X", "Y", "Z"])
        self.assertEqual(analysis["fit_spatial_pico_to_measured"]["proper"]["nearest_signed_axes"], MAPPING)
        self.assertLess(analysis["reference_mapping_error"]["spatial_measured"]["max_error_deg"], 1)
        self.assertEqual(analysis["input_rotation_correction"], np.eye(3, dtype=int).tolist())

    def test_quaternion_handedness_mismatch_is_isolated_on_the_input_side(self):
        correction = np.diag([-1, -1, 1])
        result = monitor.summarize(
            rotation_rows(np.asarray(MAPPING) @ correction), {"reference_mapping": MAPPING}
        )
        analysis = result["rotation_analysis"]
        self.assertEqual(analysis["input_rotation_correction"], correction.tolist())
        self.assertTrue(any("手性" in text for text in analysis["findings"]))
        self.assertGreater(analysis["reference_mapping_error"]["spatial_commanded"]["mean_error_deg"], 30)

    def test_reversed_rotation_is_reported_as_improper(self):
        result = monitor.summarize(rotation_rows(-np.asarray(MAPPING)), {"reference_mapping": MAPPING})
        fit = result["rotation_analysis"]["fit_spatial_pico_to_measured"]
        self.assertLess(fit["improper"]["mean_error_deg"], 1)
        self.assertTrue(any("det=-1" in text for text in result["rotation_analysis"]["findings"]))

    def test_preset_parameters_apply_side_override(self):
        metadata = {
            "reference_mapping": MAPPING,
            "side": "right",
            "preset": {
                "teleop": {"rotation_scale": 0.3, "side_overrides": {"right": {"rotation_scale": 0.6}}},
                "robot": {"arm": {"max_ee_rotation_lead_rad": 0.035, "ee_frame": "r_tcp"}},
            },
        }
        parameters = monitor.preset_parameters(metadata)
        self.assertEqual(parameters["rotation_scale"], 0.6)
        self.assertEqual(parameters["max_ee_rotation_lead_rad"], 0.035)


if __name__ == "__main__":
    unittest.main()
