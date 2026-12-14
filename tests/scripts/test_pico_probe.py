"""Check recording/freshness statistics without loading a vendor SDK or hardware."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SPEC = importlib.util.spec_from_file_location(
    "pico_probe", Path(__file__).resolve().parents[2] / "scripts/pico_probe.py"
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def tracking(stamp):
    return {"functionName": "Tracking", "value": {"timeStampNs": stamp, "Controller": {}}}


class PicoProbeTest(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        self.recorder = probe.Recorder(self.output, 0.25)

    def test_pause_resume_and_raw_payload_preserved(self):
        frame = tracking(1)
        frame["value"]["Head"] = {"pose": "0,1,0,0,0,0,1"}
        self.recorder.add("pico", frame, 10.0)
        self.recorder.add("pico", tracking(2), 15.75)
        self.recorder.add("pico", tracking(3), 15.76)
        report = self.recorder.summary(16)["pico"]
        self.assertEqual(report["frames"], 3)
        self.assertEqual(report["gaps_over_threshold"], 1)
        self.assertEqual(report["max_arrival_gap_s"], 5.75)
        self.assertAlmostEqual(report["last_callback_age_s"], 0.24)
        self.assertEqual(json.loads(self.output.getvalue().splitlines()[0])["tracking"], frame["value"])

    def test_duplicates_and_clock_rollback_do_not_refresh_timestamp_age(self):
        for stamp, received in ((5, 1.0), (5, 2.0), (4, 3.0), (5, 4.0)):
            self.recorder.add("pico", tracking(stamp), received)
        report = self.recorder.summary(4.1)["pico"]
        self.assertEqual(report["duplicate_timestamps"], 2)
        self.assertEqual(report["backward_timestamps"], 1)
        self.assertAlmostEqual(report["last_callback_age_s"], 0.1)
        self.assertAlmostEqual(report["last_fresh_timestamp_age_s"], 3.1)

    def test_devices_are_not_combined(self):
        self.recorder.add("a", tracking(10), 1.0)
        self.recorder.add("b", tracking(1), 9.0)
        result = self.recorder.summary(10)
        self.assertEqual(result["a"]["frames"], 1)
        self.assertEqual(result["b"]["backward_timestamps"], 0)
        self.assertEqual(result["a"]["last_callback_age_s"], 9)

    def test_string_value_and_non_tracking_events(self):
        self.recorder.add("pico", {"functionName": "Other"}, 1.0)
        self.assertEqual(self.recorder.summary(2), {})
        frame = tracking(3)
        frame["value"] = json.dumps(frame["value"])
        self.recorder.add("pico", frame, 3.0)
        self.assertEqual(self.recorder.summary(4)["pico"]["frames"], 1)

    def test_invalid_or_misplaced_timestamps_are_rejected(self):
        for stamp in (None, True, 0, -1, 1.2, "123"):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                self.recorder.add("pico", tracking(stamp), 1.0)
        with self.assertRaises(ValueError):
            self.recorder.add(
                "pico", {"functionName": "Tracking", "value": {"Controller": {"timeStampNs": 1}}}, 1
            )
        self.assertEqual(self.recorder.summary(2), {})

    def test_sdk_callback_capture_and_no_data_exit(self):
        for send_frame in (False, True):
            with self.subTest(send_frame=send_frame), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "new-run"

                def initialize(context, callback, mask, send_frame=send_frame):
                    if send_frame:
                        state = probe.DeviceState(b"fixture", json.dumps(tracking(10)).encode())
                        callback(None, 1 << 25, 0, probe.ctypes.addressof(state))
                    return 0

                sdk = SimpleNamespace(
                    PXREAInit=Mock(side_effect=initialize), PXREADeinit=Mock(return_value=0)
                )
                with patch.object(probe.ctypes, "CDLL", return_value=sdk), patch("builtins.print"):
                    result = probe.capture(Path("unused.so"), output, 0, 0.25)
                sdk.PXREADeinit.assert_called_once_with()
                self.assertEqual(result, 0 if send_frame else 2)
                report = json.loads((output / "summary.json").read_text())
                if send_frame:
                    self.assertEqual(report["devices"]["fixture"]["frames"], 1)
                    frame = json.loads((output / "frames.jsonl").read_text())
                    self.assertEqual(frame["tracking"]["timeStampNs"], 10)
                else:
                    self.assertIn("No Tracking frames", report["errors"][0])


if __name__ == "__main__":
    unittest.main()
