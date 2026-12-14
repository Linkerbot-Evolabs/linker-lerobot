#!/usr/bin/env python3
"""Short three-camera MCAP acceptance. Opens only cameras; never creates an arm or hand backend."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from linker_lerobot.cameras.decxin import camera_configs, load_profile, transport_environment


def audit(path: Path, expected: dict, live_hashes: dict, live_info: dict, seconds: float) -> dict:
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    from PIL import Image

    rows = {
        name: {
            "stamps": [],
            "received": [],
            "sizes": set(),
            "hash_matches": 0,
            "info_matches": 0,
            "bytes": 0,
            "frames": 0,
            "last_payload": None,
        }
        for name in expected
    }
    by_topic = {camera["topic"]: name for name, camera in expected.items()}
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()], validate_crcs=True)
        for _schema, channel, message, decoded in reader.iter_decoded_messages():
            if channel.topic not in by_topic:
                continue
            name = by_topic[channel.topic]
            row = rows[name]
            payload = bytes(decoded.data)
            stamp = decoded.header.stamp.sec * 10**9 + decoded.header.stamp.nanosec
            row["stamps"].append(stamp)
            row["received"].append(message.log_time)
            row["bytes"] += len(payload)
            row["frames"] += 1
            row["hash_matches"] += live_hashes[name].get(stamp) == hashlib.sha256(payload).hexdigest()
            row["info_matches"] += stamp in live_info[name]
            with Image.open(io.BytesIO(payload)) as image:
                row["sizes"].add(image.size)
                if row["frames"] % 30 == 1:
                    image.load()  # Decode sample JPEGs; parse every frame's dimensions.
            if row["frames"] == 1:
                (path.parent.parent / f"{name}-first.jpg").write_bytes(payload)
            row["last_payload"] = payload
    report = {"mcap": str(path), "duration_requested_s": seconds, "cameras": {}}
    for name, row in rows.items():
        stamps = row.pop("stamps")
        received = row.pop("received")
        sizes = sorted(row.pop("sizes"))
        payload = row.pop("last_payload")
        if payload:
            (path.parent.parent / f"{name}-last.jpg").write_bytes(payload)
            with Image.open(io.BytesIO(payload)) as image:
                image.load()
        gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:], strict=False)]
        source_hz = (
            (len(stamps) - 1) * 1e9 / (stamps[-1] - stamps[0])
            if len(stamps) > 1 and stamps[-1] > stamps[0]
            else 0
        )
        receive_hz = (
            (len(received) - 1) * 1e9 / (received[-1] - received[0])
            if len(received) > 1 and received[-1] > received[0]
            else 0
        )
        row.update(
            source_hz=source_hz,
            receive_hz=receive_hz,
            dimensions=sizes,
            unique_stamps=len(set(stamps)),
            nonmonotonic=sum(g <= 0 for g in gaps),
            max_gap_ms=max(gaps, default=0),
            gaps_over_50ms=sum(g > 50 for g in gaps),
        )
        # Baseline ~30Hz with no resizing/re-encoding. Explicit short-regression
        # tolerance; frequency and every source timestamp are measured from disk.
        row["passed"] = bool(stamps) and (
            29.5 <= source_hz <= 30.5
            and row["frames"] >= seconds * 29
            and row["nonmonotonic"] == 0
            and row["max_gap_ms"] < 100
            and sizes == [(expected[name]["width"], expected[name]["height"])]
            and row["hash_matches"] == row["frames"]
            and row["info_matches"] == row["frames"]
        )
        report["cameras"][name] = row
    report["passed"] = all(row["passed"] for row in report["cameras"].values())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--config", type=Path, required=True, help="Site DECXIN camera profile")
    parser.add_argument("--calibration-dir", type=Path)
    args = parser.parse_args()
    if not 5 <= args.seconds <= 60:
        parser.error("Short regression duration must be 5..60 seconds")
    try:
        expected = camera_configs(load_profile(args.config))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    environment = transport_environment()
    os.environ.update(environment)
    argv = [sys.executable, "-m", "linker_lerobot.cameras.decxin", "--output-dir", str(root / "drivers")]
    argv += ["--config", str(args.config)]
    if args.calibration_dir:
        argv += ["--calibration-dir", str(args.calibration_dir)]
    hashes = {name: {} for name in expected}
    infos = {name: set() for name in expected}
    launcher = None
    recorder = None
    ctx = None
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, CompressedImage

    from linker_lerobot.recording.mcap_recorder import McapRecorder
    from linker_lerobot.ros2.context import Ros2Context

    try:
        with (root / "launcher.log").open("w") as log:
            launcher = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=environment)
        ctx = Ros2Context.acquire("linker_decxin_regression")
        subscriptions = []

        def receive(name, message):
            stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
            hashes[name][stamp] = hashlib.sha256(bytes(message.data)).hexdigest()

        def info(name, message):
            infos[name].add(message.header.stamp.sec * 10**9 + message.header.stamp.nanosec)

        info_topics = {
            name: f"/clawbot_cam_{name.removesuffix('_left')}/left_color/camera_info" for name in expected
        }
        for name, camera in expected.items():
            subscriptions.append(
                ctx.node.create_subscription(
                    CompressedImage,
                    camera["topic"],
                    lambda msg, n=name: receive(n, msg),
                    QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE),
                )
            )
            subscriptions.append(
                ctx.node.create_subscription(
                    CameraInfo,
                    info_topics[name],
                    lambda msg, n=name: info(n, msg),
                    QoSProfile(depth=30, reliability=ReliabilityPolicy.RELIABLE),
                )
            )
        deadline = time.monotonic() + 35
        while any(len(hashes[name]) < 30 or len(infos[name]) < 30 for name in expected):
            if launcher.poll() is not None:
                raise RuntimeError(
                    f"Camera startup failed ({launcher.returncode}); see {root / 'launcher.log'}"
                )
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"Missing camera frames: { {n: len(h) for n, h in hashes.items()} }; see driver logs"
                )
            time.sleep(0.1)
        topics = [c["topic"] for c in expected.values()] + list(info_topics.values())
        recorder = McapRecorder(
            root / "recording",
            image_topics=[c["topic"] for c in expected.values()],
            selected_topics=topics,
            required_topics=topics,
        )
        recorder.start()
        time.sleep(2)
        recorder.start_clip()
        start = time.monotonic()
        while time.monotonic() - start < args.seconds:
            if launcher.poll() is not None:
                raise RuntimeError("Camera driver exited during recording")
            recorder.check()
            time.sleep(0.05)
        clip = recorder.stop_clip()
        if clip is None:
            raise RuntimeError("MCAP recorder produced no clip")
        time.sleep(0.5)  # let the independent hash subscriber drain after clip stop
        recorder.close()
        recorder = None
        # Snapshot maps before destroying subscriber callbacks.
        observed_hashes = {n: dict(v) for n, v in hashes.items()}
        observed_info = {n: set(v) for n, v in infos.items()}
        result = audit(clip, expected, observed_hashes, observed_info, args.seconds)
        result.update(
            python=sys.executable,
            profile="camera-only",
            ros_domain_id=os.environ.get("ROS_DOMAIN_ID"),
            source=str(Path(__file__).resolve()),
            new_workspace=os.environ.get("LINKER_ROS_WORKSPACE"),
        )
        (root / "acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    except Exception as exc:
        (root / "failure.json").write_text(json.dumps({"error": str(exc)}, indent=2) + "\n")
        raise
    finally:
        try:
            if recorder:
                recorder.close()
        finally:
            try:
                if ctx:
                    ctx.release()
            finally:
                if launcher and launcher.poll() is None:
                    launcher.send_signal(signal.SIGINT)
                    try:
                        launcher.wait(timeout=35)
                    except subprocess.TimeoutExpired:
                        launcher.terminate()
                        launcher.wait(timeout=35)


if __name__ == "__main__":
    raise SystemExit(main())
