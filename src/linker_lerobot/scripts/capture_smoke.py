"""Repeatable dual-arm/two-camera capture acceptance, without physical devices."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from linker_lerobot.assets import mock_arm_urdf
from linker_lerobot.cameras import Ros2ImageCameraConfig
from linker_lerobot.cameras.mock_publisher import MockCameraPublisher
from linker_lerobot.convert.episode_convert import convert_episode
from linker_lerobot.data import DataRoot, Subtask, Task
from linker_lerobot.data.capture import load_manifest
from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.data.training import RLTransitionDataset, VLASequenceDataset
from linker_lerobot.recording import Session, SessionConfig
from linker_lerobot.robots import LinkerArmHandRobotConfig, MockArmConfig, MockHandConfig
from linker_lerobot.teleoperators.keyboard_arm_hand import LinkerKeyboardTeleopConfig


def wait_for(predicate, seconds=30):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("acceptance session did not reach expected state")
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    if args.seconds < 1:
        raise ValueError("seconds must be at least one")
    root = args.root or Path(tempfile.mkdtemp(prefix="linker-capture-acceptance-"))
    cameras = {
        key: MockCameraPublisher(topic=f"/acceptance/{key}/compressed", label=key)
        for key in ("head", "wrist")
    }
    report = {}
    try:
        for publisher in cameras.values():
            publisher.start()
        for mode in ("direct", "mcap"):
            data = DataRoot(root / mode)
            arm = MockArmConfig(urdf_path=mock_arm_urdf(), ee_frame="ee_link")
            hand = MockHandConfig()
            robot = LinkerArmHandRobotConfig(
                side="both",
                left_arm=arm,
                right_arm=arm,
                left_hand=hand,
                right_hand=hand,
                cameras={
                    key: Ros2ImageCameraConfig(topic=cam.topic, width=640, height=480, fps=30)
                    for key, cam in cameras.items()
                },
            )
            session = Session(
                SessionConfig(
                    robot=robot,
                    # Keyboard input is a single physical stream; the mock acceptance
                    # still exercises both robot sides while driving the right side.
                    teleop=LinkerKeyboardTeleopConfig(sides=["right"], mock_events=True),
                    mode=mode,
                ),
                data_root=data,
            )
            try:
                session.start()
                wait_for(lambda current=session: current.status.state != "connecting")
                if session.failure:
                    raise session.failure
                task = Task(
                    id="acceptance",
                    name="Dual arm capture",
                    description="Mock reach and grasp",
                    subtasks=[Subtask(index=0, name="Reach"), Subtask(index=1, name="Grasp")],
                )
                session.start_episode(task).result(15)
                eid = session.status.episode_id
                start = time.monotonic()
                switched = False
                while time.monotonic() - start < args.seconds:
                    if session.failure:
                        raise session.failure
                    if not switched and time.monotonic() - start > args.seconds / 2:
                        session.next_subtask().result(10)
                        switched = True
                    time.sleep(0.1)
                session.stop_episode(valid=True, outcome="success").result(30)
            finally:
                session.stop(timeout=60)
            if session.failure:
                raise session.failure
            ep = data.episodes.get(eid)
            dataset = convert_episode(data, eid) if mode == "mcap" else session.dataset_root
            rl, vla = RLTransitionDataset(dataset), VLASequenceDataset(dataset, horizon=8)
            assert len(rl) > 0 and len(vla) > 0
            assert next(iter(DataLoader(rl, batch_size=2)))["action"].shape[0] == 2
            assert next(iter(DataLoader(vla, batch_size=2)))["action"].shape[1] == 8
            manifest = load_manifest(dataset)
            rows = manifest["episodes"]["0"]["records"]
            intervals = np.diff([r["monotonic_ns"] for r in rows]) / 1e9
            report[mode] = {
                "dataset": str(dataset),
                "episode_id": eid,
                "observations": len(rows),
                "actions": sum(r["action_valid"] for r in rows),
                "rl_samples": len(rl),
                "vla_samples": len(vla),
                "actual_hz": float(1 / intervals.mean()),
                "interval_p95_ms": float(np.percentile(intervals, 95) * 1000),
                "queue_high_watermark": ep.collection_metadata["writer_queue_high_watermark"],
                "bytes": sum(p.stat().st_size for p in (root / mode).rglob("*") if p.is_file()),
                "invalid_transitions": sum(r["action_valid"] and not r["transition_valid"] for r in rows),
                "camera_read_mean_ms": {
                    key: float(
                        np.mean([r.get("samples", {}).get(key, {}).get("read_wait_s", 0) for r in rows])
                        * 1000
                    )
                    for key in cameras
                },
            }
            print(json.dumps({mode: report[mode]}), flush=True)
        atomic_write_json(root / "acceptance.json", report)
        print(root / "acceptance.json", flush=True)
    finally:
        for publisher in cameras.values():
            publisher.stop()


if __name__ == "__main__":
    main()
