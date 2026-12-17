"""Disk-backed PI05 rollout jobs. Only the isolated worker imports CUDA and MuJoCo."""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import traceback
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.robots.dual_o6_scene import CAMERA_NAMES, SCENES

from .data_locations import DataLocations
from .duration import DEFAULT_DURATION_S, control_steps
from .model_registry import ModelRegistry
from .object_layout import normalize_object_positions
from .replay_video import DEFAULT_VIDEO_RESOLUTION, video_size
from .rollout_rtc import resolve_rtc

ACTIVE = {"queued", "loading", "running"}
ARTIFACTS = {"preview.jpg", "report.json", "replay.mp4"}
ID = re.compile("[0-9a-f]{32}")


@lru_cache(maxsize=256)
def _legacy_result(report_path, modified_ns):
    # Older runs only stored the task verdict in the final report.
    try:
        return json.loads(report_path.read_text()).get("task_status", {}).get("success")
    except (OSError, ValueError, AttributeError):
        return None


class PolicyJobs:
    def __init__(
        self,
        output_root,
        urdf,
        base_checkpoint,
        tuned_checkpoint,
        tokenizer,
        dataset_info,
        *,
        scene="push_ball",
        workcell=None,
        configured_models=(),
        history_roots=(),
    ):
        self.root = Path(output_root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.locations = DataLocations(self.root, self.root, registry="job_locations.json")
        self.external_jobs = self.root / ".external-jobs"
        self.history_roots = tuple(dict.fromkeys([self.root, *(Path(p).resolve() for p in history_roots)]))
        self.urdf = Path(urdf).expanduser().resolve()
        self.workcell = Path(workcell).expanduser().resolve() if workcell else None
        self.scene = scene
        self.tokenizer = Path(tokenizer).expanduser().resolve()
        self.registry = ModelRegistry(
            self.root,
            self.urdf,
            self.tokenizer,
            Path(base_checkpoint).expanduser().resolve(),
            Path(tuned_checkpoint).expanduser().resolve(),
            Path(dataset_info).expanduser().resolve(),
            configured_models,
        )
        self.lock = threading.RLock()
        self.process = None
        self.job_id = None

    def models(self, scene=None):
        models = self.registry.models()
        task = {
            "ball_in_box": "Pick up the yellow ball with the right hand and place it in the silver box.",
            "durian_in_box": "Pick up the durian with the right hand and place it in the silver box.",
        }.get(scene or self.scene)
        if task:
            for model in models:
                if model["id"] in ("base", "tuned"):
                    model["default_task"] = task
        return models

    def add_model(self, **values):
        return self.registry.add(**values)

    def _locate(self, job_id):
        if not isinstance(job_id, str) or not ID.fullmatch(job_id):
            raise FileNotFoundError("Unknown policy job")
        for root in self.history_roots:
            marker = root / ".external-jobs" / f"{job_id}.json"
            destination = root
            if marker.is_file():
                try:
                    locations = DataLocations(root, root, registry="job_locations.json")
                    destination = locations.resolve(json.loads(marker.read_text()))
                except FileNotFoundError:
                    continue
            directory = destination / job_id
            if not directory.is_symlink() and (directory / "job.json").is_file():
                return directory, marker
        raise FileNotFoundError("Unknown policy job")

    def _directory(self, job_id):
        return self._locate(job_id)[0]

    def get(self, job_id):
        with self.lock:
            directory = self._directory(job_id)
            state = json.loads((directory / "job.json").read_text())
            # A dead worker releases its lease even after an unexpected server restart.
            if state["status"] in ACTIVE:
                with (directory / "worker.lock").open("a") as lease:
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        state = json.loads((directory / "job.json").read_text())
                        if state["status"] in ACTIVE:
                            cancelled = (directory / "cancel").exists()
                            state.update(
                                status="cancelled" if cancelled else "failed",
                                error=None if cancelled else "Rollout process exited unexpectedly",
                            )
                            atomic_write_json(directory / "job.json", state)
            if self.process and self.process.poll() is not None:
                self.process = self.job_id = None
            report = directory / "report.json"
            if "task_success" not in state and report.is_file():
                state["task_success"] = _legacy_result(report, report.stat().st_mtime_ns)
            return {
                **state,
                "output_dir": str(directory),
                "has_preview": (directory / "preview.jpg").is_file(),
                "has_report": report.is_file(),
                "has_video": (directory / "replay.mp4").is_file(),
            }

    def list(self):
        with self.lock:
            ids = set()
            for root in self.history_roots:
                ids.update(p.parent.name for p in root.glob("*/job.json") if ID.fullmatch(p.parent.name))
                ids.update(p.stem for p in (root / ".external-jobs").glob("*.json") if ID.fullmatch(p.stem))
            rows = []
            for job_id in ids:
                try:
                    rows.append(self.get(job_id))
                except FileNotFoundError:
                    # A removable results volume can be offline while other jobs remain available.
                    continue
            for row in rows:
                row.pop("finger_motion", None)  # Full per-joint data is served by GET /jobs/{id}.
            return sorted(rows, key=lambda row: row["created_at"], reverse=True)

    def delete(self, job_id):
        with self.lock:
            job = self.get(job_id)
            if job["status"] in ACTIVE:
                raise RuntimeError("Stop the rollout before deleting its record")
            directory, marker = self._locate(job_id)
            # Unpublish the record and all its artifacts together before unlinking files.
            with TemporaryDirectory(prefix=".delete-", dir=directory.parent) as trash:
                directory.rename(Path(trash) / job_id)
                marker.unlink(missing_ok=True)
            if self.job_id == job_id:
                self.job_id = None

    def start(
        self,
        model,
        task,
        steps=None,
        chunk_steps=5,
        seed=42,
        duration_s=None,
        initial_pose=None,
        object_positions=None,
        scene=None,
        rtc_mode="off",
        rtc_prefix_steps=None,
        video_resolution=DEFAULT_VIDEO_RESOLUTION,
        location_id="default",
    ):
        scene = self.scene if scene is None else scene
        if scene not in SCENES:
            raise ValueError(f"Unknown MuJoCo scene: {scene!r}")
        object_positions = normalize_object_positions(object_positions)
        video_size(video_resolution)
        spec = next((m for m in self.models() if m["id"] == model), None)
        if not spec:
            raise ValueError("Unknown PI05 model")
        if not spec["ready"]:
            raise ValueError("; ".join(spec["issues"]))
        fps = spec["fps"]
        if steps is None and duration_s is None:
            duration_s = DEFAULT_DURATION_S
        steps = control_steps(steps, duration_s, fps)
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A task instruction is required")
        if (
            type(steps) is not int
            or steps <= 0
            or type(chunk_steps) is not int
            or not 1 <= chunk_steps <= spec["chunk_size"]
        ):
            raise ValueError(f"steps must be positive and chunk_steps must be 1..{spec['chunk_size']}")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative 63-bit integer")
        rtc_mode, rtc_prefix_steps = resolve_rtc(
            rtc_mode,
            rtc_prefix_steps,
            spec["rtc_training_max_delay"],
            spec["chunk_size"],
            chunk_steps,
            base_probe=model == "base",
        )
        with self.lock, (self.root / "policy.lock").open("a") as slot:
            # A completed report is published just before the child releases its GPU/process lease.
            # Let an immediately submitted comparison wait for that child's normal exit.
            previous = self.process
            if previous is not None and self.job_id and self.get(self.job_id)["status"] not in ACTIVE:
                try:
                    previous.wait(timeout=5)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("上一轮评测正在释放 GPU，请稍后启动") from exc
            try:
                fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("A policy rollout is already active") from exc
            job_id = uuid4().hex
            root = self.locations.resolve(location_id)
            directory = root / job_id
            directory.mkdir()
            state = {
                "id": job_id,
                "location_id": location_id,
                "model": model,
                "scene": scene,
                "task": task.strip(),
                "seed": seed,
                "steps": steps,
                "duration_s": duration_s,
                "control_fps": fps,
                "initial_pose_name": initial_pose["name"] if initial_pose is not None else None,
                "object_positions": object_positions,
                "chunk_steps": chunk_steps,
                "rtc_mode": rtc_mode,
                "rtc_prefix_steps": rtc_prefix_steps,
                "video_resolution": video_resolution,
                "completed_steps": 0,
                "inference_ms": None,
                "error": None,
                "status": "queued",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            request = {
                **state,
                "urdf": str(self.urdf),
                "workcell": str(self.workcell) if self.workcell else None,
                "initial_pose": initial_pose,
                "checkpoint": spec["checkpoint"],
                "tokenizer": str(self.tokenizer),
                "dataset_info": spec["dataset_info"],
            }
            atomic_write_json(directory / "request.json", request)
            with (directory / "worker.lock").open("a") as lease, (directory / "worker.log").open("w") as log:
                fcntl.flock(lease, fcntl.LOCK_EX)
                atomic_write_json(directory / "job.json", state)
                if root != self.root:
                    atomic_write_json(self.external_jobs / f"{job_id}.json", location_id)
                env = {**os.environ, "HF_HUB_OFFLINE": "1"}
                env.setdefault("MUJOCO_GL", "egl")
                env.setdefault("OMP_NUM_THREADS", "2")
                try:
                    self.process = subprocess.Popen(
                        [sys.executable, "-m", "linker_lerobot.sim_workbench.policy_jobs", str(directory)],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        pass_fds=(slot.fileno(), lease.fileno()),
                    )
                except OSError as exc:
                    atomic_write_json(
                        directory / "job.json", {**state, "status": "failed", "error": str(exc)}
                    )
                    raise
                self.job_id = job_id
            return self.get(job_id)

    def cancel(self, job_id):
        with self.lock:
            state = self.get(job_id)
            if state["status"] in ACTIVE:
                (self._directory(job_id) / "cancel").touch()
                if job_id == self.job_id and self.process:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
            return self.get(job_id)

    def artifact(self, job_id, name):
        if name not in ARTIFACTS:
            raise FileNotFoundError("Unknown rollout artifact")
        path = self._directory(job_id) / name
        if not path.is_file():
            raise FileNotFoundError(name)
        return path

    def close(self):
        with self.lock:
            if self.job_id:
                self.cancel(self.job_id)


@contextmanager
def record_frames(directory, state, fps):
    import av
    import cv2
    import numpy as np

    output = directory / "replay.partial.mp4"
    stream = None
    cancelled = False
    with av.open(str(output), "w") as container:

        def frame(image, step, latency):
            nonlocal stream
            if (directory / "cancel").exists():
                raise InterruptedError("Cancelled")
            if state.get("video_resolution") is None:
                # Requests queued by an older workbench deliver policy-size observations.
                rgb = np.concatenate([image[key] for key in CAMERA_NAMES], axis=1)
            else:
                rgb = image
            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise RuntimeError("Failed to encode camera preview")
            temporary = directory / "preview.tmp"
            temporary.write_bytes(jpeg.tobytes())
            temporary.replace(directory / "preview.jpg")
            # The base probe has a single observation and no simulated control ticks.
            if step or (state["model"] == "base" and latency is not None):
                if stream is None:
                    stream = container.add_stream("libx264", rate=fps)
                    stream.height, stream.width = rgb.shape[:2]
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"crf": "18", "preset": "veryfast"}
                    stream.thread_count = 4
                for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                    container.mux(packet)
            state.update(
                status="running" if latency is not None else "loading",
                completed_steps=step,
                inference_ms=latency,
            )
            atomic_write_json(directory / "job.json", state)

        try:
            yield frame
        except InterruptedError:
            cancelled = True
        finally:
            if stream is not None:
                for packet in stream.encode():
                    container.mux(packet)
    if stream is not None:
        output.replace(directory / "replay.mp4")
    if cancelled:
        raise InterruptedError("Cancelled")


def worker(directory):
    state = json.loads((directory / "job.json").read_text())

    def stop(*_args):
        raise InterruptedError("Cancelled")

    def update_fingers(step, motion):
        # Freeze a complete feedback sample for the next atomic progress write or cancellation.
        state.update(finger_motion_steps=step, finger_motion=deepcopy(motion))

    signal.signal(signal.SIGTERM, stop)
    try:
        request = json.loads((directory / "request.json").read_text())
        args = SimpleNamespace(**request, base_probe=request["model"] == "base")
        for key in ("urdf", "checkpoint", "tokenizer", "dataset_info"):
            value = getattr(args, key)
            if value is not None:
                setattr(args, key, Path(value))
        fps = json.loads(args.dataset_info.read_text())["fps"] if args.dataset_info else 30
        state["status"] = "loading"
        atomic_write_json(directory / "job.json", state)
        from linker_lerobot.sim_workbench.pi05 import rollout

        with record_frames(directory, state, fps) as consume:
            report = rollout(args, on_frame=consume, on_finger_motion=update_fingers)
        atomic_write_json(directory / "report.json", report)
        state.update(status="completed", task_success=report.get("task_status", {}).get("success"))
    except InterruptedError:
        state.update(status="cancelled")
    except Exception as exc:
        traceback.print_exc()
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        (directory / "replay.partial.mp4").unlink(missing_ok=True)
        atomic_write_json(directory / "job.json", state)


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
