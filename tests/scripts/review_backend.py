"""TestClient over stdio for real-browser tests without starting a workbench server."""

import base64
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from linker_lerobot.data import Episode
from linker_lerobot.recording.control_stream import ControlStream
from linker_lerobot.web.deps import init_state
from linker_lerobot.web.routers import episodes, review

cv2.setNumThreads(1)
state = init_state(Path(sys.argv[1]), mock=False)
app = FastAPI()
app.include_router(review.router)
app.include_router(episodes.router)
output_lock = threading.Lock()


def send(value):
    with output_lock:
        print(json.dumps(value), flush=True)


def create(options):
    name = options["episode"]
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("invalid fixture name")
    directory = state.data.episodes.dir_for(name)
    if options.get("source"):
        source = Path(options["source"]).resolve()
        ep = Episode.model_validate_json((source / "episode.json").read_text())
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["cp", "--reflink=auto", str(source / "control.mcap"), str(directory / "control.mcap")],
            check=True,
        )
        ep = ep.model_copy(
            update={
                "id": name,
                "lerobot_root": None,
                "lerobot_episode_index": None,
                "derived_views": [],
                "derived_stale": False,
            }
        )
    else:
        count, cameras = options.get("frames", 120), options.get("cameras", ["head", "wrist"])
        times = (
            [0, 40_000_000, 270_000_000, 310_000_000]
            if count == 4
            else [i * 33_333_333 for i in range(count)]
        )
        stream = ControlStream(directory / "control.mcap", max_pending=max(16, count + 2))
        for i, stamp in enumerate(times):
            image = np.full((120, 160, 3), 50 + i % 150, np.uint8)
            row = {
                "step_id": i,
                "next_step_id": i + 1 if i + 1 < count else -1,
                "monotonic_ns": stamp,
                "receive_time_ns": 10_000_000_000 + stamp,
                "observation": {"right_arm.j1.pos": float(i)},
                "action": {"right_arm.j1.pos": float(i) + 0.5},
                "validity": {"right_arm.j1.pos": i != 1},
                "action_valid": i + 1 < count,
                "observation_valid": i != 1,
                "transition_valid": i + 1 < count,
                "action_source": "demo",
                "subtask_index": 0,
                "samples": {key: {"valid": i != 1} for key in cameras},
            }
            stream.append(row, dict.fromkeys(cameras, image))
        stream.close()
        ep = Episode(
            id=name,
            frames=count,
            fps=30,
            protocol_version="linker-data-v1",
            task_snapshot={
                "id": "task",
                "name": "Pick",
                "subtasks": [{"index": 0, "name": "Reach"}, {"index": 1, "name": "Grasp"}],
            },
            save_status=options.get("status", "saved"),
        )
    state.data.episodes.save(ep, name)
    return ep.model_dump()


with TestClient(app) as client, ThreadPoolExecutor(max_workers=6) as workers:

    def handle(message):
        try:
            if message["op"] == "create":
                result = create(message)
            elif message["op"] == "update":
                result = state.data.episodes.update(message["episode"], **message["changes"]).model_dump()
            elif message["op"] == "cache_complete":
                from linker_lerobot.web.raw_preview import create_preview
                from linker_lerobot.web.raw_review import read_recording

                episode = state.data.episodes.get(message["episode"])
                directory = state.data.episodes.dir_for(episode.id)
                result = create_preview(read_recording(directory / "control.mcap"), episode.fps)
            elif message["op"] == "files":
                directory = state.data.episodes.dir_for(message["episode"])
                result = [str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()]
            elif message["op"] == "request":
                path = message["path"]
                if not path.startswith(("/api/review/", "/api/episodes")):
                    raise ValueError("Only offline review/episode routes are allowed")
                if path.endswith("/convert"):
                    raise ValueError("A review must not trigger training conversion")
                response = client.request(
                    message.get("method", "GET"),
                    path,
                    headers=message.get("headers", {}),
                    content=message.get("body"),
                )
                result = {
                    "status": response.status_code,
                    "headers": dict(response.headers),
                    "body": base64.b64encode(response.content).decode(),
                }
            else:
                raise ValueError("unknown operation")
            send({"id": message["id"], "result": result})
        except Exception as exc:
            send({"id": message["id"], "error": f"{type(exc).__name__}: {exc}"})

    send({"ready": True})
    try:
        for line in sys.stdin:
            message = json.loads(line)
            if message["op"] == "close":
                break
            workers.submit(handle, message)
    finally:
        state.preview_shutdown.set()
        state.jobs._pool.shutdown(wait=True)
