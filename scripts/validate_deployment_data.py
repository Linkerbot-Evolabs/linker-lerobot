#!/usr/bin/env python3
"""Offline deployment regression on an existing one-episode real dataset; no hardware."""

import argparse
import json
import os
import resource
import subprocess
import time
from pathlib import Path


def validate(root, output):
    import h5py
    import numpy as np
    import pyarrow.dataset as pds
    from fastapi.testclient import TestClient

    from linker_lerobot.convert.lerobot_to_h5 import _rgb_uint8, lerobot_to_h5
    from linker_lerobot.data.dataset_reader import DatasetReader
    from linker_lerobot.process.ops import recompute_stats, trim_episode
    from linker_lerobot.web.app import create_app

    info = json.loads((root / "meta/info.json").read_text())
    if info["total_episodes"] != 1 or info["total_frames"] < info["fps"] * 3:
        raise ValueError("Supply a verified one-episode dataset with at least three seconds")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    subprocess.run(["linker-lerobot-verify", "--root", str(root), "--strict-video", "--json"], check=True)
    with TestClient(create_app(data_root=output / "web", mock=False)) as client:
        for endpoint in ("series", "inspection"):
            client.get("/api/review/" + endpoint, params={"root": str(root)}).raise_for_status()
        for key, feature in info["features"].items():
            if feature["dtype"] == "video":
                client.get(
                    "/api/review/frame", params={"root": str(root), "camera": key.split(".")[-1], "index": 0}
                ).raise_for_status()
    cropped = trim_episode(root, output / "trimmed", 0, 0.0, 2.0)
    recompute_stats(cropped)
    subprocess.run(["linker-lerobot-verify", "--root", str(cropped), "--strict-video", "--json"], check=True)
    h5 = output / "export.h5"
    lerobot_to_h5(cropped, h5, per_episode=False)
    table = pds.dataset(cropped / "data", format="parquet").to_table()
    count = len(table)
    table = table.take(np.argsort(table["index"].to_numpy()))
    report = {
        "source": str(root),
        "output": str(output),
        "frames": count,
        "hardware_accessed": False,
        "review_api": "passed",
        "strict_video": "passed",
        "processing": "trim + stats",
        "images": {},
        "columns": [],
    }
    with h5py.File(h5, "r") as file:
        assert file.attrs["export_complete"]
        ep = file["episode_0000"]
        assert ep.attrs["export_complete"] and ep.attrs["frames"] == count
        columns = [
            ("observation.state", "observations/state"),
            ("action", "action"),
            ("timestamp", "timestamp"),
        ]
        columns.extend(
            (name, "linker/" + name.removeprefix("linker."))
            for name in table.column_names
            if name.startswith("linker.")
        )
        for column, key in columns:
            expected = np.asarray(table[column].to_pylist())
            if column == "timestamp":
                expected = expected.reshape(-1)
            np.testing.assert_allclose(ep[key][:], expected, rtol=1e-6, atol=1e-6)
            report["columns"].append(column)
        reader = DatasetReader(repo_id=cropped.name, root=cropped)
        for index in (0, count // 2, count - 1):
            frame = reader[index]
            for key in reader.meta.camera_keys:
                camera = key.split(".")[-1]
                target = ep["observations/images/" + camera]
                np.testing.assert_array_equal(target[index], _rgb_uint8(frame[key]))
                report["images"][camera] = list(target.shape)
            del frame
        reader._video_cache.clear()
    report.update(
        ok=True,
        elapsed_seconds=time.monotonic() - started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (output / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Bound AV1 worker discovery as well as BLAS threads during offline acceptance.
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    validate(args.root.expanduser().resolve(), args.output.expanduser().resolve())
