#!/usr/bin/env python3
"""Compare conversion outputs against each other and their source RGB frames."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path


def video_frame(meta, root, key, episode, frame):
    offset = float(meta.episodes[episode][f"videos/{key}/from_timestamp"])
    timestamp = offset + frame / meta.fps
    with av.open(str(root / meta.get_video_file_path(episode, key))) as container:
        stream = container.streams.video[0]
        container.seek(max(0, int(timestamp / stream.time_base)), stream=stream, backward=True)
        for decoded in container.decode(stream):
            if abs(float(decoded.pts * decoded.time_base) - timestamp) <= 0.1 / meta.fps:
                return decoded.to_ndarray(format="rgb24")
    raise ValueError(f"Missing video frame: {key} episode={episode} frame={frame}")


def ssim(reference, candidate, shape, stats):
    height, width, _ = shape
    command = ["ffmpeg", "-nostdin", "-v", "error"]
    for path in [reference, candidate]:
        command += [
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            "30",
            "-i",
            str(path),
        ]
    command += [
        "-filter_complex",
        f"[0:v]format=gbrp[a];[1:v]format=gbrp[b];[a][b]ssim=stats_file={stats}",
        "-f",
        "null",
        "-",
    ]
    subprocess.run(command, check=True, capture_output=True)
    return [float(x) for x in re.findall(r"All:([0-9.]+)", stats.read_text())]


def main():
    global av, cv2, np, pds, LeRobotDatasetMetadata, _image, ControlIndex
    import av
    import cv2
    import numpy as np
    import pyarrow.dataset as pds

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from linker_lerobot.convert.task_collection import _image
    from linker_lerobot.web.raw_index import ControlIndex

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--candidate-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    reports = [json.loads(p.read_text()) for p in [args.baseline_report, args.candidate_report]]
    roots = [Path(r["output"]).resolve() for r in reports]
    metas = [LeRobotDatasetMetadata("linker/benchmark", root=root) for root in roots]
    tables = [pds.dataset(root / "data").to_table() for root in roots]
    assert tables[0].equals(tables[1]), "Numeric data differs"
    assert (
        metas[0].total_frames == metas[1].total_frames and metas[0].total_episodes == metas[1].total_episodes
    )
    assert metas[0].camera_keys == metas[1].camera_keys
    stats_delta = 0.0
    for key in metas[0].stats:
        for name, values in metas[0].stats[key].items():
            other = metas[1].stats[key][name]
            np.testing.assert_allclose(values, other, rtol=1e-6, atol=1e-8)
            stats_delta = max(stats_delta, float(np.max(np.abs(np.asarray(values) - np.asarray(other)))))
    sources = {Path(path).name: Path(path) for path in reports[0]["sources"]}
    training_path = roots[0] / "meta/linker/training_view.json"
    training = json.loads(training_path.read_text()) if training_path.exists() else None
    indices = np.unique(
        np.linspace(0, metas[0].total_frames - 1, min(args.samples, metas[0].total_frames))
        .round()
        .astype(int)
    )
    control_indexes = {}
    result = {
        "numeric_data_equal": True,
        "stats_max_abs_difference": stats_delta,
        "frames": metas[0].total_frames,
        "episodes": metas[0].total_episodes,
        "sample_indices": indices.tolist(),
        "ssim_method": "FFmpeg ssim on planar RGB (gbrp), referenced to pre-encode RGB",
        "cameras": {},
    }
    with tempfile.TemporaryDirectory(prefix="linker-video-quality-") as scratch:
        scratch = Path(scratch)
        for key in metas[0].camera_keys:
            name = key.removeprefix("observation.images.")
            paths = [scratch / f"{kind}.rgb" for kind in ["reference", "baseline", "candidate"]]
            with (
                paths[0].open("wb") as reference,
                paths[1].open("wb") as baseline,
                paths[2].open("wb") as candidate,
            ):
                for index in indices:
                    episode = int(tables[0]["episode_index"][int(index)].as_py())
                    frame = int(tables[0]["frame_index"][int(index)].as_py())
                    if training:
                        segment = training["segments"][episode]
                        source = sources[segment["source_id"]]
                        raw_index = segment["origin_step_ids"][frame]
                    else:
                        source, raw_index = next(iter(sources.values())), int(index)
                    if source not in control_indexes:
                        control_indexes[source] = ControlIndex(source / "control.mcap")
                    _, _, message = next(control_indexes[source].images(raw_index, raw_index + 1, [name]))
                    image = cv2.cvtColor(
                        cv2.imdecode(np.frombuffer(message.data, np.uint8), cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB,
                    )
                    if training:
                        image = _image(image, training["image_size"])
                    old = video_frame(metas[0], roots[0], key, episode, frame)
                    new = video_frame(metas[1], roots[1], key, episode, frame)
                    assert image.shape == old.shape == new.shape
                    reference.write(image.tobytes())
                    baseline.write(old.tobytes())
                    candidate.write(new.tobytes())
            scores = [ssim(paths[0], paths[i], image.shape, scratch / f"ssim-{i}.txt") for i in [1, 2]]
            assert len(scores[0]) == len(scores[1]) == len(indices)
            old_mean, new_mean = (float(np.mean(values)) for values in scores)
            result["cameras"][name] = {
                "baseline_mean": old_mean,
                "candidate_mean": new_mean,
                "difference": new_mean - old_mean,
                "passed": new_mean >= old_mean - 0.005,
            }
            print(name, result["cameras"][name], flush=True)
    result["passed"] = all(camera["passed"] for camera in result["cameras"].values())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit("Video quality regression exceeds the accepted SSIM tolerance")


if __name__ == "__main__":
    from offline_bootstrap import offline_guard

    with offline_guard("compare_conversion_quality"):
        main()
