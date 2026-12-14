#!/usr/bin/env python3
"""Compare fixed offline conversion workloads without modifying recorded episodes.

Run baseline and streaming sequentially on an otherwise idle host. A baseline
source snapshot is supplied explicitly, so its existing local fixes are included.
"""

import argparse
import contextlib
import json
import os
import resource
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-episode", type=Path, help="episode directory for --scenario native")
    parser.add_argument("--collection", type=Path, help="collection directory for --scenario full/batch")
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--scenario", choices=["native", "batch", "full"], required=True)
    parser.add_argument("--baseline-src", type=Path)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    if args.scenario == "native" and args.source_episode is None:
        parser.error("--source-episode is required for the native scenario")
    if args.scenario in {"batch", "full"} and args.collection is None:
        parser.error("--collection is required for the batch/full scenarios")
    if args.baseline_src:
        sys.path.insert(0, str(args.baseline_src.resolve()))
    import linker_lerobot
    from linker_lerobot.convert import ConvertRequest, convert_mcap
    from linker_lerobot.convert.task_collection import generate_collection
    from linker_lerobot.data import DataRoot, Episode, Task
    from linker_lerobot.data.collections import configure_collection

    if args.baseline_src and not Path(linker_lerobot.__file__).resolve().is_relative_to(
        args.baseline_src.resolve()
    ):
        raise RuntimeError("Baseline source override was not applied")
    implementation = "baseline" if args.baseline_src else "streaming"
    args.report_root.mkdir(parents=True, exist_ok=True)
    label = f"{args.scenario}-{implementation}-{args.run}"
    report_path = args.report_root / f"{label}.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    report = {
        "scenario": args.scenario,
        "implementation": implementation,
        "source_code": str(linker_lerobot.__file__),
        "run": args.run,
    }
    with tempfile.TemporaryDirectory(prefix="linker-conversion-benchmark-") as temporary:
        scratch = Path(temporary)
        out = scratch / "dataset"
        if args.scenario == "native":
            source = args.source_episode

            def operation():
                return convert_mcap(
                    ConvertRequest(mcap=source, output_root=out, repo_id="linker/native-benchmark")
                )

            report["sources"] = [str(source)]
        elif args.scenario == "full":
            data = DataRoot(args.source_root)
            marker = json.loads((args.collection / "collection.json").read_text())
            task_id = marker["task_id"]
            out = args.collection / "datasets" / f"lerobot_streaming_av1_{args.run}"
            if out.exists():
                raise FileExistsError(out)

            class ProgressContext:
                def log(self, message):
                    print(message, flush=True)

                def report(self, progress, message, metrics):
                    path = args.report_root / f"{label}-progress.json"
                    temporary_path = path.with_suffix(".tmp")
                    temporary_path.write_text(
                        json.dumps(
                            {"progress": progress, "message": message, "metrics": metrics}, ensure_ascii=False
                        )
                    )
                    temporary_path.replace(path)

                def progress(self, progress, message=None):
                    self.report(progress, message, {})

            def operation():
                return generate_collection(
                    data, task_id, out, camera_names=["head_left", "right_left"], ctx=ProgressContext()
                )

            report["sources"] = [str(args.collection)]
        else:
            source_episodes = []
            for path in (args.collection / "episodes").glob("*/episode.json"):
                episode = Episode.model_validate_json(path.read_text())
                if episode.save_status == "saved" and episode.valid is True and episode.outcome == "success":
                    source_episodes.append((episode.frames, path, episode))
            source_episodes.sort(key=lambda item: (item[0], str(item[1])))
            picked = [
                source_episodes[i]
                for i in [
                    len(source_episodes) // 10,
                    len(source_episodes) // 2,
                    len(source_episodes) * 9 // 10,
                ]
            ]
            data = DataRoot(scratch / "data")
            task = configure_collection(
                data,
                Task(
                    id="BENCH",
                    name="Conversion benchmark",
                    description=picked[0][2].task_snapshot.description,
                ),
                str(scratch / "collection"),
                3,
            )
            report["sources"] = []
            for _, path, ep in picked:
                directory = Path(task.storage_dir) / "episodes" / ep.id
                directory.mkdir(parents=True)
                (directory / "control.mcap").symlink_to(path.parent / "control.mcap")
                data.episodes.register(ep.id, directory)
                ep = ep.model_copy(
                    update={"task_id": task.id, "task_snapshot": task, "collection_root": task.storage_dir}
                )
                data.episodes.save(ep, ep.id)
                report["sources"].append(str(path.parent))
            out = Path(task.storage_dir) / "datasets/result"

            def operation():
                return generate_collection(data, task.id, out, camera_names=["head_left", "right_left"])

        stop = threading.Event()
        peak = [0]
        monitor_root = out.parent if args.scenario == "full" else scratch

        def sample_disk():
            while not stop.is_set():
                size = 0
                for directory, _, files in os.walk(monitor_root):
                    for name in files:
                        path = Path(directory) / name
                        if "images" in path.parts or ".video-work" in path.parts:
                            with contextlib.suppress(FileNotFoundError):
                                size += path.stat().st_size
                peak[0] = max(peak[0], size)
                stop.wait(1)

        monitor = threading.Thread(target=sample_disk, daemon=True)
        monitor.start()
        started = time.monotonic()
        try:
            result = operation()
            report["elapsed_s"] = time.monotonic() - started
        finally:
            stop.set()
            monitor.join()
        info = json.loads((out / "meta/info.json").read_text())
        report.update(
            frames=info["total_frames"],
            episodes=info["total_episodes"],
            features=info["features"],
            output_bytes=sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
            peak_temporary_image_or_video_bytes=peak[0],
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        for name in ["video_encoding", "conversion_report"]:
            path = out / f"meta/linker/{name}.json"
            if path.exists():
                report[name] = json.loads(path.read_text())
        if args.scenario == "full":
            report["output"] = str(out)
            report["verification"] = result["verify"]
        elif args.keep:
            destination = args.report_root / label
            if destination.exists():
                raise FileExistsError(destination)
            shutil.move(out, destination)
            report["output"] = str(destination)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(
            json.dumps(
                {
                    key: report.get(key)
                    for key in [
                        "scenario",
                        "implementation",
                        "elapsed_s",
                        "frames",
                        "episodes",
                        "output_bytes",
                        "peak_temporary_image_or_video_bytes",
                        "output",
                    ]
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    from offline_bootstrap import offline_guard

    with offline_guard("benchmark_training_conversion"):
        main()
