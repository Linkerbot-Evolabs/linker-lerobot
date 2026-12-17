#!/usr/bin/env python3
"""Inspect or export a joint-position training view of a local LeRobot v3 dataset."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from linker_lerobot.data.readiness import require_ready  # noqa: E402
from linker_lerobot.data.store import atomic_write_json  # noqa: E402
from linker_lerobot.data.transactions import staged_output  # noqa: E402
from linker_lerobot.hardware_contract import file_digest, load_dataset_contract  # noqa: E402

IMAGE = "observation.images."
STATE = "observation.state"
ACTION = "action"


def _info(root):
    require_ready(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0" or info.get("fps", 0) <= 0:
        raise ValueError(f"Expected a LeRobot v3.0 dataset with positive FPS in {root}")
    return info


def _names(features, key):
    spec = features[key]
    names = spec.get("names")
    if not names or spec["shape"] != [len(names)] or len(set(names)) != len(names):
        raise ValueError(f"Expected a vector with unique joint names in {key}")
    return names


def _camera_map(features, selections):
    available = [key.removeprefix(IMAGE) for key in features if key.startswith(IMAGE)]
    mapping = {}
    for selection in selections or available:
        old, sep, new = selection.partition("=")
        new = new if sep else old
        if old not in available or not all(re.fullmatch(r"[\w.-]+", name) for name in (old, new)):
            raise ValueError(f"Invalid camera {selection!r}. Available cameras: {available}")
        if IMAGE + old in mapping or IMAGE + new in mapping.values():
            raise ValueError(f"Duplicate camera in {selection}")
        mapping[IMAGE + old] = IMAGE + new
    return mapping


def _plan(source, side, cameras, reference):
    info = _info(source)
    features = info["features"]
    mapping = _camera_map(features, cameras)
    actions = _names(features, ACTION)
    sides = ("left", "right") if side == "both" else (side,)
    joints = []
    for selected in sides:
        for group in ("arm", "hand"):
            prefix = f"{selected}_{group}."
            names = [n for n in actions if n.startswith(prefix) and n.endswith(".pos")]
            if group == "arm" and not names:
                raise ValueError(f"Missing {selected} arm joint positions")
            joints.extend(names)
    if reference:
        ref = _info(reference)
        expected = ref["features"]
        if ref["fps"] != info["fps"]:
            raise ValueError("Reference FPS differs. Resample explicitly before projection.")
        order = _names(expected, ACTION)
        if set(order) != set(joints) or _names(expected, STATE) != order:
            raise ValueError("Reference must contain the same joint positions for state and action")
        joints = order
        if set(mapping.values()) != {k for k in expected if k.startswith(IMAGE)}:
            raise ValueError("Output camera names differ from reference")
        for src, dst in mapping.items():
            if features[src]["shape"] != expected[dst]["shape"]:
                raise ValueError(f"Image shape differs for {dst}")
        for key in (STATE, ACTION):
            if features[key]["dtype"] != expected[key]["dtype"]:
                raise ValueError(f"Reference dtype differs for {key}")
    columns = {}
    for key in (STATE, ACTION, "linker.state_valid"):
        if key == "linker.state_valid" and key not in features:
            continue
        names = _names(features, key)
        columns[key] = [names.index(n) for n in joints]
        features[key].update(shape=[len(joints)], names=joints)
    info["features"] = {
        **{k: v for k, v in features.items() if not k.startswith(IMAGE)},
        **{dst: features[src] for src, dst in mapping.items()},
    }
    return info, columns, mapping


def _write_parquet(path, destination, columns, mapping):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    result = {}
    for key in table.column_names:
        # Episodes store per-camera video offsets and per-feature statistics.
        parts = key.split("/")
        field = parts[1] if parts[0] in ("stats", "videos") else key
        if field.startswith(IMAGE) and field not in mapping:
            continue
        value = table[key]
        if field in columns and parts[-1] != "count":
            selected = columns[field]
            dtype = value.type.value_type
            shape = pa.list_(dtype, len(selected)) if len(parts) == 1 else pa.list_(dtype)
            value = pa.array([[row[i] for i in selected] for row in value.to_pylist()], type=shape)
        result[key.replace(field, mapping.get(field, field), 1)] = value
    # Hugging Face also stores vector lengths and image types in Arrow schema metadata.
    metadata = table.schema.metadata or {}
    if b"huggingface" in metadata:
        doc = json.loads(metadata[b"huggingface"])
        specs = doc["info"]["features"]
        for key, indices in columns.items():
            if key in specs:
                specs[key]["length"] = len(indices)
        doc["info"]["features"] = {
            mapping.get(k, k): v for k, v in specs.items() if not k.startswith(IMAGE) or k in mapping
        }
        metadata[b"huggingface"] = json.dumps(doc).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(result).replace_schema_metadata(metadata), destination)
    return table.num_rows


def project(source, *, side, cameras=(), reference=None, output=None):
    info, columns, mapping = _plan(source, side, cameras, reference)
    report = {
        "source_info_sha256": file_digest(source / "meta/info.json"),
        "robot_type": info.get("robot_type"),
        "fps": info["fps"],
        "episodes": info["total_episodes"],
        "frames": info["total_frames"],
        "joint_names": info["features"][ACTION]["names"],
        "source_indices": columns,
        "camera_map": mapping,
        "reference_info_sha256": file_digest(reference / "meta/info.json") if reference else None,
    }
    if output is None:
        return report
    if load_dataset_contract(source) is not None:
        raise ValueError("Cannot change joint or camera bindings of a hardware-bound dataset")
    with staged_output(output, sources=[source, reference] if reference else [source]) as stage:
        for section, expected in (("data", "total_frames"), ("meta/episodes", "total_episodes")):
            count = sum(
                _write_parquet(path, stage / path.relative_to(source), columns, mapping)
                for path in (source / section).glob("chunk-*/file-*.parquet")
            )
            if count != info[expected] or count == 0:
                raise ValueError(f"Unexpected row count in {section}")
        for src, dst in mapping.items():
            if info["features"][dst]["dtype"] == "video":
                shutil.copytree(source / "videos" / src, stage / "videos" / dst)
        for filename in ("tasks.parquet", "subtasks.parquet"):
            path = source / "meta" / filename
            if path.exists() or filename == "tasks.parquet":
                shutil.copyfile(path, stage / "meta" / filename)
        stats = json.loads((source / "meta/stats.json").read_text())
        for key, indices in columns.items():
            for agg, values in stats[key].items():
                if agg != "count":
                    stats[key][agg] = [values[i] for i in indices]
        stats = {mapping.get(k, k): v for k, v in stats.items() if not k.startswith(IMAGE) or k in mapping}
        atomic_write_json(stage / "meta/stats.json", stats)
        atomic_write_json(stage / "meta/info.json", info)
        atomic_write_json(stage / "meta/linker/sim_projection.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--side", choices=["left", "right", "both"], required=True)
    parser.add_argument("--camera", action="append", help="Keep NAME or rename OLD=NEW. Repeat per camera.")
    parser.add_argument("--reference", type=Path, help="Match joint order, FPS, RGB names and dimensions")
    parser.add_argument("--output", type=Path, help="New directory. Omit for a read-only metadata check.")
    args = parser.parse_args()
    try:
        report = project(
            args.source, side=args.side, cameras=args.camera, reference=args.reference, output=args.output
        )
    except (ValueError, KeyError, IndexError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
