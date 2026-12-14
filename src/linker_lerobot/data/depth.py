"""Metric depth tensors aligned causally to the recorded control receive clock."""

from __future__ import annotations

import heapq
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def decode_depth(msg):
    """Decode Image without losing endian, row padding, or float precision."""
    encoding = msg.encoding.upper()
    if encoding not in {"16UC1", "32FC1"}:
        raise ValueError(f"Unsupported depth encoding {msg.encoding!r}; expected 16UC1 or 32FC1")
    dtype = np.dtype((">" if msg.is_bigendian else "<") + ("u2" if encoding == "16UC1" else "f4"))
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    if h <= 0 or w <= 0 or step < w * dtype.itemsize or len(msg.data) != h * step:
        raise ValueError("Invalid depth dimensions, stride or payload length")
    raw = np.ndarray((h, w), dtype=dtype, buffer=bytes(msg.data), strides=(step, dtype.itemsize))
    metres = raw.astype(np.float32)
    scale = 0.001 if encoding == "16UC1" else 1.0
    metres *= scale
    # Zero is exclusively missing depth. Pixel validity is depth > 0;
    # source bytes (including NaN/Inf) remain in the original MCAP.
    metres[~np.isfinite(metres) | (metres <= 0)] = 0
    return metres, {"encoding": encoding, "scale_to_metres": scale, "shape": [h, w]}


def iter_depth(paths, topic):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    with ExitStack() as stack:
        streams = [
            make_reader(
                stack.enter_context(Path(p).open("rb")), decoder_factories=[DecoderFactory()]
            ).iter_decoded_messages(topics=[topic])
            for p in paths
        ]
        last_source = None
        for row in heapq.merge(*streams, key=lambda r: r.message.log_time):
            if row.schema is None or row.schema.name != "sensor_msgs/msg/Image":
                raise ValueError(f"{topic}: metric depth requires sensor_msgs/msg/Image")
            msg = row.decoded_message
            value, info = decode_depth(msg)
            source = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
            regressed = last_source is not None and source > 0 and source < last_source
            if source > 0:
                last_source = max(source, last_source or source)
            yield (
                int(row.message.log_time),
                value,
                {
                    **info,
                    "source_stamp_ns": source or -1,
                    "frame_id": msg.header.frame_id,
                    "timestamp_regressed": regressed,
                },
            )


class DepthAlignment:
    """One-frame lookahead per topic; no episode-sized decoded-image cache."""

    def __init__(self, paths, mapping, fps):
        self.paths, self.mapping = list(paths), dict(mapping)
        self.max_age_ns = int(max(2 / fps, 0.1) * 1e9)
        self.streams, self.pending, self.latest, self.metadata = {}, {}, {}, {}
        try:
            for key, topic in self.mapping.items():
                stream = iter_depth(self.paths, topic)
                self.streams[key] = stream
                first = next(stream, None)
                if first is None:
                    raise ValueError(f"Selected depth topic contains no samples: {topic}")
                self.pending[key] = first
                self.metadata[key] = {
                    **first[2],
                    "topic": topic,
                    "unit": "m",
                    "dtype": "float32",
                    "alignment": "latest_receive_at_or_before_control",
                    "max_age_ns": self.max_age_ns,
                    "pixel_validity": "finite positive depth; zero means missing",
                    "preprocessing": "native resolution; no RGB crop or resize applied",
                }
        except Exception:
            self.close()
            raise

    def close(self):
        for stream in self.streams.values():
            stream.close()

    def features(self):
        result = {}
        for key, info in self.metadata.items():
            result[f"observation.depth.{key}"] = {
                "dtype": "float32",
                "shape": tuple(info["shape"]),
                "names": ["height", "width"],
            }
            for suffix, dtype in [
                ("valid", "float32"),
                ("source_stamp_ns", "int64"),
                ("receive_time_ns", "int64"),
                ("age_ns", "int64"),
            ]:
                result[f"linker.depth_{suffix}.{key}"] = {"dtype": dtype, "shape": (1,), "names": None}
        return result

    def frame(self, control_time_ns):
        result = {}
        for key, info in self.metadata.items():
            pending = self.pending[key]
            while pending is not None and pending[0] <= control_time_ns:
                if list(pending[1].shape) != info["shape"] or pending[2]["encoding"] != info["encoding"]:
                    raise ValueError(f"Depth shape/encoding changed during episode: {key}")
                self.latest[key] = pending
                pending = next(self.streams[key], None)
            self.pending[key] = pending
            sample = self.latest.get(key)
            age = control_time_ns - sample[0] if sample else -1
            valid = (
                sample is not None and 0 <= age <= self.max_age_ns and not sample[2]["timestamp_regressed"]
            )
            result[f"observation.depth.{key}"] = (
                sample[1].copy() if valid else np.zeros(info["shape"], np.float32)
            )
            values = {
                "valid": valid,
                "source_stamp_ns": sample[2]["source_stamp_ns"] if sample else -1,
                "receive_time_ns": sample[0] if sample else -1,
                "age_ns": age,
            }
            for suffix, value in values.items():
                result[f"linker.depth_{suffix}.{key}"] = np.array(
                    [value], np.float32 if suffix == "valid" else np.int64
                )
        return result


def verify_depth(root):
    """Check stored tensors and timing, including presence of declared streams."""
    import pyarrow.dataset as pds

    from linker_lerobot.data.capture import load_manifest

    manifest = load_manifest(root)
    if not manifest:
        return []
    declared = {key for ep in manifest.get("episodes", {}).values() for key in ep.get("depth", {})}
    if not declared:
        return []
    errors = []
    try:
        dataset = pds.dataset(root / "data", format="parquet")
        columns = ["episode_index"] + [
            name
            for key in sorted(declared)
            for name in [
                f"observation.depth.{key}",
                f"linker.depth_valid.{key}",
                f"linker.depth_age_ns.{key}",
            ]
        ]
        for batch in dataset.to_batches(columns=columns, batch_size=16):
            for row in batch.to_pylist():
                episode = manifest["episodes"][str(row["episode_index"])]
                for key, meta in episode.get("depth", {}).items():
                    value = np.asarray(row[f"observation.depth.{key}"])
                    raw_valid = row[f"linker.depth_valid.{key}"]
                    raw_age = row[f"linker.depth_age_ns.{key}"]
                    valid = float(
                        raw_valid[0] if isinstance(raw_valid, (list, tuple, np.ndarray)) else raw_valid
                    )
                    age = int(raw_age[0] if isinstance(raw_age, (list, tuple, np.ndarray)) else raw_age)
                    if (
                        meta.get("unit") != "m"
                        or meta.get("dtype") != "float32"
                        or list(value.shape) != meta["shape"]
                        or not np.isfinite(value).all()
                        or np.any(value < 0)
                        or valid not in (0, 1)
                        or (valid and not 0 <= age <= meta["max_age_ns"])
                        or (not valid and np.any(value != 0))
                    ):
                        return [
                            f"Invalid depth tensor, validity or timing: episode {row['episode_index']} / {key}"
                        ]
    except Exception as exc:
        errors.append(f"Depth verification failed: {exc}")
    return errors
