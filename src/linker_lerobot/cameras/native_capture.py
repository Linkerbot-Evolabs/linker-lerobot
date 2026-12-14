"""Configure native ROS JPEG components without a separate camera workspace."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import TypedDict


@dataclass(frozen=True)
class CameraStream:
    name: str
    input_topic: str
    output_topic: str
    container: str
    jpeg_quality: int = 95
    input_reliability: str = "best_effort"
    queue_depth: int = 2

    @property
    def node_name(self) -> str:
        return f"linker_capture_{self.name}_jpeg"

    @property
    def parameters(self) -> dict[str, str | int]:
        return {
            key: getattr(self, key)
            for key in ("input_topic", "output_topic", "jpeg_quality", "input_reliability", "queue_depth")
        }


def load_config(
    path: str | Path | None = None,
    *,
    container: str | None = None,
    jpeg_quality: int | None = None,
) -> list[CameraStream]:
    """Read camera-specific settings, with optional common CLI overrides."""
    text = Path(path).read_text() if path else files(__package__).joinpath("native_capture.json").read_text()
    config = json.loads(text)
    if not isinstance(config, dict) or set(config) != {"cameras"}:
        raise ValueError("Configuration must contain only a 'cameras' array")
    if not isinstance(config["cameras"], list) or not config["cameras"]:
        raise ValueError("At least one camera is required")
    streams = []
    allowed = set(CameraStream.__dataclass_fields__)
    for item in config["cameras"]:
        if not isinstance(item, dict) or set(item) - allowed:
            raise ValueError("Camera configuration contains unknown fields")
        values = {"container": "/linker_capture_container", **item}
        if container is not None:
            values["container"] = container
        if jpeg_quality is not None:
            values["jpeg_quality"] = jpeg_quality
        try:
            stream = CameraStream(**values)
        except TypeError as error:
            raise ValueError(f"Camera requires name, input_topic, output_topic: {error}") from error
        if not isinstance(stream.name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", stream.name):
            raise ValueError("Camera name must begin with a letter and contain only letters, digits and '_' ")
        for field in ("input_topic", "output_topic", "container"):
            value = getattr(stream, field)
            if not isinstance(value, str) or not re.fullmatch(
                r"/(?:[A-Za-z_][A-Za-z0-9_]*/)*[A-Za-z_][A-Za-z0-9_]*", value
            ):
                raise ValueError(f"{field} must be an absolute ROS name: {value!r}")
        if stream.input_topic == stream.output_topic:
            raise ValueError("Input and compressed output topics must differ")
        if type(stream.jpeg_quality) is not int or not 1 <= stream.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be an integer in 1..100")
        if type(stream.queue_depth) is not int or not 1 <= stream.queue_depth <= 100:
            raise ValueError("queue_depth must be an integer in 1..100")
        if stream.input_reliability not in ("best_effort", "reliable"):
            raise ValueError("input_reliability must be best_effort or reliable")
        streams.append(stream)
    for key in ("name", "output_topic"):
        labels = [getattr(stream, key) for stream in streams]
        if len(labels) != len(set(labels)):
            raise ValueError(f"Duplicate {key} in camera configuration")
    return streams


def _call(node, service_type, name, request, timeout):
    import rclpy

    client = node.create_client(service_type, name)
    try:
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"Service not available: {name}; check container and ROS_DOMAIN_ID")
        future = client.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        if not future.done():
            future.cancel()
            raise RuntimeError(f"Service timed out: {name}")
        result = future.result()
        if result is None:
            raise RuntimeError(f"Service returned no response: {name}")
        return result
    finally:
        node.destroy_client(client)


def load_components(node, streams: list[CameraStream], timeout: float = 10.0) -> list[str]:
    """Load missing components; reuse only if existing immutable settings match."""
    from composition_interfaces.srv import ListNodes, LoadNode
    from rcl_interfaces.srv import GetParameters
    from rclpy.parameter import Parameter, parameter_value_to_python

    # Check all component containers before changing any of them.
    containers = {
        name: _call(node, ListNodes, name + "/_container/list_nodes", ListNodes.Request(), timeout)
        for name in dict.fromkeys(stream.container for stream in streams)
    }
    statuses = []
    for stream in streams:
        existing = containers[stream.container]
        node_name = "/" + stream.node_name
        if node_name in existing.full_node_names:
            index = list(existing.full_node_names).index(node_name)
            params = _call(
                node,
                GetParameters,
                node_name + "/get_parameters",
                GetParameters.Request(names=list(stream.parameters)),
                timeout,
            )
            actual = [parameter_value_to_python(value) for value in params.values]
            if actual != list(stream.parameters.values()):
                component_id = existing.unique_ids[index]
                raise RuntimeError(
                    f"{node_name} already exists with different settings. Stop recording, then unload with "
                    f"'ros2 component unload {stream.container} {component_id}' and rerun preparation."
                )
            status = "reused"
        else:
            request = LoadNode.Request(
                package_name="linker_native_camera",
                plugin_name="linker_native_camera::JpegPublisher",
                node_name=stream.node_name,
                node_namespace="/",
            )
            request.parameters = [
                Parameter(key, value=value).to_parameter_msg() for key, value in stream.parameters.items()
            ]
            request.extra_arguments = [Parameter("use_intra_process_comms", value=True).to_parameter_msg()]
            result = _call(node, LoadNode, stream.container + "/_container/load_node", request, timeout)
            if not result.success:
                raise RuntimeError(f"Cannot load {node_name}: {result.error_message}")
            status = "loaded"
        print(f"{status}: {node_name} -> {stream.output_topic} (JPEG {stream.jpeg_quality})", flush=True)
        statuses.append(status)
    return statuses


class FrameSample(TypedDict):
    stamps: list[int]
    received: float
    shape: tuple[int, int] | None


def check_frames(node, streams: list[CameraStream], timeout: float = 10.0) -> None:
    """Require three distinct advancing source timestamps and decodable JPEGs."""
    import cv2
    import numpy as np
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage

    samples: dict[str, FrameSample] = {
        stream.output_topic: {"stamps": [], "received": 0.0, "shape": None} for stream in streams
    }

    def receive(topic, message):
        if not message.data or "jpeg" not in message.format:
            return
        sample = samples[topic]
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        if sample["shape"] is None:
            image = cv2.imdecode(np.frombuffer(bytes(message.data), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None:
                return
            sample["shape"] = image.shape[:2]
        if not sample["stamps"] or stamp > sample["stamps"][-1]:
            sample["stamps"].append(stamp)
            sample["stamps"] = sample["stamps"][-3:]
            sample["received"] = time.monotonic()

    subscriptions = [
        node.create_subscription(
            CompressedImage,
            topic,
            lambda message, topic=topic: receive(topic, message),
            QoSProfile(depth=3, reliability=ReliabilityPolicy.RELIABLE),
        )
        for topic in samples
    ]
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if all(
                len(item["stamps"]) == 3 and time.monotonic() - item["received"] < 1
                for item in samples.values()
            ):
                for topic, item in samples.items():
                    shape = item["shape"]
                    assert shape is not None  # Stamps are accepted only after successful JPEG decoding.
                    height, width = shape
                    print(f"ready: {topic} ({width}x{height}, advancing source timestamps)", flush=True)
                return
        raise RuntimeError(f"No fresh JPEG stream; check raw camera topics/QoS: {samples}")
    finally:
        for subscription in subscriptions:
            node.destroy_subscription(subscription)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON camera configuration; default: three native left-eye streams")
    parser.add_argument(
        "--container", help="Override component container for every camera (absolute ROS name)"
    )
    parser.add_argument(
        "--jpeg-quality", type=int, help="Override JPEG quality for every camera (1..100, default 95)"
    )
    parser.add_argument(
        "--timeout", type=float, default=10, help="Service/frame timeout in seconds (default 10)"
    )
    parser.add_argument(
        "--skip-check", action="store_true", help="Load components without requiring live camera frames"
    )
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        streams = load_config(args.config, container=args.container, jpeg_quality=args.jpeg_quality)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    import rclpy

    rclpy.init(args=[])
    node = rclpy.create_node("linker_native_capture_setup")
    try:
        load_components(node, streams, args.timeout)
        if not args.skip_check:
            check_frames(node, streams, args.timeout)
        return 0
    except (RuntimeError, KeyboardInterrupt) as error:
        print(f"Camera preparation failed: {error}", file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
