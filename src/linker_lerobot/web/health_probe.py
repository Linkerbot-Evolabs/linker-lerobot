"""Bounded read-only ROS feedback sampling, with explicit subscription ownership."""

from __future__ import annotations

import time

import numpy as np

from linker_lerobot.ros2.context import stamp_to_ns


def sample_feedback(ctx, devices, duration_s=0.5):
    from sensor_msgs.msg import CompressedImage, Image, JointState

    samples, handles = {}, []

    def callback(device, msg):
        name = device["name"]
        previous = samples.get(name, {})
        stamp = stamp_to_ns(msg.header.stamp)
        invalid, error = [], None
        try:
            if device.get("kind") == "camera":
                if isinstance(msg, Image):
                    # Decode one message per callback so a corrupt payload never
                    # counts as healthy simply because its header arrived.
                    if msg.encoding.upper() in {"16UC1", "32FC1"}:
                        from linker_lerobot.data.depth import decode_depth

                        decode_depth(msg)
                    else:
                        from lerobot.cameras.configs import ColorMode
                        from linker_lerobot.cameras.ros2_image.camera_ros2_image import decode_image_msg

                        decode_image_msg(msg, ColorMode.RGB)
                else:
                    from lerobot.cameras.configs import ColorMode
                    from linker_lerobot.cameras.ros2_image.camera_ros2_image import decode_compressed_msg

                    decode_compressed_msg(msg, ColorMode.RGB)
            else:
                expected = device.get("joint_names") or []
                positions = np.asarray(msg.position, dtype=float)
                if device["backend"] == "linkerhand_cb":
                    from linker_lerobot.robots.hand.joint_tables import joint_names

                    count = len(joint_names(device["model"]))
                    if len(positions) != count:
                        raise ValueError(f"expected {count} positions, got {len(positions)}")
                    selected = positions
                elif expected:
                    mapping = {n: i for i, n in enumerate(msg.name)}
                    selected = np.array([positions[mapping[n]] for n in expected])
                else:
                    raise ValueError("joint mapping is not configured")
                invalid = [str(i) for i in np.flatnonzero(~np.isfinite(selected))]
                if not len(selected) or invalid:
                    raise ValueError("nonfinite or empty positions")
        except Exception as exc:
            error = str(exc)
        samples[name] = {
            "receive_monotonic_ns": time.monotonic_ns(),
            "source_stamp_ns": stamp,
            "timestamp_regressed": bool(previous.get("timestamp_regressed"))
            or (
                stamp is not None
                and previous.get("source_stamp_ns") is not None
                and stamp < previous["source_stamp_ns"]
            ),
            "valid": error is None,
            "invalid_positions": invalid,
            "error": error,
            "messages": previous.get("messages", 0) + 1,
        }

    try:
        graph = ctx.topics()
        for device in devices:
            topic = device.get("topic")
            if not topic or device["backend"] == "mock":
                continue
            types = graph.get(ctx.node.resolve_topic_name(topic), [])
            if len(types) != 1:
                continue
            message_type = {
                "sensor_msgs/msg/Image": Image,
                "sensor_msgs/msg/CompressedImage": CompressedImage,
                "sensor_msgs/msg/JointState": JointState,
            }.get(types[0])
            if message_type is None:
                continue
            handle = ctx.node.create_subscription(
                message_type,
                topic,
                lambda msg, d=device: callback(d, msg),
                ctx.image_qos(topic, depth=1) if device.get("kind") == "camera" else ctx.sensor_qos(),
            )
            handles.append(handle)
        time.sleep(duration_s)
    finally:
        for handle in handles:
            ctx.node.destroy_subscription(handle)
    return samples
