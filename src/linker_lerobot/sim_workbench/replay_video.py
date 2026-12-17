"""Render the rollout cameras at the selected video size on an independent EGL context."""

from contextlib import contextmanager

from linker_lerobot.robots.dual_o6_scene import CAMERA_NAMES

VIDEO_SIZES = {"640x360": (640, 360), "1280x720": (1280, 720), "1920x1080": (1920, 1080)}
DEFAULT_VIDEO_RESOLUTION = "1280x720"


def video_size(resolution):
    if not isinstance(resolution, str) or resolution not in VIDEO_SIZES:
        raise ValueError(f"录像分辨率须为 {', '.join(VIDEO_SIZES)}")
    return VIDEO_SIZES[resolution]


@contextmanager
def replay_frames(robot, resolution, on_frame):
    if on_frame is None or resolution is None:
        yield on_frame
        return

    import numpy as np

    from .preview import CameraPreview

    width, height = video_size(resolution)
    wrist_width = 2 * round(width / 6)
    head, left, right = CAMERA_NAMES
    views = {
        head: (width - wrist_width, height),
        left: (wrist_width, height // 2),
        right: (wrist_width, height // 2),
    }
    renderer = CameraPreview(robot.model)

    def render(_observation, step, latency):
        images = renderer.worker.submit(
            renderer.render_views, views, robot.data.qpos.copy(), robot.data.time
        ).result()
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        rgb[:, :-wrist_width] = images[head]
        rgb[: height // 2, -wrist_width:] = images[left]
        rgb[height // 2 :, -wrist_width:] = images[right]
        on_frame(rgb, step, latency)

    try:
        yield render
    finally:
        renderer.close()
