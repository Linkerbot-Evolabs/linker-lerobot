"""Register image configuration without loading the ROS transport.

The camera factory resolves Ros2ImageCamera lazily when a capture client needs it.
"""

from linker_lerobot.cameras.ros2_image.config_ros2_image import Ros2ImageCameraConfig

__all__ = ["Ros2ImageCamera", "Ros2ImageCameraConfig"]


def __getattr__(name):
    if name != "Ros2ImageCamera":
        raise AttributeError(name)
    from linker_lerobot.cameras.ros2_image.camera_ros2_image import Ros2ImageCamera

    globals()[name] = Ros2ImageCamera
    return Ros2ImageCamera
