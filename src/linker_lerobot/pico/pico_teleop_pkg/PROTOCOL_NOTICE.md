# PXREAService protocol attribution

`proto/PXREAService.proto` and the generated `proto/PXREAService_pb2*.py` files
implement the `PXREAService.EAService` protocol used by
[XRoboToolkit-PC-Service](https://github.com/XR-Robotics/XRoboToolkit-PC-Service).

That upstream project is licensed under the Apache License 2.0. The protocol
constants in `pico_device_manager.py` are derived from the same project. The
Python bridge, device manager, ROS message definitions, and session logic in this
directory are Linker implementations.

The repository root `LICENSE` contains the Apache License 2.0 text. This notice
retains the upstream attribution required by that license.
