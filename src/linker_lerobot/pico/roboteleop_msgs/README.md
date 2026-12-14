# roboteleop_msgs

This package provides message definitions used by the roboteleop stack.

Build

From the workspace root (ensure ROS 2 environment sourced):

```bash
colcon build --packages-select roboteleop_msgs
```

Then source the install space, e.g.:

```bash
source install/setup.bash
```

Use

In another package, add a dependency on `roboteleop_msgs` and import the required message type directly (for example `roboteleop_msgs.msg.PicoState` in Python).
