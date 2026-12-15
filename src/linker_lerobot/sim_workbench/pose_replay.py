"""Play a measured station pose through the MuJoCo position servos."""

import math
import time

import numpy as np


def replay_group(device, backend, target, speed, acceleration, timeout_s, tolerance):
    """Follow one synchronized joint path and leave its loaded setpoints in place."""
    device.check_ready()
    start = backend.read_state().q.copy()
    setpoint = backend.pose_replay(start, target)
    delta = target - start
    travel = float(np.max(np.abs(delta)))
    period = 1.0 / backend.world.robot.config.fps
    # For cubic smoothstep the maximum slope is 1.5 and the peak acceleration is 6.
    duration = max(period, 1.5 * travel / speed, math.sqrt(6 * travel / acceleration))
    elapsed = stable = 0.0
    last_stamp = None
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        device.check_ready()
        feedback = backend.read_state()
        if feedback.stamp_ns != last_stamp:
            last_stamp = feedback.stamp_ns
            progress = min(1.0, elapsed / duration)
            reference = start + delta * (progress**2 * (3 - 2 * progress))
            command = setpoint(reference)
            device.check_ready()
            backend.write_targets(command)
            error = np.max(np.abs(feedback.q - reference))
            # A blocked servo must not accumulate a distant goal. Advance only
            # on fresh physics frames while the measured joints track the path.
            if error <= max(tolerance, 2 * speed * period):
                elapsed += period
            stable = stable + period if progress == 1.0 and error <= tolerance else 0.0
            if stable >= 0.4:
                return
        time.sleep(min(0.01, period / 2))
    raise TimeoutError("仿真关节回放超时，已停止推进轨迹")
