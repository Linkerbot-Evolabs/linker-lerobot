"""LeRobot joint-table adapter for the upstream primitive runner."""

import time as time  # Retained for callers that inject a deterministic clock.

from hand_gesture_primitives.workbench_runner import HandPrimitiveRunner as _Runner, RunnerStatus

from linker_lerobot.robots.hand import joint_tables

__all__ = ["HandPrimitiveRunner", "RunnerStatus", "stub_urdf"]


def stub_urdf(model: str, side: str) -> str:
    """Minimal URDF carrying only the hand joint limits the converter needs."""
    return joint_tables.controller_urdf(model, side)


class HandPrimitiveRunner(_Runner):
    def __init__(self, model, side, control_rate, joint_names=None, speed_scale=1.0):
        from linker_lerobot.hands.poses import adapter

        model = joint_tables.canonical_model(model)
        super().__init__(model, side, control_rate, joint_names, speed_scale, adapter=adapter(model, side))
