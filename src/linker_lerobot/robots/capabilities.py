"""Optional arm services, separate from the joint-position backend contract."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np


class ValidationFuture(Protocol):
    """The shared subset of concurrent and ROS futures used by validation."""

    def done(self) -> bool: ...

    def cancelled(self) -> bool: ...

    def cancel(self) -> Any: ...

    def result(self) -> Any: ...

    def add_done_callback(self, callback: Callable[[ValidationFuture], None]) -> None: ...


class TargetValidationClient(Protocol):
    """Request target/trajectory approval without dispatching a motion command.

    Requests return a future, request ID and profile ID. Readiness and profile
    fields let the caller reject replies from an unavailable or changed controller.
    The attaching recovery/session owner manages the client's lifetime.
    """

    safety_ready: bool
    control_ready: bool
    detail: str
    profile: Any

    def validate_target(self, target: np.ndarray) -> tuple[ValidationFuture, str, str]: ...

    def validate_trajectory(self, plan, *, max_velocity, max_acceleration, max_lead): ...


class TrajectoryExecutor(Protocol):
    """Execute approved timed trajectories through an optional backend service.

    ``check_trajectory_publication`` must validate without publishing a target;
    the robot checks every group before calling any ``write_trajectory`` method.
    A later write can still fail after another group's publication succeeded.
    """

    def enable_trajectory_mode(self) -> None: ...

    def trajectory_state(self) -> dict: ...

    def check_trajectory_publication(self, plan) -> None: ...

    def write_trajectory(self, plan) -> None: ...


class NativeServoController(Protocol):
    """Manage a native controller session and report its accepted action snapshot.

    The native controller owns joint dispatch. Python configures the session and
    sends enable/heartbeat signals instead of issuing joint-position targets.
    """

    def configure_servo(self, teleop, session_id) -> None: ...

    def heartbeat(self, *, enabled, fine=False) -> None: ...

    def accepted_snapshot(self) -> tuple[dict, dict]: ...
