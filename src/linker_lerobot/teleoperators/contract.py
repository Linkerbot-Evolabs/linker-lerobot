"""Shared teleoperation contract for arm + hand devices.

Every linker teleoperator (keyboard, gamepad, Pico) emits the same flat float dict so the
processor steps that turn it into joint targets are device-agnostic::

    {side}_ee.delta.{x,y,z}           metres per tick (robot base frame)
    {side}_ee.delta.{roll,pitch,yaw}  base-frame rotation-vector components, radians per tick
    {side}_ee.engaged                this arm's clutch; independent for each side
    {side}_ee.target.*               optional clutch-relative pose target and per-tick slew limits;
                                      used by position-tracking devices, stripped before robot dispatch
    {side}_hand.primitive_id          index into the primitive catalog, emitted as a ONE-TICK PULSE on the
                                      confirming tick (-1 otherwise); a latched id would restart the primitive
                                      every tick
    {side}_hand.progress              0..1 for progress-driven primitives (-1 = untouched)
    {side}_hand.hold_primitive_id     held catalog id; -1 pauses only hold-driven playback.
                                      Releasing then pressing resumes the same unfinished action.
    {side}_hand.gripper               0..1 open->closed, only for simple grippers (SO-101)
    engaged                           1.0 while the operator clutch is held (motion applied)

Episode-level intents are reported separately via ``get_teleop_events()`` (a superset of
lerobot's ``TeleopEvents``): exit_early, rerecord_episode, stop_recording, record_toggle,
record_start, record_success, record_discard, restore_initial_pose, next_subtask,
mark_invalid, home, fine_tune.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SIDES = ("left", "right")
EE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")

EVENT_KEYS = (
    "exit_early",
    "rerecord_episode",
    "stop_recording",
    "record_toggle",
    "record_start",
    "record_success",
    "record_failure",
    "record_discard",
    "rollout_toggle",
    "restore_initial_pose",
    "next_subtask",
    "mark_invalid",
    "home",
    "fine_tune",
)


def validate_sides(
    sides: list[str] | tuple[str, ...],
    *,
    device: str,
    exactly: int | None = None,
    maximum: int = len(SIDES),
) -> None:
    """Validate the execution sides exposed by a teleoperator configuration.

    Keyboard and gamepad devices have one physical input stream, so their configs use
    ``exactly=1``.  Pico carries independent left/right controller state and may use one
    or both sides.
    """

    values = list(sides)
    if not values:
        raise ValueError(f"{device} requires at least one side")
    unknown = sorted(set(values) - set(SIDES))
    if unknown:
        raise ValueError(f"{device} sides must be left/right, got {unknown}")
    if len(values) != len(set(values)):
        raise ValueError(f"{device} sides must be unique, got {values}")
    if exactly is not None and len(values) != exactly:
        raise ValueError(f"{device} supports exactly {exactly} side; got {values}")
    if len(values) > maximum:
        raise ValueError(f"{device} supports at most {maximum} sides; got {values}")


def new_events() -> dict[str, bool]:
    return dict.fromkeys(EVENT_KEYS, False)


def ee_delta_keys(side: str) -> list[str]:
    return [f"{side}_ee.delta.{a}" for a in EE_AXES]


def hand_keys(side: str) -> list[str]:
    return [f"{side}_hand.{key}" for key in ("primitive_id", "progress", "gripper", "hold_primitive_id")]


def pose_target_keys(side: str) -> list[str]:
    return [
        f"{side}_ee.target.{name}"
        for name in ("active", "x", "y", "z", "qx", "qy", "qz", "qw", "step_m", "step_rad")
    ]


def action_keys(sides: list[str] | tuple[str, ...], *, pose_targets: bool = False) -> list[str]:
    keys: list[str] = []
    for s in sides:
        keys += ee_delta_keys(s) + [f"{s}_ee.engaged"] + hand_keys(s)
        if pose_targets:
            keys += pose_target_keys(s)
    keys.append("engaged")
    return keys


def spec_action_features(sides: list[str] | tuple[str, ...], *, pose_targets: bool = False) -> dict:
    """Flat teleop input features; the robot processor emits joint-only dataset actions."""
    keys = action_keys(sides, pose_targets=pose_targets)
    return {"dtype": "float32", "shape": (len(keys),), "names": {k: i for i, k in enumerate(keys)}}


@dataclass
class RelativePoseTarget:
    """Current operator pose relative to clutch, never a queue of clipped increments."""

    position: np.ndarray
    quaternion: np.ndarray
    step_m: float
    step_rad: float

    @classmethod
    def pop_from(cls, action, side):
        keys = pose_target_keys(side)
        values = np.array([float(action.pop(key, 1.0 if key.endswith(".qw") else 0.0)) for key in keys])
        if not np.isfinite(values).all():
            raise ValueError(f"{side}: relative TCP target must be finite")
        if values[0] <= 0.5:
            return None
        if values[-2] < 0 or values[-1] < 0 or np.linalg.norm(values[4:8]) < 1e-12:
            raise ValueError(f"{side}: invalid relative TCP quaternion or slew limits")
        return cls(values[1:4], values[4:8], float(values[8]), float(values[9]))


@dataclass
class TeleopAction:
    """Typed view used inside teleop implementations; ``to_dict`` flattens to the contract."""

    sides: tuple[str, ...] = ("right",)
    ee_delta: dict[str, np.ndarray] = field(default_factory=dict)  # side -> (6,)
    primitive_id: dict[str, int] = field(default_factory=dict)  # side -> id or -1
    hold_primitive_id: dict[str, int] = field(default_factory=dict)  # held id; -1 pauses held playback
    progress: dict[str, float] = field(default_factory=dict)  # side -> 0..1 or -1
    gripper: dict[str, float] = field(default_factory=dict)  # side -> 0..1 or -1
    engaged: bool = False
    engaged_sides: dict[str, bool] = field(default_factory=dict)
    pose_targets: dict[str, RelativePoseTarget] | None = None

    def to_dict(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in self.sides:
            out[f"{s}_ee.engaged"] = float(self.engaged_sides.get(s, self.engaged))
            d = self.ee_delta.get(s, np.zeros(6))
            for i, a in enumerate(EE_AXES):
                out[f"{s}_ee.delta.{a}"] = float(d[i])
            out[f"{s}_hand.primitive_id"] = float(self.primitive_id.get(s, -1))
            out[f"{s}_hand.hold_primitive_id"] = float(self.hold_primitive_id.get(s, -1))
            out[f"{s}_hand.progress"] = float(self.progress.get(s, -1.0))
            out[f"{s}_hand.gripper"] = float(self.gripper.get(s, -1.0))
            if self.pose_targets is not None:
                target = self.pose_targets.get(s)
                values = (
                    [1.0, *target.position, *target.quaternion, target.step_m, target.step_rad]
                    if target is not None
                    else [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
                )
                out.update(
                    {key: float(value) for key, value in zip(pose_target_keys(s), values, strict=True)}
                )
        out["engaged"] = 1.0 if self.engaged else 0.0
        return out


class PrimitiveMenu:
    """Load the shared gesture menu only when a teleoperator needs it.

    Arm-only/core installations can still navigate the built-in placeholder menu;
    custom pose IDs require the optional hand runtime.
    """

    DEFAULT_MENU = (
        "open",
        "init",
        "fist",
        "pinch",
        "point",
        "ok_sign",
        "v_sign",
        "relax_grip",
        "release",
        "grasp_ready",
    )

    def __new__(cls, model: str | None = None, menu: list[str] | None = None):
        try:
            from hand_gesture_primitives.workbench_catalog import PrimitiveMenu as SharedMenu
        except ModuleNotFoundError as exc:
            missing_hand = exc.name == "hand_gesture_primitives" or (
                exc.name is None and str(exc) == "No module named 'hand_gesture_primitives'"
            )
            if not missing_hand:
                raise
            return _CoreMenu(menu)
        return SharedMenu(model, menu)


class _CoreMenu:
    """Built-in navigation for the profile which does not install hand gestures."""

    def __init__(self, menu):
        self.order = list(PrimitiveMenu.DEFAULT_MENU)
        self.menu = [name for name in (menu or self.order) if name in self.order]
        self._cursor = 0

    def configure(self, names, custom_names):
        if custom_names:
            raise RuntimeError("Custom poses require the full hand gesture runtime")
        selected = self.current
        self.menu = list(dict.fromkeys(name for name in names if name in self.order))
        self._cursor = self.menu.index(selected) if selected in self.menu else 0

    def id_of(self, name):
        return self.order.index(name) if name in self.order else -1

    def name_of(self, pid):
        return self.order[pid] if 0 <= pid < len(self.order) else None

    @property
    def current(self):
        return self.menu[self._cursor] if self.menu else None

    def step(self, delta):
        if self.menu:
            self._cursor = (self._cursor + delta) % len(self.menu)
        return self.current

    def select_index(self, idx):
        if 0 <= idx < len(self.menu):
            self._cursor = idx
        return self.current
