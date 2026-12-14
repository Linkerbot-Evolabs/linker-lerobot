"""Versioned recording protocol shared by direct and MCAP data paths.

The protocol deliberately keeps acquisition facts separate from training policy.  A frame can
therefore be useful for VLA even when its reward is unknown, while the RL reader can reject it
without silently treating missing values as zeros.
"""

from __future__ import annotations

from typing import Any

PROTOCOL_VERSION = "linker-data-v2"
SUPPORTED_PROTOCOL_VERSIONS = {"linker-data-v1", PROTOCOL_VERSION}
OUTCOMES = ("success", "failure", "aborted", "unknown")
ACTION_SOURCES = ("demo", "human", "policy", "home", "hold", "safety", "unknown", "mixed")

# All values are scalar ``(1,)`` features so they survive LeRobot v3/v2.1 materialisation.
# Rich strings and nested provenance remain in ``meta/linker`` and the episode sidecar.
FRAME_FEATURES: dict[str, dict[str, Any]] = {
    "linker.step_id": {"dtype": "int64", "shape": (1,), "names": None},
    "linker.next_step_id": {"dtype": "int64", "shape": (1,), "names": None},
    "linker.source_stamp_ns": {"dtype": "int64", "shape": (1,), "names": None},
    "linker.receive_time_ns": {"dtype": "int64", "shape": (1,), "names": None},
    "linker.dt_s": {"dtype": "float32", "shape": (1,), "names": None},
    "linker.observation_valid": {"dtype": "float32", "shape": (1,), "names": None},
    "linker.action_valid": {"dtype": "float32", "shape": (1,), "names": None},
    "linker.engaged": {"dtype": "float32", "shape": (1,), "names": None},
    "linker.is_intervention": {"dtype": "float32", "shape": (1,), "names": None},
    "linker.reward": {"dtype": "float32", "shape": (1,), "names": None},
    "linker.reward_valid": {"dtype": "float32", "shape": (1,), "names": None},
    "linker.terminated": {"dtype": "float32", "shape": (1,), "names": None},
    "linker.truncated": {"dtype": "float32", "shape": (1,), "names": None},
}


def sparse_reward(
    outcome: str,
    *,
    step_is_success: bool = False,
    valid: bool = True,
) -> tuple[float, bool]:
    """Return the first-version sparse reward and whether it is trainable."""
    if not valid or outcome == "unknown":
        return 0.0, False
    if outcome == "success" and step_is_success:
        return 1.0, True
    if outcome in {"success", "failure", "aborted"}:
        return 0.0, True
    raise ValueError(f"unknown episode outcome: {outcome!r}")


def validate_transition(*, terminated: bool, truncated: bool, next_step_id: int | None) -> None:
    """Validate the terminal semantics required by the RL reader."""
    if terminated and truncated:
        raise ValueError("a transition cannot be both terminated and truncated")
    if next_step_id is None:
        raise ValueError("transition requires a next observation reference, including terminal transitions")
