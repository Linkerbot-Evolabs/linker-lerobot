"""LeRobot joint-table binding for the upstream workbench pose service."""

from functools import lru_cache

# API schemas remain importable for the arm-only profile, which does not install
# the optional hand package. Full-profile execution always uses the upstream types.
try:
    from hand_gesture_primitives.workbench_core import PoseDraft, PoseFrame, PrimitiveRejectedError
except ModuleNotFoundError as exc:
    if exc.name != "hand_gesture_primitives" and not (
        exc.name is None and str(exc) == "No module named 'hand_gesture_primitives'"
    ):
        raise
    from linker_lerobot.hands._optional_schema import PoseDraft, PoseFrame, PrimitiveRejectedError

from linker_lerobot.robots.hand import joint_tables

__all__ = [
    "PoseDraft",
    "PoseFrame",
    "PrimitiveRejectedError",
    "adapter",
    "converter",
    "delete",
    "draft_entry",
    "entries",
    "entry_draft",
    "joints",
    "load_library",
    "menu_preferences",
    "save",
    "service",
    "snapshot",
    "validate_bucket",
    "validate_q",
]


def validate_bucket(model, side):
    from linker_lerobot.robots.config import HAND_MODELS

    if model not in HAND_MODELS or side not in {"left", "right"}:
        raise ValueError("未知手型或侧别")


@lru_cache(maxsize=32)
def adapter(model, side):
    from hand_gesture_primitives.workbench_core import JointAdapter

    validate_bucket(model, side)
    model = joint_tables.canonical_model(model)
    lo, hi = joint_tables.limits(model, side)
    return JointAdapter(
        model,
        side,
        joint_tables.joint_names(model, side),
        lo,
        hi,
        joint_tables.radian_converter(model, side),
        hardware_to_controller=lambda values: joint_tables.sdk_to_radians(model, values, side),
    )


@lru_cache(maxsize=32)
def service(model, side):
    from hand_gesture_primitives.workbench_core import WorkbenchService

    return WorkbenchService(adapter(model, side))


def converter(model, side):
    return adapter(model, side).converter


def joints(model):
    return adapter(model, "right").joints()


def validate_q(model, q):
    return adapter(model, "right").validate_q(q)


def draft_entry(model, side, draft):
    return service(model, side).draft_entry(draft)


def entry_draft(model, side, entry):
    return service(model, side).entry_draft(entry)


def entries(model, side):
    return service(model, side).entries()


def save(model, side, draft):
    return service(model, side).save(draft)


def delete(model, side, name, revision):
    return service(model, side).delete(name, revision)


def menu_preferences(model, side, names=None):
    return service(model, side).menu_preferences(names)


def load_library(model, side):
    return service(model, side).load_library()


def snapshot(entry):
    from hand_gesture_primitives.workbench_core import snapshot as upstream_snapshot

    return upstream_snapshot(entry)
