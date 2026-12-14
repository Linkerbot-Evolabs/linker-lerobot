"""Linker ETG data glove → O6 retargeting, used only by the custom-primitive editor.

Deliberately not a teleoperator: it does not appear in the teleop registry, is not
part of ``POST /api/session/start``, and is loaded lazily so that data collection
never depends on a glove being attached.
"""

from __future__ import annotations

from linker_lerobot.glove.paths import SIDES, GloveUnavailable
from linker_lerobot.glove.retarget import GloveRetargeter, Retargeted
from linker_lerobot.glove.service import GloveService

__all__ = [
    "GloveRetargeter",
    "GloveService",
    "GloveUnavailable",
    "Retargeted",
    "SIDES",
]
