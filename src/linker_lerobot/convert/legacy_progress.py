# MCAP conversion implementation maintained in this repository.
# See provenance/first-party.md for the project provenance statement.
# Copyright 2026 Linker Bot contributors. SPDX-License-Identifier: Apache-2.0
"""Progress reporting shared by long legacy MCAP conversion operations."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

_BAG_MESSAGE_LOG_INTERVAL = max(1, int(os.environ.get("LINKERBOT_BAG_PROGRESS_MESSAGES", "100000")))


_BAG_PROGRESS_TIME_SEC = float(os.environ.get("LINKERBOT_BAG_PROGRESS_SECONDS", "15"))


_FFMPEG_PACKET_LOG_INTERVAL = max(1, int(os.environ.get("LINKERBOT_FFMPEG_PROGRESS_PACKETS", "5000")))


_FRAME_LOG_INTERVAL = max(1, int(os.environ.get("LINKERBOT_FRAME_PROGRESS", "100")))


def _maybe_tqdm(iterable: Iterable[Any], *, total: int | None, desc: str, unit: str = "it"):
    """Use tqdm when installed; otherwise return iterable unchanged (phase logs still apply)."""
    try:
        from tqdm import tqdm  # type: ignore[import-not-found]
    except ImportError:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit=unit, mininterval=0.3, smoothing=0.05)
