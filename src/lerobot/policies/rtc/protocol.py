"""Versioned RTC metadata for the existing loopback/pickle inference protocol.

This module intentionally has no torch or hardware dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from lerobot.rtc_protocol_version import RTC_PROTOCOL_VERSION


@dataclass(frozen=True)
class RTCOptions:
    horizon: int = 20
    guidance_weight: float = 1.0
    prefix_schedule: str = "EXP"
    version: int = RTC_PROTOCOL_VERSION
    mode: str = "guided"

    def validate(self, chunk_steps):
        if self.version != RTC_PROTOCOL_VERSION:
            raise ValueError("Unsupported RTC protocol version")
        if self.mode not in {"guided", "trained"}:
            raise ValueError("RTC mode must be guided or trained")
        if type(self.horizon) is not int or not 2 <= self.horizon <= chunk_steps:
            raise ValueError("RTC horizon must be between 2 and chunk_steps")
        if (
            type(self.guidance_weight) not in (int, float)
            or not math.isfinite(self.guidance_weight)
            or self.guidance_weight <= 0
        ):
            raise ValueError("RTC guidance weight must be finite and positive")
        if self.prefix_schedule not in {"EXP", "LINEAR", "ONES", "ZEROS"}:
            raise ValueError("Unknown RTC prefix schedule")


@dataclass(frozen=True)
class RTCRequest:
    client_epoch: str
    session_id: str
    generation: int
    continuity_epoch: int
    observation_id: int
    observed_ns: int
    valid_until_ns: int
    delay_steps: int
    parent_id: str | None = None
    # v2: floor of the observation-clock offset, not the last dispatch index.
    parent_start: int = 0
    reason: str = "bootstrap"
    version: int = RTC_PROTOCOL_VERSION

    @property
    def block_id(self):
        return f"{self.session_id}:{self.generation}:{self.observation_id}"

    def validate(self, client_epoch):
        if self.version != RTC_PROTOCOL_VERSION or self.client_epoch != client_epoch:
            raise ValueError("RTC protocol/session mismatch")
        if not isinstance(self.session_id, str) or not self.session_id or len(self.session_id) > 128:
            raise ValueError("Invalid RTC session identity")
        for name in (
            "generation",
            "continuity_epoch",
            "observation_id",
            "observed_ns",
            "valid_until_ns",
            "delay_steps",
            "parent_start",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"Invalid RTC {name}")
        if self.valid_until_ns <= self.observed_ns:
            raise ValueError("RTC observation deadline is invalid")
        if self.parent_id is not None and (
            not isinstance(self.parent_id, str)
            or not self.parent_id.startswith(f"{self.session_id}:{self.generation}:")
        ):
            raise ValueError("RTC parent belongs to another session/generation")
        if not isinstance(self.reason, str) or len(self.reason) > 128:
            raise ValueError("Invalid RTC fallback reason")


@dataclass(frozen=True)
class RTCResult:
    request: RTCRequest
    applied: bool
    reason: str
    horizon: int
    version: int = RTC_PROTOCOL_VERSION
    mode: str = "guided"

    def validate(self, request, chunk_steps, *, mode=None):
        if self.version != RTC_PROTOCOL_VERSION or self.request != request:
            raise ValueError("RTC response identity or protocol mismatch")
        if self.mode not in {"guided", "trained"} or mode is not None and self.mode != mode:
            raise ValueError("RTC sampling mode mismatch")
        if type(self.applied) is not bool or type(self.horizon) is not int:
            raise ValueError("Invalid RTC response types")
        if not isinstance(self.reason, str) or not self.reason or len(self.reason) > 128:
            raise ValueError("Invalid RTC response reason")
        if self.applied:
            if request.parent_id is None or not request.delay_steps + 2 <= self.horizon <= chunk_steps:
                raise ValueError("Invalid RTC guided horizon")
            if self.reason != self.mode:
                raise ValueError("Invalid RTC guided reason")
        elif self.horizon != 0 or self.reason in {"guided", "trained"}:
            raise ValueError("Invalid RTC bootstrap metadata")
