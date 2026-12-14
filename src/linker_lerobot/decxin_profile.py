# Copyright 2026 Linker Bot contributors.
# SPDX-License-Identifier: Apache-2.0
"""DECXIN site bindings shared by the standard-library preflight and ROS launcher."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path


def bind_profile(site: dict) -> dict:
    """Merge explicit site identities with native30 geometry, checking legacy full profiles."""
    if not isinstance(site, dict) or not isinstance(site.get("cameras"), list):
        raise ValueError("Expected a DECXIN profile with a cameras list")
    native = json.loads(files("linker_lerobot").joinpath("cameras", "decxin_native30.json").read_text())
    geometry = {item["role"]: item for item in native.pop("cameras")}
    if any(site.get(key, value) != value for key, value in native.items()):
        raise ValueError("The native30 acceptance profile requires 30 fps, JPEG95 and turbo decoding")
    cameras = site["cameras"]
    roles = [c.get("role") if isinstance(c, dict) else None for c in cameras]
    if (
        not roles
        or any(role not in ("head", "left", "right") for role in roles)
        or len(set(roles)) != len(roles)
    ):
        raise ValueError("Select one to three distinct camera roles: head, left, right")
    bound = []
    for camera in cameras:
        role = camera["role"]
        defaults = geometry[role]
        if any(camera.get(key, value) != value for key, value in defaults.items()):
            raise ValueError(f"{role}: geometry differs from the validated native30 profile")
        serial, device = camera.get("serial"), camera.get("device")
        if not isinstance(serial, str) or not isinstance(device, str):
            raise ValueError(f"{role}: provide serial and device in the site camera profile")
        prefix = "C0.00." if role == "head" else "60.00."
        if not serial.startswith(prefix) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*", serial[len(prefix) :]
        ):
            raise ValueError(f"{role}: serial family must match the camera geometry")
        path = Path(device)
        if (
            path.parent != Path("/dev/v4l/by-id")
            or not path.name.endswith((f"_{serial}-video-index0", f"-{serial}-video-index0"))
            or "\x00" in device
        ):
            raise ValueError(f"{role}: use the matching serial /dev/v4l/by-id/...-video-index0 path")
        bound.append({**defaults, "serial": serial, "device": device})
    if any(len({c[key] for c in bound}) != len(bound) for key in ("serial", "device")):
        raise ValueError("Camera serials and devices must be distinct")
    return {**native, "cameras": bound}


def load_profile(path: Path | None = None) -> dict:
    if path is None:
        raise ValueError("DECXIN needs a site camera profile: pass --config or use --camera-profile at init")
    return bind_profile(json.loads(path.expanduser().read_text()))


def station_profile_path(station: Path, config: dict) -> Path:
    """Legacy stations may have the standard file without a station.json pointer."""
    name = config.get("camera_profile", "camera_profile.json")
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("camera_profile must be a file inside the station")
    path = station / name
    if not path.resolve().is_relative_to(station.resolve()) or not path.is_file():
        raise ValueError(
            "Missing station camera profile; supply camera_profile.json or reinitialize with --camera-profile"
        )
    return path


def select_views(profile: dict, views: dict) -> dict:
    """Keep the site's role order; a preset can use a subset of the installed cameras."""
    cameras = [c for c in profile["cameras"] if c["role"] + "_left" in views]
    if not cameras or {c["role"] + "_left" for c in cameras} != set(views):
        raise ValueError("DECXIN profile does not contain the requested camera views")
    for name, view in views.items():
        if "topic" in view and view["topic"] != f"/linker_capture/{name}/image_raw/compressed":
            raise ValueError(f"{name}: preset topic differs from the DECXIN camera topic")
    return {**profile, "cameras": cameras}
