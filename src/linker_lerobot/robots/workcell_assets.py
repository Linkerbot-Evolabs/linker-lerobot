"""Optional TOML overrides for workcells with the dual-arm O6 joint layout."""

from __future__ import annotations

import math
from pathlib import Path

import tomllib

_GROUPS = {"left_arm": 7, "right_arm": 7, "left_hand": 6, "right_hand": 6}
_ACTUATOR = {"kp", "kv", "damping", "armature", "effort"}
_CAMERA = {"parent", "pos", "xyaxes", "resolution", "focal", "principal"}
_SCENE = {
    "table_height",
    "table_collision",
    "ball_xy",
    "box_xy",
    "ball_radius",
    "ball_mass",
    "ball_friction",
    "ball_grasp_offset",
    "station_durian_release_y",
}


def _table(value, allowed, location):
    if not isinstance(value, dict):
        raise ValueError(f"{location} must be a TOML table")
    if unknown := set(value) - set(allowed):
        raise ValueError(f"Unknown {location} fields: {sorted(unknown)}")
    return value


def _name(value, location):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} requires a non-empty URDF name")
    return value


def _number(value, location, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{location} requires a finite {'positive ' if positive else ''}number")
    return value


def _vector(value, length, location, *, names=False):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{location} requires an array of length {length}")
    return [(_name if names else _number)(entry, location) for entry in value]


def _camera(table, name):
    camera = _table(table, _CAMERA, name)
    if "parent" in camera:
        _name(camera["parent"], f"{name}.parent")
    for key, length in (("pos", 3), ("xyaxes", 6), ("resolution", 2), ("focal", 2), ("principal", 2)):
        if key in camera:
            _vector(camera[key], length, f"{name}.{key}")
    if any(type(n) is not int or n <= 0 for n in camera.get("resolution", ())):
        raise ValueError(f"{name}.resolution requires positive integers")
    if any(n <= 0 for n in camera.get("focal", ())):
        raise ValueError(f"{name}.focal requires positive fx and fy")
    if "xyaxes" in camera:
        x, y = camera["xyaxes"][:3], camera["xyaxes"][3:]
        norm = math.hypot(*x) * math.hypot(*y)
        if not norm or abs(sum(a * b for a, b in zip(x, y, strict=True))) > 1e-3 * norm:
            raise ValueError(f"{name}.xyaxes requires two perpendicular nonzero axes")
    return camera


def _scene(table):
    scene = _table(table, _SCENE, "scene")
    if "table_height" in scene:
        _number(scene["table_height"], "scene.table_height")
    if "table_collision" in scene:
        _name(scene["table_collision"], "scene.table_collision")
    for key in ("ball_mass", "ball_radius"):
        if key in scene:
            _number(scene[key], f"scene.{key}", positive=True)
    for key in ("ball_xy", "box_xy"):
        if key in scene:
            _vector(scene[key], 2, f"scene.{key}")
    if "ball_grasp_offset" in scene:
        _vector(scene["ball_grasp_offset"], 3, "scene.ball_grasp_offset")
    if "station_durian_release_y" in scene:
        _number(scene["station_durian_release_y"], "scene.station_durian_release_y")
    if "ball_friction" in scene:
        values = _vector(scene["ball_friction"], 3, "scene.ball_friction")
        if min(values) < 0:
            raise ValueError("scene.ball_friction requires non-negative coefficients")
    return scene


def _rename(urdf, kind, mapping):
    elements = urdf.findall(kind)
    names = [node.attrib["name"] for node in elements]
    if missing := mapping.keys() - set(names):
        raise ValueError(f"Missing URDF {kind} names: {sorted(missing)}")
    renamed = [mapping.get(name, name) for name in names]
    if len(set(renamed)) != len(renamed):
        raise ValueError(f"Duplicate URDF {kind} names after mapping")
    for node, name in zip(elements, renamed, strict=True):
        node.set("name", name)


class WorkcellAssets:
    """Map physical URDF names to the stable joint and camera contract in memory."""

    def __init__(self, path: str | Path | None, *, joint_names, link_names, camera_names, home):
        raw = {}
        if path is not None:
            with Path(path).expanduser().open("rb") as stream:
                raw = tomllib.load(stream)
        _table(raw, {"joints", "links", "home", "actuators", "cameras", "scene"}, "workcell")
        joints = _table(raw.get("joints", {}), _GROUPS, "joints")
        poses = _table(raw.get("home", {}), _GROUPS, "home")
        actuators = _table(raw.get("actuators", {}), _GROUPS, "actuators")
        self.home = list(home)
        self.actuators = {name: {} for name in joint_names}
        physical = []
        start = 0
        for group, size in _GROUPS.items():
            indices = slice(start, start + size)
            names = joint_names[indices]
            physical.extend(
                _vector(joints[group], size, f"joints.{group}", names=True) if group in joints else names
            )
            if group in poses:
                self.home[indices] = _vector(poses[group], size, f"home.{group}")
            params = _table(actuators.get(group, {}), _ACTUATOR, f"actuators.{group}")
            for key, value in params.items():
                label = f"actuators.{group}.{key}"
                values = (
                    _vector(value, size, label) if isinstance(value, list) else [_number(value, label)] * size
                )
                for name, number in zip(names, values, strict=True):
                    if number < 0 or (number == 0 and key in {"kp", "effort"}):
                        raise ValueError(f"Invalid {label} for {name}")
                    self.actuators[name][key] = number
            start += size
        self.joints = dict(zip(physical, joint_names, strict=True))
        if len(self.joints) != len(joint_names):
            raise ValueError("Each active URDF joint must appear exactly once in [joints]")
        links = _table(raw.get("links", {}), link_names, "links")
        self.links = {_name(value, f"links.{key}"): link_names[key] for key, value in links.items()}
        if len(self.links) != len(links):
            raise ValueError("Duplicate URDF link in [links]")
        cameras = _table(raw.get("cameras", {}), camera_names, "cameras")
        self.cameras = {name: _camera(table, f"cameras.{name}") for name, table in cameras.items()}
        self.scene = _scene(raw.get("scene", {}))

    def apply(self, urdf):
        # Some O6 exports namespace every link by side. Keep scoring, contact
        # parameters and finger lookup independent of the exporter convention.
        for node in urdf.findall("link"):
            name = node.attrib["name"]
            for side in ("left", "right"):
                prefix = f"hand_{side}_"
                if name.startswith(f"{prefix}{side[0]}h_"):
                    link = name.removeprefix(prefix)
                    if link == f"{side[0]}h_hand_base_link":
                        link = f"o6_{side}_hand_base_link"
                    self.links.setdefault(name, link)
        _rename(urdf, "joint", self.joints)
        _rename(urdf, "link", self.links)
        for joint in urdf.findall("joint"):
            for tag in ("parent", "child"):
                link = joint.find(tag)
                name = link.attrib["link"]
                link.set("link", self.links.get(name, name))
            mimic = joint.find("mimic")
            if mimic is not None:
                parent = mimic.attrib["joint"]
                mimic.set("joint", self.joints.get(parent, parent))
        if "table_collision" in self.scene:
            name = self.scene["table_collision"]
            table = urdf.find("link[@name='workstation']")
            collisions = table.findall("collision") if table is not None else []
            collision = next((geom for geom in collisions if geom.get("name") == name), None)
            if collision is None:
                raise ValueError(f"Unknown scene.table_collision on workstation: {name}")
            collision.set("name", "StaticCollision/TabletopAuthority")

    def camera(self, name, defaults):
        parent, pos, axes, resolution, focal, principal = defaults
        camera = self.cameras.get(name, {})
        if "parent" in camera:
            parent = self.links.get(camera["parent"], camera["parent"])
        return (
            parent,
            camera.get("pos", pos),
            camera.get("xyaxes", axes),
            camera.get("resolution", resolution),
            camera.get("focal", (focal, focal)),
            camera.get("principal", principal),
        )
