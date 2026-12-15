"""MuJoCo scenes for dual seven-axis arms with O6 hands."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from copy import deepcopy
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING

from .workcell_assets import WorkcellAssets

if TYPE_CHECKING:
    import mujoco


# Built-in URDF names, ordered as left arm, right arm, left hand and right hand.
ARM_PREFIXES = ("arm_left_AR5_5_08L_W4C4A6", "arm_right_AR5_5_08R_W4C4A6")
_HAND_CHANNELS = (
    "thumb_cmc_pitch",
    "thumb_cmc_yaw",
    "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_pitch",
    "pinky_mcp_pitch",
)
JOINT_NAMES = tuple(f"{prefix}_joint_{i}" for prefix in ARM_PREFIXES for i in range(1, 8)) + tuple(
    f"hand_{side}_{side[0]}h_{channel}" for side in ("left", "right") for channel in _HAND_CHANNELS
)
BOX_SCENES = ("ball_in_box", "durian_in_box")
SCENES = ("push_ball", *BOX_SCENES)
CAMERA_NAMES = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
_LINKS = {
    "work_base": "work_base",
    "workstation": "workstation",
    **{
        f"{side}_{link}": f"{prefix}_{link}"
        for side, prefix in zip(("left", "right"), ARM_PREFIXES, strict=True)
        for link in ("base", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "tcp")
    },
}

# Default reset pose in radians.
_HOME = (
    -0.012950343,
    0.742218718,
    0.146764737,
    1.383731938,
    -1.491889991,
    0.206053571,
    -0.130899694,
    0.012950343,
    0.742218718,
    -0.146764737,
    1.383731938,
    1.491889991,
    0.206053571,
    0.130899694,
) + (0.0,) * 12
_ARM_DAMPING = (14.22378, 13.710972, 3.791042, 0.333154, 4.136716, 4.748679, 3.667978)

# Rectified left eye, OpenCV X and negated Y columns for MuJoCo's -Z camera.
_CAMERAS = (
    (
        "work_base",
        (0.088332843, -0.010459033, 0.237876961),
        (-0.005388727, -0.999819186, 0.018236137, 0.782181496, 0.007147619, 0.623009646),
        (2592, 1600),
        1777.817011,
        (1296.586441, 785.179482),
    ),
    (
        ARM_PREFIXES[0] + "_link7",
        (0.111597048, -0.028125030, 0.112320149),
        (0.041508320, 0.857917142, -0.512108618, 0.969939189, 0.088406130, 0.226720809),
        (1920, 1200),
        593.984004,
        (1012.970490, 599.111420),
    ),
    (
        ARM_PREFIXES[1] + "_link7",
        (0.101196682, -0.021423101, 0.079296527),
        (0.048806751, 0.855699636, 0.515166025, 0.899297402, -0.262076548, 0.350114360),
        (1920, 1200),
        601.539302,
        (995.733490, 631.368286),
    ),
)


def _assets(path: str | Path | None):
    return WorkcellAssets(
        path, joint_names=JOINT_NAMES, link_names=_LINKS, camera_names=CAMERA_NAMES, home=_HOME
    )


def actuator_limits_from_urdf(
    urdf: ET.Element, *, workcell: str | Path | None = None
) -> dict[str, tuple[float, float]]:
    """Read active joint limits, including the physical stops of URDF mimic joints."""
    if workcell is not None:
        urdf = deepcopy(urdf)
        _assets(workcell).apply(urdf)
    limits = {}
    for joint in urdf.findall("joint[@type='revolute']"):
        name = joint.attrib["name"]
        limit = joint.find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            raise ValueError(f"Missing URDF joint limits for {name}")
        limits[name] = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
    for joint in urdf.findall("joint[mimic]"):
        name = joint.attrib["name"]
        mimic = joint.find("mimic").attrib
        parent = mimic["joint"]
        ratio, offset = float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0))
        if name not in limits or parent not in limits:
            raise ValueError(f"Missing URDF mimic limits for {name} or {parent}")
        if not ratio or not isfinite(ratio) or not isfinite(offset):
            raise ValueError(f"Invalid URDF mimic joint {name}")
        # Constrain parent commands so the passive fingertip also stays inside its physical stops.
        passive_bounds = sorted((value - offset) / ratio for value in limits[name])
        limits[parent] = (
            max(limits[parent][0], passive_bounds[0]),
            min(limits[parent][1], passive_bounds[1]),
        )
    if missing := set(JOINT_NAMES) - limits.keys():
        raise ValueError(f"Expected revolute joints with limits: {sorted(missing)}")
    return {name: limits[name] for name in JOINT_NAMES}


def _mesh_aliases(urdf):
    """Disambiguate files with the same stem before MuJoCo deduplicates URDF meshes."""
    meshes = urdf.findall(".//mesh[@filename]")
    reserved = {Path(mesh.attrib["filename"]).stem for mesh in meshes}
    names = {}
    aliases = {}
    for mesh in meshes:
        path = Path(mesh.attrib["filename"])
        if names.setdefault(path.stem, path) == path:
            continue
        if path not in aliases:
            name = f"mesh_{len(aliases)}_{path.stem}"
            while name in reserved:
                name = "_" + name
            aliases[path] = name
        mesh.set("filename", str(path.with_stem(aliases[path])))
    return {name: str(path) for path, name in aliases.items()}


def _workstation_offset(spec, table):
    """Resolve a fixed workstation nested under one or more translated mounts."""
    body = table.parent
    offset = body.pos.copy()
    while body is not spec.worldbody:
        if body.joints or any(abs(q) > 1e-8 for q in body.quat[1:]):
            raise ValueError("Expected fixed, unrotated workstation mounts")
        body = body.parent
        offset += body.pos
    return offset


def load_model(
    urdf_path: str | Path,
    *,
    width: int = 640,
    height: int = 480,
    scene: str = "push_ball",
    workcell: str | Path | None = None,
) -> mujoco.MjModel:
    """Compile the exported URDF and its adjacent mesh directory without modifying them."""
    import mujoco

    path = Path(urdf_path).expanduser().resolve()
    assets = _assets(workcell)
    urdf = ET.parse(path).getroot()
    assets.apply(urdf)
    ET.SubElement(
        ET.SubElement(urdf, "mujoco"),
        "compiler",
        discardvisual="false",
        fusestatic="false",
        strippath="false",
        meshdir=str(path.parent),
    )
    for link in urdf.findall("link"):
        # URDF allows identical names in multiple links and across visual/collision elements.
        for i, geom in enumerate((*link.findall("visual"), *link.findall("collision"))):
            geom.set("name", f"{link.attrib['name']}/{geom.tag}/{geom.get('name', str(i))}")

    mesh_files = _mesh_aliases(urdf)
    spec = mujoco.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"))
    for mesh in spec.meshes:
        if mesh.name in mesh_files:
            mesh.file = mesh_files[mesh.name]
    spec.option.timestep = 0.001
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.visual.global_.offwidth = width
    spec.visual.global_.offheight = height
    spec.visual.map.znear = 0.002
    for role in ("left_tcp", "right_tcp"):
        if spec.body(_LINKS[role]) is None:
            raise ValueError(f"Missing URDF link for links.{role}")

    limits = actuator_limits_from_urdf(urdf)
    for joint in urdf.findall("joint[mimic]"):
        name = joint.attrib["name"]
        mimic = joint.find("mimic").attrib
        parent = mimic["joint"]
        ratio, offset = float(mimic.get("multiplier", 1)), float(mimic.get("offset", 0))
        eq = spec.add_equality(
            name=f"{name}_mimic",
            type=mujoco.mjtEq.mjEQ_JOINT,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            name1=name,
            name2=parent,
        )
        eq.data[:5] = (offset, ratio, 0, 0, 0)
        spec.joint(name).damping[0] = 0.01
        spec.joint(name).armature = 0.00001

    # Overlapping shoulder housings and wrist meshes are excluded in the source MJCF.
    for prefix in ARM_PREFIXES:
        for first, second in (("base", "link1"), ("link5", "link7")):
            a, b = f"{prefix}_{first}", f"{prefix}_{second}"
            if spec.body(a) is not None and spec.body(b) is not None:
                spec.add_exclude(bodyname1=a, bodyname2=b)

    pick_place = scene in BOX_SCENES
    spec.add_numeric(name="workcell_home", data=assets.home)
    for index, name in enumerate(JOINT_NAMES):
        low, high = limits[name]
        if not isfinite(low) or not isfinite(high) or not low < high or not low <= assets.home[index] <= high:
            raise ValueError(f"Invalid home or limits for {name}, expected [{low:g}, {high:g}] rad")
        joint = spec.joint(name)
        settings = assets.actuators[name]
        arm = index < 14
        dexterous_grasp = pick_place and name.startswith("hand_right_")
        damping = _ARM_DAMPING[index % 7] if arm else (0.045 if dexterous_grasp else 4.0)
        joint.damping[0] = settings.get("damping", damping)
        joint.armature = settings.get("armature", 0.01 if arm else 0.001)
        effort = float(urdf.find(f"joint[@name='{name}']/limit").get("effort", 0))
        effort = settings.get("effort", 0.9 if dexterous_grasp else effort)
        if not isfinite(effort) or effort <= 0:
            raise ValueError(f"Missing or invalid actuator effort for {name}")
        servo = spec.add_actuator(
            name=name,
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=limits[name],
            forcelimited=True,
            forcerange=(-effort, effort),
        )
        kp, kv = (8, 0.15) if dexterous_grasp else (1000 if arm else 200, 4)
        servo.set_to_position(kp=settings.get("kp", kp), kv=settings.get("kv", kv))

    for name, defaults in zip(CAMERA_NAMES, _CAMERAS, strict=True):
        parent, pos, axes, resolution, focal, principal = assets.camera(name, defaults)
        if spec.body(parent) is None:
            raise ValueError(f"Unknown cameras.{name}.parent: {parent}")
        w, h = resolution
        spec.body(parent).add_camera(
            name=name,
            pos=pos,
            xyaxes=axes,
            resolution=resolution,
            sensor_size=(w * 1e-5, h * 1e-5),
            focal_pixel=focal,
            principal_pixel=((w - 1) / 2 - principal[0], (h - 1) / 2 - principal[1]),
        )
    spec.worldbody.add_light(pos=(0.4, 0.5, 2.8), dir=(0, 0, -1), castshadow=False)
    spec.worldbody.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(3, 3, 0.1), rgba=(0.32, 0.34, 0.36, 1)
    )
    props = assets.scene
    if scene == "durian_in_box":
        spec.add_numeric(name="station_durian_release_y", data=[props.get("station_durian_release_y", -0.030)])
    if scene == "ball_in_box" and "ball_grasp_offset" in props:
        spec.add_numeric(name="ball_grasp_offset", data=props["ball_grasp_offset"])
    table = spec.geom("workstation/collision/StaticCollision/TabletopAuthority")
    if table is None or table.type != mujoco.mjtGeom.mjGEOM_BOX:
        raise ValueError("Expected a tabletop box, check links.workstation and scene.table_collision")
    mount = _workstation_offset(spec, table)
    table_height = mount[2] + table.pos[2] + table.size[2]
    if "table_height" in props:
        # Keep the workstation visual meshes and all supports aligned with its collision box.
        offset = props["table_height"] - table_height
        for geom in table.parent.geoms:
            geom.pos[2] += offset
        table_height = props["table_height"]
    radius = props.get("ball_radius", 0.030 if pick_place else 0.025)
    mass = props.get("ball_mass", 0.200 if pick_place else 0.045)
    ball_xy = props.get("ball_xy", (0.57, 0.49) if pick_place else (0.59, 0.58))
    spawn_height = table_height + 0.001807822237
    ball = spec.worldbody.add_body(name="yellow_ball", pos=(*ball_xy, spawn_height + radius))
    ball.add_freejoint(name="yellow_ball_free")
    if scene == "durian_in_box":
        from .durian import RADIUS, add_durian

        add_durian(spec, ball, radius=props.get("ball_radius", RADIUS), mass=mass)
        # add_durian places the core relative to the local tabletop. The free body lives in world.
        ball.pos[2] += mount[2]
    else:
        ball.add_geom(
            name="yellow_ball_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(radius, 0, 0),
            mass=mass,
            rgba=(1, 0.75, 0.025, 1),
        )
    if "ball_friction" in props:
        for geom in ball.geoms:
            if geom.contype:
                geom.friction = props["ball_friction"]
                geom.condim = 6

    if pick_place:
        from linker_lerobot.sim_workbench.ball_task import add_target_box

        for geom in spec.geoms:
            if geom.name.startswith("rh_") and "/collision/" in geom.name:
                geom.condim = 4
                geom.friction = (1.4, 0.004, 0.0001)
        add_target_box(spec)
        if "box_xy" in props:
            spec.body("target_box").pos[:2] = props["box_xy"] - mount[:2]
    elif scene != "push_ball":
        raise ValueError(f"Unknown MuJoCo scene: {scene!r}")
    return spec.compile()


def reset_scene(
    model: mujoco.MjModel, data: mujoco.MjData, *, joint_positions: dict[str, float] | None = None
) -> None:
    """Reset the workcell with optional absolute radians keyed by active URDF joint name."""
    import mujoco

    targets = list(model.numeric("workcell_home").data)
    if joint_positions is not None:
        for name, value in joint_positions.items():
            actuator = model.actuator(name).id
            low, high = map(float, model.actuator_ctrlrange[actuator])
            if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
                raise ValueError(f"Initial position for {name} must be finite and in [{low:g}, {high:g}] rad")
            targets[actuator] = float(value)

    mujoco.mj_resetData(model, data)
    data.ctrl[:] = targets
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = targets
    # The ten URDF mimic links have linear equality constraints. Place their
    # fingertips at the prescribed angles before rendering the first observation.
    for i in range(model.neq):
        if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT:
            child = model.jnt_qposadr[model.eq_obj1id[i]]
            parent = model.jnt_qposadr[model.eq_obj2id[i]]
            offset, ratio = model.eq_data[i, :2]
            data.qpos[child] = model.qpos0[child] + offset + ratio * (data.qpos[parent] - model.qpos0[parent])
    mujoco.mj_forward(model, data)
