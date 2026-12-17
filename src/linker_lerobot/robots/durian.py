"""Geometry of an 82 mm rigid, textured practice fruit for the O6 workcell."""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

RADIUS = 0.041
# Assumed training prop mass. All inertia comes from its central, uniformly dense core.
MASS = 0.200


def add_durian(spec, body, *, radius=RADIUS, mass=MASS):
    scale = radius / RADIUS
    core = 0.0375 * scale
    # A settled orientation puts the loaded core on the tabletop at reset.
    table = spec.geom("workstation/collision/StaticCollision/TabletopAuthority")
    body.pos[2] = table.pos[2] + table.size[2] + core
    body.quat = (0.9766, -0.1855, 0.1028, -0.0354)
    # Triangulate the husk and raise the centre of every triangle into a visible spine.
    count = 96
    index = np.arange(count)
    angle = index * np.pi * (3 - np.sqrt(5))
    z = 1 - 2 * (index + 0.5) / count
    ring = np.sqrt(1 - z**2)
    directions = np.column_stack((ring * np.cos(angle), ring * np.sin(angle), z))
    triangles = ConvexHull(directions).simplices.copy()
    a, b, c = directions[triangles].transpose(1, 0, 2)
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a) < 0
    triangles[inward] = triangles[inward, ::-1]
    tips = directions[triangles].mean(axis=1)
    tips /= np.linalg.norm(tips, axis=1)[:, None]
    vertices = np.vstack((0.037 * scale * directions, radius * tips))
    apex = np.arange(count, count + len(tips))
    faces = np.vstack([np.column_stack((triangles[:, i], triangles[:, (i + 1) % 3], apex)) for i in range(3)])
    mesh = spec.add_mesh(name="durian_husk", uservert=vertices.ravel(), userface=faces.ravel())
    texture = spec.add_texture(
        name="durian_peel",
        type=mujoco.mjtTexture.mjTEXTURE_CUBE,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        mark=mujoco.mjtMark.mjMARK_RANDOM,
        rgb1=(0.73, 0.65, 0.23),
        markrgb=(0.52, 0.45, 0.15),
        random=0.13,
        width=64,
        height=64,
    )
    material = spec.add_material(name="durian_skin", specular=0.12, shininess=0.08, roughness=0.92)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
    body.add_geom(
        name="durian_husk_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=mesh.name,
        material=material.name,
        contype=0,
        conaffinity=0,
        mass=0,
    )
    # Rounded proxies for evenly distributed spines give the fingers physical purchase
    # without requiring 188 separate sharp collision shapes at every physics step.
    contact = {"type": mujoco.mjtGeom.mjGEOM_SPHERE, "group": 3, "condim": 6, "friction": (1.3, 0.005, 0.002)}
    body.add_geom(name="yellow_ball_geom", size=(core, 0, 0), mass=mass, **contact)
    directions = np.array(np.meshgrid(*([[-1, 0, 1]] * 3))).reshape(3, -1).T
    directions = directions[np.any(directions, axis=1)]
    directions = directions / np.linalg.norm(directions, axis=1)[:, None]
    for i, direction in enumerate(directions):
        tip = tips[np.argmax(tips @ direction)]
        body.add_geom(
            name=f"durian_spine_{i}", pos=tip * 0.037 * scale, size=(0.004 * scale, 0, 0), mass=0, **contact
        )
