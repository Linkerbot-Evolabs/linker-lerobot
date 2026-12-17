"""WebXR viewer-space poses and asymmetric projection matrices for MuJoCo's eye cameras."""

import numpy as np


def _matrix(view, key):
    try:
        values = np.asarray(view[key], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid XR {key}") from exc
    if values.shape != (16,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid XR {key}")
    return values.reshape(4, 4, order="F")


def set_eye_camera(camera, view, anchor, basis):
    transform = _matrix(view, "transformMatrix")
    projection = _matrix(view, "projectionMatrix")
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or np.linalg.det(rotation) < 0
        or np.max(np.abs(transform[:3, 3])) > 1000
    ):
        raise ValueError("Invalid XR eye pose")
    sx, sy, zz = projection.diagonal()[:3]
    depth = projection[2, 3]
    if (
        not np.allclose(projection[3], [0, 0, -1, 0], atol=1e-5)
        or not (0.01 <= sx <= 100 and 0.01 <= sy <= 100 and zz <= -1 and depth < 0)
        or np.max(np.abs(projection[:2, 2])) > 2
    ):
        raise ValueError("Invalid XR perspective projection")
    near = depth / (zz - 1)
    # WebXR permits an infinite far plane. OpenGL's glFrustum needs a finite distance.
    far = depth / (zz + 1) if zz < -1 else 10000.0
    if not 0 < near < far <= np.finfo(np.float32).max:
        raise ValueError("Invalid XR depth range")
    camera.pos[:] = anchor + basis @ transform[:3, 3]
    camera.forward[:] = -(basis @ rotation[:, 2])
    camera.up[:] = basis @ rotation[:, 1]
    camera.orthographic = 0
    camera.frustum_near = near
    camera.frustum_far = far
    # MuJoCo's frustum_width is a half-width when supplied to the OpenGL renderer.
    camera.frustum_width = near / sx
    camera.frustum_center = near * projection[0, 2] / sx
    camera.frustum_bottom = near * (projection[1, 2] - 1) / sy
    camera.frustum_top = near * (projection[1, 2] + 1) / sy
