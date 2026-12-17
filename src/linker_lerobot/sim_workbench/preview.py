"""On-demand native camera views on an EGL context independent of the capture thread."""

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

XR_EYE_SIZES = (640, 1024, 1280, 1536, 2048)

PREVIEW_SIZES = {
    "224x224": (224, 224),
    "640x480": (640, 480),
    "960x600": (960, 600),
    "1280x720": (1280, 720),
    "1920x1080": (1920, 1080),
}


def jpeg(pixels, quality=85):
    with io.BytesIO() as output:
        Image.fromarray(pixels).save(output, "JPEG", quality=quality)
        return output.getvalue()


class CameraPreview:
    def __init__(self, model):
        self.model = model
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-preview")
        self.gl = None
        self.context = None

    def _initialize(self):
        import mujoco

        max_w = max(w for w, _ in PREVIEW_SIZES.values())
        max_h = max(h for _, h in PREVIEW_SIZES.values())
        self.gl = mujoco.GLContext(max_w, max_h)
        try:
            self.gl.make_current()
            self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
            self.data = mujoco.MjData(self.model)
            self.scene = mujoco.MjvScene(self.model, maxgeom=self.model.ngeom + 100)
            self.options = mujoco.MjvOption()
            self.camera = mujoco.MjvCamera()
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        except Exception:
            self._release()
            raise

    def _prepare(self, qpos, sim_time, width, height):
        import mujoco

        if self.context is None:
            self._initialize()
        self.data.qpos[:] = qpos
        self.data.time = sim_time
        mujoco.mj_forward(self.model, self.data)
        if width > self.context.offWidth or height > self.context.offHeight:
            mujoco.mjr_resizeOffscreen(
                max(width, self.context.offWidth), max(height, self.context.offHeight), self.context
            )

    def _update_scene(self, camera):
        import mujoco

        self.camera.fixedcamid = self.model.camera(camera).id
        mujoco.mjv_updateScene(
            self.model, self.data, self.options, None, self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene
        )

    def _pixels(self, width, height):
        import mujoco

        viewport = mujoco.MjrRect(0, 0, width, height)
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        mujoco.mjr_render(viewport, self.scene, self.context)
        mujoco.mjr_readPixels(pixels, None, viewport, self.context)
        return np.ascontiguousarray(pixels[::-1])

    def render_views(self, views, qpos, sim_time):
        """Render cameras at their requested native viewport sizes from one frozen state."""
        self._prepare(qpos, sim_time, max(w for w, _ in views.values()), max(h for _, h in views.values()))
        images = {}
        for camera, (width, height) in views.items():
            self._update_scene(camera)
            images[camera] = self._pixels(width, height)
        return images

    def render_xr(self, views, width, height, qpos, sim_time):
        """Draw the two headset eyes side by side from a single physics snapshot."""
        import mujoco

        from .xr_camera import set_eye_camera

        limit = max(XR_EYE_SIZES)
        if len(views) != 2 or not (1 <= width <= limit and 1 <= height <= limit):
            raise ValueError(f"Pico requires two eyes with dimensions up to {limit}×{limit} each")
        self._prepare(qpos, sim_time, 2 * width, height)
        self._update_scene("base_0_rgb")
        anchor = self.data.camera("base_0_rgb")
        # Keep gravity vertical. Looking down physically reveals the table below the robot's head.
        back = anchor.xmat.reshape(3, 3)[:, 2].copy()
        back[2] = 0
        back /= np.linalg.norm(back)
        up = np.array([0.0, 0.0, 1.0])
        basis = np.column_stack((np.cross(up, back), up, back))
        for camera, view in zip(self.scene.camera, views, strict=True):
            set_eye_camera(camera, view, anchor.xpos, basis)
        self.scene.stereo = mujoco.mjtStereo.mjSTEREO_SIDEBYSIDE
        try:
            return self._pixels(2 * width, height)
        finally:
            self.scene.stereo = mujoco.mjtStereo.mjSTEREO_NONE

    def render(self, camera, size, qpos, sim_time):
        return jpeg(self.render_views({camera: size}, qpos, sim_time)[camera])

    def _release(self):
        try:
            if self.context is not None:
                self.context.free()
                self.context = None
        finally:
            if self.gl is not None:
                self.gl.free()
                self.gl = None

    def close(self):
        try:
            self.worker.submit(self._release).result()
        finally:
            self.worker.shutdown()
