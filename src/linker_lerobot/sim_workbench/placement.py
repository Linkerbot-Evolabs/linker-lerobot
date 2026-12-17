"""Frozen head-camera previews for policy initial conditions, independent of the live robot."""

import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import mujoco
import numpy as np

from linker_lerobot.robots.dual_o6_mujoco import _joint_mapping
from linker_lerobot.robots.dual_o6_scene import SCENES, load_model, reset_scene

from .object_drag import pick_object, place_object_xy
from .object_layout import normalize_object_positions
from .preview import jpeg

SIZE = (640, 480)
CAMERA = "base_0_rgb"


class EvaluationPlacement:
    """Serialize rendering and picking on the thread that owns the EGL context."""

    def __init__(self, urdf, *, workcell=None):
        self.urdf = urdf
        self.workcell = workcell
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-eval-layout")
        self.scene = self.renderer = self.model = self.data = None
        self.frames = OrderedDict()
        self.joints = _joint_mapping()

    async def run(self, method, *args):
        return await asyncio.get_running_loop().run_in_executor(self.worker, method, *args)

    def _close_renderer(self):
        if self.renderer is not None:
            self.renderer.close()
        self.renderer = self.scene = self.model = self.data = None

    async def close(self):
        try:
            await self.run(self._close_renderer)
        finally:
            self.worker.shutdown()

    def snapshot(self, frame_id):
        if not isinstance(frame_id, str) or frame_id not in self.frames:
            raise ValueError("位置预览已失效，请点击“还原位置”重新载入")
        self.frames.move_to_end(frame_id)
        return self.frames[frame_id]

    def _restore(self, layout):
        scene = layout["scene"]
        if scene not in SCENES:
            raise ValueError("未知评测场景")
        if scene != self.scene:
            self._close_renderer()
            self.model = load_model(
                self.urdf, width=SIZE[0], height=SIZE[1], scene=scene, workcell=self.workcell
            )
            self.data = mujoco.MjData(self.model)
            self.renderer = mujoco.Renderer(self.model, width=SIZE[0], height=SIZE[1])
            self.scene = scene
        positions = layout["initial_pose"]["positions"]
        reset_scene(self.model, self.data, joint_positions={self.joints[k]: v for k, v in positions.items()})
        return {
            name: place_object_xy(self.model, self.data, name, xy, clamp=True)[:2]
            for name, xy in layout["object_positions"].items()
        }

    def _image(self, layout):
        self.renderer.update_scene(self.data, camera=CAMERA)
        image = jpeg(self.renderer.render())
        frame_id = uuid4().hex
        self.frames[frame_id] = layout
        if len(self.frames) > 128:
            self.frames.popitem(last=False)
        xy = self.data.body("yellow_ball").xpos[:2].tolist()
        return image, frame_id, self.scene, xy

    def preview(self, scene, pose, positions, previous=None):
        if previous is not None:
            previous = self.snapshot(previous)
            scene, positions = previous["scene"], previous["object_positions"]
        layout = {
            "scene": scene,
            "initial_pose": pose,
            "object_positions": normalize_object_positions(positions),
        }
        layout["object_positions"] = self._restore(layout)
        return self._image(layout)

    def drag(self, frame_id, origin, target):
        for point in (origin, target):
            if (
                not isinstance(point, list)
                or len(point) != 2
                or not all(type(v) in (int, float) and np.isfinite(v) and 0 <= v <= 1 for v in point)
            ):
                raise ValueError("拖动起止点必须在相机画面内")
        layout = self.snapshot(frame_id)
        self._restore(layout)
        drag = pick_object(self.model, self.data.qpos, CAMERA, SIZE, *origin)
        if drag is None or drag.name != "yellow_ball":
            raise ValueError("请从画面中的目标物体开始拖动")
        xy = drag.move(self.model, self.data, *target)[:2]
        return self._image({**layout, "object_positions": {**layout["object_positions"], "yellow_ball": xy}})
