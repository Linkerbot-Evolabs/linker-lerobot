"""Render live station previews independently of the observation pipeline and pick their exact frames."""

from collections import OrderedDict
from threading import Lock
from uuid import uuid4

from linker_lerobot.robots.dual_o6_scene import CAMERA_NAMES

from .object_drag import pick_object
from .preview import PREVIEW_SIZES, CameraPreview


class StationSceneView:
    def __init__(self, model):
        self.renderer = CameraPreview(model)
        self.lock = Lock()
        self.frames = OrderedDict()
        self.selection = None
        self.state = None

    def publish(self, qpos, sim_time):
        # qpos is the private copy already made for joint feedback. Neither thread mutates it.
        self.state = qpos, sim_time

    def frame(self, camera, size):
        if camera not in CAMERA_NAMES or size not in PREVIEW_SIZES:
            raise ValueError("相机或预览分辨率无效")
        dimensions = PREVIEW_SIZES[size]
        with self.lock:
            if self.renderer is None or self.state is None:
                raise ValueError("仿真相机已断开")
            qpos, sim_time = self.state
            pending = self.renderer.worker.submit(self.renderer.render, camera, dimensions, qpos, sim_time)
            token = uuid4().hex
            self.frames[token] = camera, dimensions, qpos
            if len(self.frames) > 128:
                self.frames.popitem(last=False)
        return pending.result(), token

    def invalidate_selection(self):
        with self.lock:
            self.frames.clear()
            self.selection = None

    def render_xr(self, views, width, height):
        with self.lock:
            if self.renderer is None or self.state is None:
                raise ValueError("仿真相机已断开")
            pending = self.renderer.worker.submit(self.renderer.render_xr, views, width, height, *self.state)
        return pending.result()

    def edit(self, robot, operation, token, x, y):
        # Called only by the station control thread, between complete control ticks.
        if operation == "release":
            if self.selection and self.selection[0] == token:
                self.selection = None
            return {"released": True}
        if x is None or y is None or not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("请在相机画面内选取位置")
        if operation == "pick":
            with self.lock:
                frame = self.frames.get(token)
            if frame is None:
                raise ValueError("画面已过期，请重新点选")
            camera, size, qpos = frame
            picked = pick_object(robot.model, qpos, camera, size, x, y)
            if picked is None:
                return {"selection": None}
            selection = uuid4().hex
            self.selection = selection, picked
            return {"selection": selection, "object": picked.name}
        if operation != "move" or not self.selection or self.selection[0] != token:
            raise ValueError("选取已失效，请重新点选物体")
        picked = self.selection[1]
        position = picked.move(robot.model, robot.data, x, y)
        robot.reset_task()
        return {"object": picked.name, "position": position}

    def close(self):
        with self.lock:
            renderer, self.renderer = self.renderer, None
            self.frames.clear()
            self.selection = self.state = None
        if renderer:
            renderer.close()
