"""An interactive simulation. Only its worker thread touches MuJoCo, EGL or the writer."""

import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from queue import Empty, Queue
from uuid import uuid4

from linker_lerobot.robots import DualO6Mujoco, DualO6MujocoConfig
from linker_lerobot.robots.dual_o6_scene import BOX_SCENES, SCENES

from .motion import PushMotion, nudge_targets, tcp
from .object_drag import pick_object
from .object_layout import restore_object_positions
from .preview import PREVIEW_SIZES, CameraPreview, jpeg
from .recording import Recording


class PickPlaceDemo:
    def __init__(self, robot, *, pickup_xyz=None, release_xy=None):
        from .ball_motion import BallMotion, baseline_targets

        model, data = robot.model, robot.data
        wall = model.geom("target_box_wall_x_max").id
        rim_z = data.geom_xpos[wall, 2] + model.geom_size[wall, 2]
        self.robot = robot
        self.targets = baseline_targets(
            BallMotion(model, data),
            data.body("yellow_ball").xpos.copy() if pickup_xyz is None else pickup_xyz,
            data.body("target_box").xpos[:2].copy() if release_xy is None else release_xy,
            rim_z,
            fps=robot.config.fps,
        )

    def apply(self, targets):
        values = next(self.targets, None)
        if values is None:
            return False
        targets.update(self.robot.action_from_ctrl(values))
        return True


class SimSession:
    def __init__(self, urdf_path, data_root, *, fps=30, width=224, height=224, scene="push_ball", workcell=None):
        self.config = DualO6MujocoConfig(
            urdf_path=urdf_path, width=width, height=height, fps=fps, scene=scene, workcell=workcell
        )
        self.data_root = data_root
        self._queue = Queue()
        self._lock = threading.Lock()
        self._closed = False
        self.robot = None
        self.obs = {}
        self.targets = {}  # Position setpoints actually sent to the robot, in radians.
        self._jog_goals = {}
        self.jog_speed_deg_s = 15
        self.limits = {}
        self.recording = None
        self.motion = None
        self.push_result = None
        self.error = None
        self._preview = None
        self._view_frame = None
        # Retain just the camera parameters and qpos behind recent editable JPEGs.
        self._pick_frames = OrderedDict()
        self._selection = None
        self.object_positions = {}
        self._snapshot = {}
        self._revision = 0
        self._publish()
        self._thread = threading.Thread(target=self._run, name="sim-mujoco", daemon=True)
        self._thread.start()

    def snapshot(self):
        # The worker replaces this snapshot instead of modifying it in place.
        with self._lock:
            return self._snapshot

    def image(self, camera, size="capture"):
        return self.camera_frame(camera, size)[0]

    def camera_frame(self, camera, size, *, editable=False):
        if size != "capture" and size not in PREVIEW_SIZES:
            raise ValueError(f"Unknown preview size: {size}")
        with self._lock:
            if self._view_frame is None or camera not in DualO6Mujoco.cameras:
                raise KeyError(f"No live frame for {camera}")
            obs, qpos, sim_time = self._view_frame
            height, width = obs[camera].shape[:2]
            dims = (width, height) if size == "capture" else PREVIEW_SIZES[size]
            frame_id = None
            if editable:
                frame_id = uuid4().hex
                self._pick_frames[frame_id] = (camera, dims, qpos)
                if len(self._pick_frames) > 128:
                    self._pick_frames.popitem(last=False)
            # Each submitted render owns its immutable simulation snapshot. Releasing
            # the lock before readback/encoding keeps HTTP requests off the physics loop.
            if dims != (width, height):
                future = self._preview.worker.submit(self._preview.render, camera, dims, qpos, sim_time)
            else:
                future = None
        image = future.result() if future is not None else jpeg(obs[camera])
        return image, frame_id

    def command(self, name, **kwargs):
        future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("Session is closed")
            self._queue.put((name, kwargs, future))
        return future.result()

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._queue.put((None, {}, None))
        self._thread.join()

    def _run(self):
        next_tick = time.monotonic()
        while True:
            active = self.robot is not None and self.error is None
            timeout = max(0, next_tick - time.monotonic()) if active else None
            try:
                name, args, future = self._queue.get(timeout=timeout)
            except Empty:
                pass
            else:
                if name is None:
                    try:
                        if self.recording:
                            self._finish(False)
                    finally:
                        self._disconnect()
                    return
                try:
                    result = self._dispatch(name, args)
                    self._publish()
                    future.set_result(self.snapshot() if result is None else result)
                except Exception as exc:
                    self._publish()
                    future.set_exception(exc)
            if self.robot and self.error is None and time.monotonic() >= next_tick:
                start = time.monotonic()
                try:
                    self._step()
                except Exception as exc:
                    self.error = str(exc) or type(exc).__name__
                    self.motion = None
                self._publish()
                next_tick = start + 1 / self.config.fps

    def _publish(self):
        self._revision += 1
        cameras = list(self.robot.cameras) if self.robot else []
        joints = [
            {
                "name": k,
                "value": self.obs[k],
                "target": self._jog_goals.get(k, v),
                "min": self.limits[k][0],
                "max": self.limits[k][1],
            }
            for k, v in self.targets.items()
        ]
        state = {
            "scene": self.config.scene,
            "task_status": self.robot.task_status if self.robot else None,
            "connected": self.robot is not None,
            "recording": self.recording is not None,
            "frames": self.recording.frames if self.recording else 0,
            "dataset": self.recording.path.name if self.recording else None,
            "dataset_path": str(self.recording.path) if self.recording else None,
            "recording_location_id": self.recording.location_id if self.recording else None,
            "capture_size": self.recording.image_size if self.recording else None,
            "task": self.recording.task if self.recording else None,
            "cameras": cameras,
            "joints": joints,
            "jog_speed_deg_s": self.jog_speed_deg_s,
            "error": self.error,
            "fps": self.config.fps,
            "sim_time": float(self.robot.data.time) if self.robot else 0.0,
            "tcp": {s: tcp(self.robot, s).xpos.tolist() for s in ("left", "right")} if self.robot else {},
            "motion": ("pick_place" if isinstance(self.motion, PickPlaceDemo) else "push")
            if self.motion
            else None,
            "push_result": self.push_result,
            "object_positions": self.object_positions.copy(),
            "revision": self._revision,
        }
        with self._lock:
            self._snapshot = state

    def _observe(self):
        qpos = self.robot.data.qpos.copy()
        sim_time = self.robot.data.time
        if self.recording and self.recording.image_size != (self.config.width, self.config.height):
            views = dict.fromkeys(self.robot.cameras, self.recording.image_size)
            images = self._preview.worker.submit(self._preview.render_views, views, qpos, sim_time).result()
            self.obs = {**self.robot.get_joint_positions(), **images}
        else:
            self.obs = self.robot.get_observation()
        with self._lock:
            self._view_frame = (self.obs, qpos, sim_time)

    def _step(self):
        if self.motion and self.motion.apply(self.targets) is False:
            self.motion = None
        if self._jog_goals:
            # Advance by simulation time, including while recording or when rendering is slow.
            increment = math.radians(self.jog_speed_deg_s) / self.config.fps
            for key, goal in self._jog_goals.copy().items():
                delta = goal - self.targets[key]
                if abs(delta) <= increment:
                    self.targets[key] = self._jog_goals.pop(key)
                else:
                    self.targets[key] += math.copysign(increment, delta)
        sent = self.robot.send_action(self.targets)
        if self.recording:
            self.recording.append(self.obs, sent)
        if isinstance(self.motion, PushMotion):
            self.push_result = self.motion.observe(self.robot)
            if self.push_result:
                self.motion = None
        self._observe()

    def _reset(self, positions=None):
        self.robot.reset(positions)
        restore_object_positions(self.robot, self.object_positions)
        self.robot.reset_task()
        self._invalidate_pick_frames()
        self._observe()
        self._jog_goals.clear()
        self.targets = {k: self.obs[k] for k in self.robot.action_features}
        self.motion = self.push_result = self.error = None

    def _invalidate_pick_frames(self):
        self._selection = None
        with self._lock:
            self._pick_frames.clear()
            self._view_frame = None

    def _edit_object(self, name, args):
        if name == "release_object":
            if self._selection and self._selection[0] == args.get("selection"):
                self._selection = None
            return {"released": True}
        if self.recording or self.motion:
            raise RuntimeError("请在录制和动作示范结束后再拖动物体")
        if name == "pick_object":
            with self._lock:
                frame = self._pick_frames.get(args.get("frame_id"))
            if frame is None:
                raise RuntimeError("相机画面已更新，请重新选取物体")
            camera, size, qpos = frame
            drag = pick_object(self.robot.model, qpos, camera, size, args["x"], args["y"])
            if drag is None:
                return {"selection": None, "object": None}
            token = uuid4().hex
            self._selection = (token, drag)
            return {"selection": token, "object": drag.name}

        if not self._selection or self._selection[0] != args.get("selection"):
            raise RuntimeError("选中的物体已失效，请重新选取")
        drag = self._selection[1]
        position = drag.move(self.robot.model, self.robot.data, args["x"], args["y"])
        self.object_positions[drag.name] = position[:2]
        self.robot.reset_task()
        self._observe()
        return {"object": drag.name, "position": position}

    def _disconnect(self):
        if self.robot:
            try:
                self._invalidate_pick_frames()
                self.object_positions.clear()
                try:
                    if self._preview is not None:
                        self._preview.close()
                finally:
                    self.robot.disconnect()
            finally:
                self.robot = None
                self._jog_goals.clear()
                self.targets = {}
                self.obs = {}
                self.motion = self.push_result = self.error = None
                self._preview = None

    def _finish(self, save):
        if not self.recording:
            raise RuntimeError("No active recording")
        if save and not self.recording.frames:
            raise RuntimeError("No recorded frames yet")
        recording, self.recording = self.recording, None
        recording.finish(save)
        self.error = None

    def _dispatch(self, name, args):
        if name == "select_scene":
            if self.robot is not None:
                raise RuntimeError("请先断开仿真再切换场景")
            if args.get("scene") not in SCENES:
                raise ValueError("未知的 MuJoCo 工作台场景")
            self.config.scene = args["scene"]
            return
        if name == "set_jog_speed":
            speed = args.get("degrees_per_second")
            if type(speed) not in (float, int) or not 1 <= speed <= 120:
                raise ValueError("关节速度需要在 1 至 120 °/s 之间")
            self.jog_speed_deg_s = speed
            return
        if name == "connect":
            if not self.robot:
                robot = DualO6Mujoco(self.config)
                robot.connect()
                self.robot = robot
                try:
                    self._preview = CameraPreview(robot.model)
                    self.limits = robot.action_limits
                    self._reset()
                except Exception:
                    self._disconnect()
                    raise
            return
        if not self.robot:
            raise RuntimeError("Connect the simulator first")
        if name in ("pick_object", "drag_object", "release_object"):
            return self._edit_object(name, args)
        if self.recording and name in ("reset", "apply_pose", "disconnect", "record"):
            raise RuntimeError("Save or discard the active episode first")
        if name == "disconnect":
            self._disconnect()
        elif name == "reset":
            self.object_positions.clear()
            self._reset()
        elif name == "record":
            positions = args.get("initial_positions")
            if self.motion and positions is not None:
                raise RuntimeError("A scripted demonstration is running")
            size = args.get("capture_size")
            if size is not None and (not isinstance(size, str) or size not in PREVIEW_SIZES):
                raise ValueError("请选择列表中的采集视频分辨率")
            dimensions = (self.config.width, self.config.height) if size is None else PREVIEW_SIZES[size]
            recording = Recording(
                args.get("data_root", self.data_root),
                args["dataset"],
                args["task"],
                self.robot,
                location_id=args.get("location_id") or "default",
                image_size=dimensions,
            )
            self.recording = recording
            try:
                if positions is not None:
                    self._reset(positions)
                elif self.obs[self.robot.cameras[0]].shape[:2] != dimensions[::-1]:
                    self._observe()
            except Exception:
                self.recording = None
                recording.finish(False)
                raise
            self._selection = None
        elif name in ("save", "discard"):
            self._finish(name == "save")
        elif self.motion:
            raise RuntimeError("A scripted demonstration is running")
        elif name == "apply_pose":
            self._reset(args["positions"])
        elif name == "pick_place":
            if self.config.scene not in BOX_SCENES:
                raise ValueError("请先选择抓取入盒场景")
            self._selection = None
            if not self.recording:
                self._reset()
            self._jog_goals.clear()
            self.motion = PickPlaceDemo(self.robot)
        elif name == "push":
            if self.config.scene != "push_ball":
                raise ValueError("推球示范仅适用于推球场景")
            self._selection = None
            if not self.recording:
                self._reset()
            self.push_result = None
            self._jog_goals.clear()
            self.motion = PushMotion(self.robot, self.targets, max(2, self.config.fps * 9))
        elif name == "jog":
            key, value = args["joint"], float(args["value"])
            if key not in self.limits or not math.isfinite(value):
                raise ValueError("Expected an active joint and a finite target in radians")
            lo, hi = self.limits[key]
            self._jog_goals[key] = max(lo, min(hi, value))
        elif name == "nudge":
            side = args["side"]
            nudge_targets(self.robot, self.targets, side, args["axis"], float(args["delta"]))
            self._jog_goals = {k: v for k, v in self._jog_goals.items() if not k.startswith(side + "_arm.")}
        elif name == "hand":
            side, closure = args["side"], float(args["closure"])
            if side not in ("left", "right") or not 0 <= closure <= 1:
                raise ValueError("Use a left/right hand and closure from 0 to 1")
            for key, (lo, hi) in self.limits.items():
                if key.startswith(f"{side}_hand."):
                    self._jog_goals.pop(key, None)
                    self.targets[key] = lo + closure * (hi - lo)
        else:
            raise ValueError(f"Unknown session command {name!r}")
