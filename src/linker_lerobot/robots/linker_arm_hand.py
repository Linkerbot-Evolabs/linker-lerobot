"""Composite lerobot ``Robot``: N arms (+ optional dexterous hands) + cameras.

Feature naming (all floats are radians; images are HxWx3):
    observation: ``{side}_arm.{joint}.pos``, ``{side}_arm.{joint}.vel``, ``{side}_hand.{joint}.pos``,
                 ``{side}_hand.{finger}.force``, ``{side}_ee_pos_{x,y,z}``, ``{side}_ee_ori_{x,y,z,w}``, ``<camera>``
    action:      ``{side}_arm.{joint}.pos``, ``{side}_hand.{joint}.pos``   (joint targets only)

EE-delta teleop and hand primitives are turned into joint targets *before* ``send_action`` by
processor steps (see ``linker_lerobot.processor``), so ``record_loop`` and datasets only ever see
joint-space actions — the same names the MCAP converter produces via the IO descriptor.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from copy import deepcopy
from functools import cached_property
from typing import Any

import numpy as np

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots.robot import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError
from linker_lerobot.robots.arm import ArmBackend, make_arm_backend
from linker_lerobot.robots.config import LinkerArmHandRobotConfig, NoneHandConfig
from linker_lerobot.robots.errors import (
    CalibrationRequiredError,
    InvalidJointStateError,
    StaleObservationError,
)
from linker_lerobot.robots.features import scalar_schema
from linker_lerobot.robots.hand import FINGERS, HandBackend, make_hand_backend
from linker_lerobot.robots.target_validation import TargetValidator

logger = logging.getLogger(__name__)


class LinkerArmHandRobot(Robot):
    config_class = LinkerArmHandRobotConfig
    name = "linker_arm_hand"

    def __init__(self, config: LinkerArmHandRobotConfig) -> None:
        super().__init__(config)
        self.config = config
        self.sides = list(config.sides)
        self.simulation = None
        if config.simulation is not None:
            from linker_lerobot.robots.mujoco_station import StationWorld

            self.name = "dual_o6_mujoco"
            self.simulation = StationWorld(config)
            self.arms, self.hands, self.cameras = (
                self.simulation.arms,
                self.simulation.hands,
                self.simulation.cameras,
            )
        else:
            self.arms: dict[str, ArmBackend] = {s: make_arm_backend(config.arm_for(s), s) for s in self.sides}
            self.hands: dict[str, HandBackend] = {
                s: make_hand_backend(config.hand_for(s), s) for s in self.sides
            }
            self.cameras = make_cameras_from_configs(config.cameras)
        self._calibration_pending: set[str] = set()
        self._freeze_schema()
        self._ctx = None
        self._connected = False
        self._last_action: dict[str, float] | None = None
        self._descriptor_pub = None
        self._joint_state_pub = None
        self._joint_cmd_pub = None
        self._ee_pubs: dict[str, Any] = {}
        self._force_pubs: dict[str, Any] = {}
        self._fk: dict[str, Any] = {}  # side -> RobotModel (only when urdf configured)
        self._base_frames: dict[str, str] = {}
        self._last_hand_samples: dict[str, tuple[np.ndarray, int]] = {}
        self.last_capture: dict[str, Any] = {}
        self.externally_controlled_hands: set[str] = set()
        self.last_dispatch: dict[str, Any] = {}
        self.last_successful_dispatch: dict[str, Any] = {}
        self.validation_history = deque(maxlen=32)
        self.target_validator = TargetValidator(self, clock=lambda: time)
        self._dispatch_feedback = None

    # ------------------------------------------------------------------ features
    def _freeze_schema(self) -> None:
        self._schema_joint_names = {
            f"{side}_{kind}": tuple(backend.joint_names)
            for side in self.sides
            for kind, backend in (("arm", self.arms[side]), ("hand", self.hands[side]))
        }
        self._schema_force_sides = tuple(s for s in self.sides if self.hands[s].has_force)
        self._schema_scalars = scalar_schema(
            self.sides,
            {s: self.arms[s].joint_names for s in self.sides},
            {s: self.hands[s].joint_names for s in self.sides},
            self._schema_force_sides,
            self.ee_sides,
        )
        self._action_features = {item["name"]: float for item in self._schema_scalars[1]}
        self._observation_features = {item["name"]: float for item in self._schema_scalars[0]}
        self._schema_camera_names = tuple(self.cameras)
        for key, cam in self.cameras.items():
            cfg = self.config.cameras[key]
            height, width = cfg.height or cam.height, cfg.width or cam.width
            if not height or not width or height <= 0 or width <= 0:
                raise ValueError(
                    f"Camera {key!r} requires explicit positive height and width before connection"
                )
            self._observation_features[key] = (height, width, 3)

    def _validate_schema(self) -> None:
        groups = {f"{side}_{kind}" for side in self.sides for kind in ("arm", "hand")}
        if groups != set(self._schema_joint_names):
            raise ValueError("Robot topology changed after schema construction")
        for side in self.sides:
            for kind, backend in (("arm", self.arms[side]), ("hand", self.hands[side])):
                group = f"{side}_{kind}"
                if tuple(backend.joint_names) != self._schema_joint_names[group]:
                    raise ValueError(f"Backend {group} changed its declared joint schema")
        if tuple(s for s in self.sides if self.hands[s].has_force) != self._schema_force_sides:
            raise ValueError("Hand force features changed after robot construction")
        if tuple(self.cameras) != self._schema_camera_names:
            raise ValueError("Camera topology changed after schema construction")
        for key, camera in self.cameras.items():
            if (camera.height, camera.width, 3) != self._observation_features[key]:
                raise ValueError(f"Camera {key!r} changed its declared image schema")

    def _scalar_schema(self):
        return deepcopy(self._schema_scalars)

    @property
    def action_features(self) -> dict[str, type]:
        return self._action_features.copy()

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return self._observation_features.copy()

    def set_dispatch_feedback(self, callback) -> None:
        """Replace the processor callback notified after a successful group dispatch."""
        if callback is not None and not callable(callback):
            raise TypeError("dispatch feedback must be callable or None")
        self._dispatch_feedback = callback

    def _has_fk(self, side: str) -> bool:
        cfg = self.config.arm_for(side)
        return self.simulation is not None or bool(cfg.urdf_path and cfg.ee_frame)

    @cached_property
    def ee_sides(self) -> list[str]:
        return [s for s in self.sides if self._has_fk(s)]

    @property
    def hand_models(self) -> dict[str, str]:
        return {s: self.hands[s].model for s in self.sides if self.hands[s].joint_names}

    @property
    def joint_names_flat(self) -> list[str]:
        """``{side}_arm.{j}`` / ``{side}_hand.{j}`` in action order (used by unified topics + descriptor)."""
        return [k[: -len(".pos")] for k in self.action_features]

    # ------------------------------------------------------------------ lifecycle
    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def needs_ros2(self) -> bool:
        return (
            any(a.needs_ros2 for a in self.arms.values())
            or any(h.needs_ros2 for h in self.hands.values())
            or self.config.publish_descriptor
            or self.config.publish_unified_joint_topics
        )

    def connect(self, calibrate: bool = True, *, allow_recovery: bool = False) -> None:
        if self._connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")
        try:
            self._validate_schema()
            self._connect_backends(calibrate=calibrate, allow_recovery=allow_recovery)
        except Exception:
            self.disconnect()
            raise

    def _connect_backends(self, *, calibrate: bool = True, allow_recovery: bool = False) -> None:
        self._external_motion_fault = None
        self.recovery_clients = {}
        self.recovery_only = False
        self._calibration_pending.clear()
        if self.simulation is not None:
            self.simulation.connect()
        if self.needs_ros2:
            from linker_lerobot.ros2.context import Ros2Context, ros2_available

            if ros2_available():
                self._ctx = Ros2Context.acquire()
            elif any(a.needs_ros2 for a in self.arms.values()) or any(
                h.needs_ros2 for h in self.hands.values()
            ):
                raise RuntimeError("This robot configuration needs ROS 2 but rclpy is not importable")
            else:
                logger.warning("rclpy unavailable: unified joint topics / descriptor will not be published")
        for s in self.sides:
            for kind, backend in (("arm", self.arms[s]), ("hand", self.hands[s])):
                backend.connect(self._ctx, calibrate=calibrate)
                if not backend.is_calibrated:
                    self._calibration_pending.add(f"{s}_{kind}")
            if calibrate:
                self._require_calibration()
            if self.simulation is not None:
                self._fk[s] = self.arms[s].kinematics
                self._base_frames[s] = "world"
            elif self._has_fk(s):
                from linker_lerobot.kinematics.robot_model import RobotModel

                cfg = self.config.arm_for(s)
                self._fk[s] = RobotModel(
                    cfg.urdf_path,
                    cfg.ee_frame,
                    self.arms[s].joint_names,
                    cfg.base_frame,
                    tcp_translation=cfg.tcp_translation,
                    tcp_quaternion_xyzw=cfg.tcp_quaternion_xyzw,
                )
                from xml.etree import ElementTree

                tree = ElementTree.parse(cfg.urdf_path).getroot()
                child_links = {child.get("link") for child in tree.findall("joint/child")}
                self._base_frames[s] = cfg.base_frame or next(
                    link.get("name") for link in tree.findall("link") if link.get("name") not in child_links
                )
        if allow_recovery and self._ctx is not None:
            from linker_lerobot.robots.arm.recovery_client import RosRecoveryClient

            for side, arm in self.arms.items():
                if arm.config.recovery_enabled and arm.config.type in {
                    "ros2_joint_trajectory",
                    "ros2_pico_servo",
                }:
                    client = RosRecoveryClient(self._ctx, side)
                    arm.attach_validation_client(client)
                    self.recovery_clients[side] = client
        self._connect_cameras()
        self._validate_schema()
        if not self._calibration_pending:
            self._wait_for_state(allow_recovery=allow_recovery)
        if self._ctx is not None:
            self._setup_ros_publishers()
        self._connected = True
        logger.info(
            "%s connected: sides=%s joints=%d cameras=%s",
            self,
            self.sides,
            len(self.action_features),
            list(self.cameras),
        )

    def _connect_cameras(self) -> None:
        """Connect every camera concurrently; each warmup wait overlaps with the others.

        ROS 2 discovery and the first-frame wait are the dominant startup cost
        (``warmup_s`` bounds both). Backends that resolve themselves serially, like
        rclpy subscription registration, are serialized inside ``Ros2Context``.
        """
        if not self.cameras:
            return
        if len(self.cameras) == 1:
            next(iter(self.cameras.values())).connect()
            return
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(self.cameras), thread_name_prefix="linker-cam") as pool:
            futures = {name: pool.submit(cam.connect) for name, cam in self.cameras.items()}
            errors = {}
            for name, future in futures.items():
                try:
                    future.result()
                except Exception as exc:  # noqa: BLE001 - collect every camera failure
                    errors[name] = exc
        if errors:
            for name, exc in errors.items():
                logger.error("camera %s failed to connect: %s", name, exc)
            raise RuntimeError(
                "camera connection failed: "
                + ", ".join(f"{name} ({type(exc).__name__}: {exc})" for name, exc in errors.items())
            )

    def _wait_for_state(self, *, allow_recovery: bool = False) -> None:
        deadline = time.monotonic() + self.config.connect_timeout_s
        while time.monotonic() < deadline:
            clients = getattr(self, "recovery_clients", {})
            for client in clients.values():
                client.poll()
            missing_arms = [side for side in self.sides if self.arms[side].read_state() is None]
            if (
                allow_recovery
                and missing_arms
                and all(
                    side in clients
                    and clients[side].available
                    and (clients[side].fault or clients[side].held or not clients[side].control_ready)
                    for side in missing_arms
                )
            ):
                self.recovery_only = True
                logger.warning(
                    "Arm feedback unavailable; connecting paused for SDK recovery: %s", missing_arms
                )
                return
            if all(self.arms[s].read_state() is not None for s in self.sides) and all(
                self.hands[s].read_state() is not None for s in self.sides
            ):
                return
            time.sleep(0.05)
        missing = [f"{s} arm" for s in self.sides if self.arms[s].read_state() is None]
        missing += [f"{s} hand" for s in self.sides if self.hands[s].read_state() is None]
        raise DeviceNotConnectedError(
            f"No state received from {missing} within {self.config.connect_timeout_s}s"
        )

    def _setup_ros_publishers(self) -> None:
        from sensor_msgs.msg import JointState

        ns = self.config.ros_namespace.rstrip("/")
        if self.config.publish_unified_joint_topics:
            from std_msgs.msg import Float64MultiArray

            self._joint_state_pub = self._ctx.publisher(JointState, f"{ns}/joint_states")
            self._joint_cmd_pub = self._ctx.publisher(JointState, f"{ns}/joint_commands")
            self._force_pubs = {
                s: self._ctx.publisher(Float64MultiArray, f"{ns}/{s}_hand_force")
                for s in self.sides
                if self.hands[s].has_force
            }
            if self.ee_sides:
                from geometry_msgs.msg import PoseStamped

                self._ee_pubs = {
                    s: self._ctx.publisher(PoseStamped, f"{ns}/{s}_ee_pose") for s in self.ee_sides
                }
        if self.config.publish_descriptor:
            from linker_lerobot.ros2.descriptor import DescriptorPublisher

            self._descriptor_pub = DescriptorPublisher(self._ctx, self.build_descriptor())

    def build_descriptor(self) -> dict[str, Any]:
        from linker_lerobot.hardware_contract import (
            execution_from_robot,
            hardware_contract_status,
            hardware_from_robot,
        )
        from linker_lerobot.ros2.descriptor import build_descriptor

        cameras = {k: getattr(c, "topic", "") for k, c in self.config.cameras.items()}
        return build_descriptor(
            robot_type=self.name,
            sides=self.sides,
            arm_joints={s: self.arms[s].joint_names for s in self.sides},
            hand_joints={s: self.hands[s].joint_names for s in self.sides},
            hand_models={
                s: self.hands[s].model
                for s in self.sides
                if not isinstance(self.config.hand_for(s), NoneHandConfig)
            },
            ee_sides=self.ee_sides,
            force_sides=[s for s in self.sides if self.hands[s].has_force],
            ros_namespace=self.config.ros_namespace.rstrip("/"),
            cameras=cameras,
            extra={
                **execution_from_robot(self),
                "robot_id": self.id,
                "hardware": hardware_from_robot(self),
                "hardware_contract_status": hardware_contract_status(self),
                "calibration": self._calibration_snapshot(),
                "action_semantics": {
                    "representation": "absolute_joint_position",
                    "units": "rad",
                    "dispatch": "clamped_target",
                },
                "ee_frames": {
                    s: {
                        "reference_frame": self._base_frames.get(s),
                        "tcp_frame": self.arms[s].tcp_name
                        if self.simulation is not None
                        else self.config.arm_for(s).ee_frame,
                        "source": "fk",
                        "quaternion_order": "xyzw",
                    }
                    for s in self.ee_sides
                },
            },
        )

    def _calibration_snapshot(self) -> dict[str, Any]:
        """Return a serialisable configuration snapshot for dataset provenance."""
        import hashlib
        from pathlib import Path

        arms: dict[str, Any] = {}
        for side in self.sides:
            cfg = self.config.arm_for(side)
            urdf = None
            if cfg.urdf_path:
                p = Path(cfg.urdf_path)
                item: dict[str, Any] = {"path": str(p)}
                if p.exists():
                    raw = p.read_bytes()
                    item["sha256"] = hashlib.sha256(raw).hexdigest()
                    item["content"] = raw.decode("utf-8", errors="replace")
                urdf = item
            arms[side] = {
                "joint_names": list(self.arms[side].joint_names),
                "urdf": urdf,
                "ee_frame": cfg.ee_frame,
                "joint_limits": cfg.joint_limits,
                "home_position": cfg.home_position,
            }
        cameras = {
            key: {
                "topic": getattr(cam, "topic", None),
                "width": getattr(cam, "width", None),
                "height": getattr(cam, "height", None),
                "encoding": getattr(getattr(self.config, "cameras", {}).get(key), "encoding", None),
            }
            for key, cam in self.cameras.items()
        }
        result = {"arms": arms, "cameras": cameras, "schema": "v3"}
        if self.simulation is not None:
            from dataclasses import asdict

            result["simulation"] = asdict(self.config.simulation)
            for key, cam in self.config.cameras.items():
                cameras[key]["source"] = cam.source
        return result

    @property
    def is_calibrated(self) -> bool:
        return all(backend.is_calibrated for backend in (*self.arms.values(), *self.hands.values()))

    def _require_calibration(self) -> None:
        if self._calibration_pending:
            raise CalibrationRequiredError(
                f"Calibration required for {sorted(self._calibration_pending)}; call robot.calibrate() first"
            )

    def calibrate(self) -> None:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected")
        self.cancel_pending_targets()
        try:
            for backend in (*self.arms.values(), *self.hands.values()):
                backend.calibrate()
        finally:
            self._calibration_pending = {
                f"{side}_{kind}"
                for side in self.sides
                for kind, backend in (("arm", self.arms[side]), ("hand", self.hands[side]))
                if not backend.is_calibrated
            }
        self._require_calibration()
        self._validate_schema()
        self._wait_for_state()

    def configure(self) -> None:
        return None

    def disconnect(self) -> None:
        self.cancel_pending_targets()
        for client in getattr(self, "recovery_clients", {}).values():
            try:
                client.close()
            except Exception:
                logger.debug("pre-connect recovery client cleanup failed", exc_info=True)
        self.recovery_clients = {}
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception:  # pragma: no cover
                logger.debug("camera disconnect failed", exc_info=True)
        for s in self.sides:
            for backend in (self.hands[s], self.arms[s]):
                try:
                    backend.disconnect()
                    backend.attach_validation_client(None)
                except Exception:
                    logger.debug("backend disconnect failed", exc_info=True)
        if self._descriptor_pub is not None:
            self._descriptor_pub.destroy()
            self._descriptor_pub = None
        if self._ctx is not None:
            self._ctx.release()
            self._ctx = None
        self._connected = False
        self._joint_state_pub = self._joint_cmd_pub = None
        self._ee_pubs.clear()
        self._force_pubs.clear()
        self._fk.clear()
        if self.simulation is not None:
            self.simulation.close()

    # ------------------------------------------------------------------ IO
    def get_observation(self) -> dict[str, Any]:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected")
        self._require_calibration()
        self._validate_schema()
        obs: dict[str, Any] = {}
        validity, provenance, samples, tactile = {}, {}, {}, {}
        stale: list[str] = []
        stale_groups: list[str] = []
        joint_pos: list[float] = []
        joint_vel: list[float] = []
        joint_effort: list[float] = []
        for s in self.sides:
            arm = self.arms[s].read_state()
            if arm is None or arm.age_s > self.config.stale_timeout_s:
                stale.append(f"{s} arm")
                stale_groups.append(f"{s}_arm")
                continue
            names = self.arms[s].joint_names
            self._validate_position(arm, names, f"{s}_arm")
            for i, j in enumerate(names):
                obs[f"{s}_arm.{j}.pos"] = float(arm.q[i])
            dq = arm.dq if arm.dq is not None else np.zeros(len(names))
            effort = arm.effort if arm.effort is not None else np.zeros(len(names))
            samples[f"{s}_arm"] = self._sample_metadata(arm, f"{s}_arm")
            for i, j in enumerate(names):
                obs[f"{s}_arm.{j}.vel"] = float(dq[i])
                obs[f"{s}_arm.{j}.effort"] = float(effort[i])
                validity[f"{s}_arm.{j}.vel"] = arm.dq is not None
                validity[f"{s}_arm.{j}.effort"] = arm.effort is not None
            joint_pos += [float(v) for v in arm.q]
            joint_vel += [float(v) for v in dq]
            joint_effort += [float(v) for v in effort]
            hand = self.hands[s].read_state()
            hnames = self.hands[s].joint_names
            if hnames:
                if hand is None or hand.age_s > self.config.stale_timeout_s:
                    stale.append(f"{s} hand")
                    stale_groups.append(f"{s}_hand")
                    continue
                self._validate_position(hand, hnames, f"{s}_hand")
                for i, j in enumerate(hnames):
                    obs[f"{s}_hand.{j}.pos"] = float(hand.q[i])
                dq = hand.dq
                velocity_valid = dq is not None
                samples[f"{s}_hand"] = self._sample_metadata(hand, f"{s}_hand")
                if dq is None:
                    previous = self._last_hand_samples.get(s)
                    if (
                        previous is not None
                        and 0 < hand.stamp_ns - previous[1] <= self.config.stale_timeout_s * 1e9
                    ):
                        dq = (hand.q - previous[0]) / ((hand.stamp_ns - previous[1]) / 1e9)
                        velocity_valid = True
                    else:
                        dq = np.zeros(len(hnames))
                for i, j in enumerate(hnames):
                    obs[f"{s}_hand.{j}.vel"] = float(dq[i])
                    validity[f"{s}_hand.{j}.vel"] = velocity_valid
                    provenance[f"{s}_hand.{j}.vel"] = (
                        "measured" if hand.dq is not None else "backward_difference_v1"
                    )
                joint_pos += [float(v) for v in hand.q]
                joint_vel += [float(v) for v in dq]
                joint_effort += [0.0] * len(hnames)
                if self.hands[s].has_force:
                    force = hand.force if hand.force is not None else np.zeros(5)
                    for i, f in enumerate(FINGERS):
                        obs[f"{s}_hand.{f}.force"] = float(force[i])
                        validity[f"{s}_hand.{f}.force"] = (
                            hand.force is not None
                            and hand.touch_metadata.get("age_s", 0) <= self.config.stale_timeout_s
                        )
                    tactile[s] = {
                        "values": hand.touch_raw.tolist() if hand.touch_raw is not None else None,
                        "units": "sdk_raw",
                        "metadata": hand.touch_metadata,
                    }
                self._last_hand_samples[s] = (hand.q.copy(), int(hand.stamp_ns))
            if s in self._fk:
                pos, quat = self._fk[s].fk(arm.q)
                for i, a in enumerate(("x", "y", "z")):
                    obs[f"{s}_ee_pos_{a}"] = float(pos[i])
                for i, a in enumerate(("x", "y", "z", "w")):
                    obs[f"{s}_ee_ori_{a}"] = float(quat[i])
                if s in self._ee_pubs:
                    self._publish_pose(self._ee_pubs[s], pos, quat, self._base_frames[s])
        if stale:
            raise StaleObservationError(
                f"stale/missing state from {stale} (> {self.config.stale_timeout_s}s)",
                groups=tuple(stale_groups),
            )
        self.last_encoded_images = {}
        if self.simulation is not None:
            self.simulation.render()
        for key, cam in self.cameras.items():
            read_start = time.perf_counter()
            try:
                if hasattr(cam, "read_frame"):
                    image, metadata, encoded = cam.read_frame()
                    obs[key], samples[key] = image, metadata
                    if encoded is not None:
                        self.last_encoded_images[key] = (image, encoded)
                else:
                    obs[key] = cam.read_latest() if hasattr(cam, "read_latest") else cam.async_read()
                    samples[key] = dict(
                        getattr(
                            cam,
                            "last_metadata",
                            {
                                "source_stamp_ns": None,
                                "receive_time_ns": time.time_ns(),
                                "clock_domain": "unavailable",
                            },
                        )
                    )
            except TimeoutError as exc:
                # A camera stall is recoverable: report it through the stale-observation
                # channel so the Session pauses and resumes instead of terminating on
                # the first short gap (DDS hiccup, USB/decoder stall).
                logger.warning("camera %s has no fresh frame: %s", key, exc)
                stale.append(f"camera {key}")
                stale_groups.append(f"camera:{key}")
                continue
            if obs[key].shape != self._observation_features[key]:
                raise ValueError(f"Camera {key!r} returned an image outside its declared schema")
            samples[key]["read_wait_s"] = time.perf_counter() - read_start
        if stale_groups and any(group.startswith("camera:") for group in stale_groups):
            raise StaleObservationError(
                f"stale/missing observation from {stale}",
                groups=tuple(stale_groups),
            )
        for key, value in list(obs.items()):
            if np.isscalar(value):
                validity[key] = validity.get(key, True) and bool(np.isfinite(value))
                if not validity[key]:
                    obs[key] = 0.0
        self.last_capture = {
            "validity": validity,
            "provenance": provenance,
            "samples": samples,
            "tactile": tactile,
        }
        if self._joint_state_pub is not None:
            self._publish_joint_state(self._joint_state_pub, joint_pos, joint_vel, joint_effort)
        if self._force_pubs:
            from std_msgs.msg import Float64MultiArray

            for side, pub in self._force_pubs.items():
                pub.publish(Float64MultiArray(data=[obs[f"{side}_hand.{f}.force"] for f in FINGERS]))
        return obs

    @staticmethod
    def _sample_metadata(state, group: str) -> dict:
        metadata = {
            **(
                state.metadata
                or {
                    "sample_id": f"{group}:{state.stamp_ns}",
                    "source_stamp_ns": None,
                    "receive_time_ns": state.stamp_ns,
                    "clock_domain": "host_read",
                }
            ),
            "age_s": state.age_s,
        }

        # Preserve backend reception time; host-read backends need the time at
        # this read, not the later end of a multi-camera observation cycle.
        metadata.setdefault("receive_monotonic_ns", time.monotonic_ns() - int(state.age_s * 1e9))
        return metadata

    @staticmethod
    def _trajectory_executor(backend):
        executor = backend.trajectory_control
        if executor is None:
            raise ValueError(f"{type(backend).__name__} does not support timed trajectories")
        return executor

    def send_action(self, action: dict[str, Any], *, policy_trace=None) -> dict[str, Any]:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected")
        self._require_calibration()
        self._validate_schema()
        if getattr(self, "_external_motion_fault", None):
            raise RuntimeError(
                "External arm motion fault is latched; disconnect, inspect stop status and reconnect: "
                + self._external_motion_fault
            )
        try:
            sent = self._send_action(action, policy_trace=policy_trace)
            if self.simulation is not None:
                self.simulation.step()
            return sent
        except Exception as exc:
            from linker_lerobot.robots.arm.recovery_client import TargetValidationPending

            if not isinstance(exc, TargetValidationPending) and any(
                getattr(arm.config, "type", None) == "ros2_joint_trajectory"
                and getattr(arm.config, "driver_kind", None) == "external"
                and getattr(arm.config, "joint_velocity_limits", None) is not None
                for arm in self.arms.values()
            ):
                from linker_lerobot.robots.arm.group_stop import request_group_hold

                self._external_motion_fault = str(exc)
                request_group_hold(self)
            raise

    def _send_action(self, action: dict[str, Any], *, policy_trace=None) -> dict[str, Any]:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected")
        sent: dict[str, float] = {}
        self.last_dispatch = {}
        # Read all native acknowledgements before dispatching any hand command.
        native = {
            side: arm.native_control.accepted_snapshot()
            for side, arm in self.arms.items()
            if arm.native_control is not None
        }
        if policy_trace and policy_trace.get("execution_version") == 2:
            from linker_lerobot.robots.policy_targets import PolicyTargetQueue

            if not hasattr(self, "_policy_targets"):
                self.cancel_pending_targets()
                self._policy_targets = PolicyTargetQueue(self)
            from linker_lerobot.robots.arm.recovery_client import TargetValidationPending

            planning_error = None
            try:
                prepared = self._policy_targets.prepare(action, policy_trace)
            except TargetValidationPending as exc:
                prepared, planning_error = None, exc
            prepared = self._policy_targets.select(prepared, policy_trace, planning_error)
        else:
            if hasattr(self, "_policy_targets"):
                self._policy_targets.cancel()
            prepared = []
            for side in self.sides:
                prepared.extend(
                    self._prepare_side(
                        side,
                        action,
                        headroom_fraction=policy_trace.get("validation_headroom_fraction", 0.05)
                        if policy_trace
                        else 0.0,
                    )
                )
            if policy_trace is not None:
                for *_, entry in prepared:
                    entry["policy_trace"] = deepcopy(policy_trace)
            prepared = self._validate_prepared_targets(prepared)
        # Check the original slot/deadline immediately before the first write.
        # Approval alone is not progress if its slot closes during final preflight.
        from linker_lerobot.robots.arm.recovery_client import TargetValidationPending

        try:
            self._check_policy_deadline(prepared)
            from linker_lerobot.trajectory import ArmTrajectory

            for _, backend, _, _, entry in prepared:
                if "trajectory" in entry:
                    plan = ArmTrajectory.from_payload(entry["trajectory"])
                    if plan.fingerprint() != entry["trajectory_digest"] or not entry.get(
                        "trajectory_approved"
                    ):
                        raise ValueError("Trajectory differs from its exact approval")
                    self._trajectory_executor(backend).check_trajectory_publication(plan)
        except TargetValidationPending:
            if policy_trace and policy_trace.get("execution_version") == 2:
                self._policy_targets._check_progress_timeout(prepared[0][4]["policy_trace"])
            raise
        # A later validation or controller shaping step cannot silently alter a
        # rate-limited proposal. Check all groups before the first publication.
        for _, backend, _, q, entry in prepared:
            if hasattr(backend, "check_rate_target") and "trajectory" not in entry:
                backend.check_rate_target(q, entry.get("_rate_prepared"))
        # Preflight every group before the first backend write. IO failures can still be partial.
        for prefix, backend, names, q, entry in prepared:
            entry["command_time_ns"] = time.time_ns()
            entry["send_monotonic_ns"] = time.monotonic_ns()
            self.last_dispatch[prefix] = entry
            try:
                if "trajectory" in entry:
                    self._trajectory_executor(backend).write_trajectory(
                        ArmTrajectory.from_payload(entry["trajectory"])
                    )
                else:
                    backend.write_targets(q)
                    if hasattr(backend, "commit_rate_target"):
                        backend.commit_rate_target(entry.pop("_rate_prepared", None), q)
                entry["send_completed_monotonic_ns"] = time.monotonic_ns()
                entry["publish_write_ms"] = (
                    entry["send_completed_monotonic_ns"] - entry["send_monotonic_ns"]
                ) / 1e6
                entry["dispatched"] = True
            except Exception as exc:
                entry.update(dispatched=False, error=str(exc))
                self.cancel_pending_targets()
                raise
            sent.update({f"{prefix}.{j}.pos": float(q[i]) for i, j in enumerate(names)})
        for side, (values, entry) in native.items():
            sent.update(values)
            self.last_dispatch[f"{side}_arm"] = entry
        if callback := self._dispatch_feedback:
            callback(self.last_dispatch)
        self._last_action = sent
        self.last_successful_dispatch = self.last_dispatch
        self._validation_wait_started = None
        self._validation_restarts = 0
        if policy_trace and policy_trace.get("execution_version") == 2:
            self._policy_targets.published()
        if next_targets := getattr(self, "_next_validation_candidates", None):
            self._next_validation_candidates = None
            try:
                self._queue_target_validation(next_targets)
            except Exception:
                self.cancel_pending_targets()  # Next control tick performs fresh validation/fault handling.
        if self._joint_cmd_pub is not None and not self.externally_controlled_hands:
            self._publish_joint_state(
                self._joint_cmd_pub, [sent[f"{n}.pos"] for n in self.joint_names_flat], None, None
            )
        return sent

    def cancel_pending_targets(self, *, reset_wait=True):
        if not self.target_validator.in_policy_lane and hasattr(self, "_policy_targets"):
            self._policy_targets.cancel()
        self.target_validator.cancel(reset_wait=reset_wait)

    def _validation_event(self, *args, **kwargs):
        return self.target_validator.event(*args, **kwargs)

    def _validation_pending(self, *args, **kwargs):
        return self.target_validator.pending_error(*args, **kwargs)

    def _queue_target_validation(self, prepared):
        return self.target_validator.queue(prepared)

    def _check_policy_deadline(self, prepared):
        return self.target_validator.check_deadline(prepared)

    def _validate_prepared_targets(self, prepared):
        return self.target_validator.validate(prepared)

    @property
    def _pending_validated_targets(self):
        return self.target_validator.lane.pending

    @_pending_validated_targets.setter
    def _pending_validated_targets(self, value):
        self.target_validator.lane.pending = value

    @property
    def _next_validation_candidates(self):
        return self.target_validator.lane.next_candidates

    @_next_validation_candidates.setter
    def _next_validation_candidates(self, value):
        self.target_validator.lane.next_candidates = value

    @property
    def _validation_wait_started(self):
        return self.target_validator.lane.wait_started

    @_validation_wait_started.setter
    def _validation_wait_started(self, value):
        self.target_validator.lane.wait_started = value

    @property
    def _validation_restarts(self):
        return self.target_validator.lane.restarts

    @_validation_restarts.setter
    def _validation_restarts(self, value):
        self.target_validator.lane.restarts = value

    def _validate_position(self, state, names, group):
        if (
            state is None
            or not np.isfinite(state.age_s)
            or not 0 <= state.age_s <= self.config.stale_timeout_s
        ):
            raise StaleObservationError(f"stale/missing state from {group}", groups=(group,))
        if np.asarray(state.q).shape != (len(names),) or not np.isfinite(state.q).all():
            raise InvalidJointStateError(f"invalid joint position feedback from {group}")

    def _prepare_side(self, s: str, action: dict[str, Any], *, headroom_fraction=0.0) -> list:
        prepared = []
        arm, hand = self.arms[s], self.hands[s]
        for prefix, backend, cfg in (
            (f"{s}_arm", arm, self.config.arm_for(s)),
            (f"{s}_hand", hand, self.config.hand_for(s)),
        ):
            names = backend.joint_names
            if prefix == f"{s}_arm" and backend.native_control is not None:
                continue
            if prefix == f"{s}_hand" and s in self.externally_controlled_hands:
                continue
            if not names:
                continue
            state = backend.read_state()
            self._validate_position(state, names, prefix)
            present = {
                f"{prefix}.{j}.pos": (float(state.q[i]) if state is not None else 0.0)
                for i, j in enumerate(names)
            }
            goal = np.array([float(action.get(k, present[k])) for k in present])  # missing keys -> hold
            if not np.isfinite(goal).all():
                raise ValueError(f"nonfinite joint target for {prefix}")
            step_clamped = np.zeros(len(goal), dtype=bool)
            if cfg.max_relative_target is not None and state is not None:
                cur = np.array(list(present.values()))
                step = float(cfg.max_relative_target) * (1.0 - headroom_fraction)
                step_clamped = np.abs(goal - cur) > step
                goal = cur + np.clip(goal - cur, -step, step)
            lower, upper = backend.limits()
            if np.isnan(lower).any() or np.isnan(upper).any() or np.any(np.asarray(lower) > upper):
                raise ValueError(f"invalid joint limits for {prefix}")
            guard = backend.guard() if prefix.endswith("_arm") and backend.guarded else None
            q = guard.apply(state.q, goal) if guard else np.clip(goal, lower, upper)
            rate_prepared = None
            rate_clamped = np.zeros(len(q), dtype=bool)
            if (
                prefix.endswith("_arm")
                and getattr(cfg, "joint_velocity_limits", None) is not None
                and hasattr(backend, "prepare_rate_target")
            ):
                limited, rate_prepared = backend.prepare_rate_target(
                    state.q,
                    q,
                    time.monotonic(),
                    feedback_id=getattr(state, "metadata", {}).get("sample_id", state.stamp_ns),
                )
                rate_clamped = ~np.isclose(q, limited, atol=1e-10, rtol=0)
                q = limited
            if not np.isfinite(q).all():
                raise ValueError(f"nonfinite limited target for {prefix}")
            entry = {
                "measured": np.asarray(state.q).tolist(),
                "requested": [float(action.get(k, present[k])) for k in present],
                "sent": q.tolist(),
                "clamp_reasons": {
                    k: reasons
                    for i, k in enumerate(present)
                    if (
                        reasons := (
                            (["step"] if step_clamped[i] else [])
                            + (["command_rate"] if rate_clamped[i] else [])
                            + (["lower"] if goal[i] < lower[i] else [])
                            + (["upper"] if goal[i] > upper[i] else [])
                            + (guard.last_events.get(i, []) if guard else [])
                        )
                    )
                },
                "command_time_ns": time.time_ns(),
                "acknowledged": None,
                "clamped": [
                    k for i, k in enumerate(present) if not np.isclose(q[i], action.get(k, present[k]))
                ],
            }
            if rate_prepared is not None:
                entry["_rate_prepared"] = rate_prepared
                entry["command_rate"] = dict(
                    rate_prepared[3], velocity_rad_s=rate_prepared[1], time_basis="control_tick_monotonic"
                )
                if rate_prepared[3]["discontinuity"] is not None:
                    entry["command_discontinuity"] = rate_prepared[3]["discontinuity"]
            prepared.append((prefix, backend, names, q, entry))
        return prepared

    # ------------------------------------------------------------------ ROS helpers
    def _publish_joint_state(
        self,
        pub,
        positions: list[float],
        velocities: list[float] | None,
        efforts: list[float] | None = None,
    ) -> None:
        from sensor_msgs.msg import JointState

        msg = JointState()
        msg.header.stamp = self._ctx.now_msg()
        msg.name = list(self.joint_names_flat)
        msg.position = positions
        if velocities is not None:
            msg.velocity = velocities
        if efforts is not None:
            msg.effort = efforts
        pub.publish(msg)

    def _publish_pose(self, pub, pos, quat, reference_frame="base_link") -> None:
        from geometry_msgs.msg import PoseStamped

        msg = PoseStamped()
        msg.header.stamp = self._ctx.now_msg()
        msg.header.frame_id = reference_frame
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(v) for v in pos)
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = (
            float(v) for v in quat
        )
        pub.publish(msg)

    # ------------------------------------------------------------------ convenience
    def home_targets(self) -> dict[str, float]:
        """Joint targets for the 'home' event: arm home_position (or current) + open hand."""
        targets: dict[str, float] = {}
        for s in self.sides:
            arm = self.arms[s]
            home = arm.home_position()
            state = arm.read_state()
            q = (
                home
                if home is not None
                else (state.q if state is not None else np.zeros(len(arm.joint_names)))
            )
            targets.update({f"{s}_arm.{j}.pos": float(q[i]) for i, j in enumerate(arm.joint_names)})
            hand = self.hands[s]
            if hand.joint_names:
                opn = hand.open_position()
                targets.update({f"{s}_hand.{j}.pos": float(opn[i]) for i, j in enumerate(hand.joint_names)})
        return targets
