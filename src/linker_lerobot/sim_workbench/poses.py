"""Named simulation poses and import of Linker station joint feedback (radians)."""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from linker_lerobot.data.store import atomic_write_json
from linker_lerobot.robots.dual_o6_mujoco import _joint_mapping
from linker_lerobot.robots.dual_o6_scene import actuator_limits_from_urdf
from linker_lerobot.scripts.initial_pose import SCHEMA as STATION_V2
from linker_lerobot.scripts.right_initial_pose import SCHEMA as RIGHT_V1, SIDE_SCHEMA, validate_pose

HOME = {"id": "home", "name": "仿真默认姿态", "positions": {}}
# data_o6/data, "Put the durian on the metal tray", episode_index=0, frame_index=0.
# Keys come from meta/info.json features.observation.state.names. Values are measured radians.
DURIAN = {
    "id": "durian-episode0-frame0",
    "name": "榴莲示教 · 回合 0 首帧（右侧）",
    "positions": {
        "right_arm.r_joint_1.pos": 1.810464859008789,
        "right_arm.r_joint_2.pos": -0.9753938913345337,
        "right_arm.r_joint_3.pos": -1.9983474016189575,
        "right_arm.r_joint_4.pos": 1.4815375804901123,
        "right_arm.r_joint_5.pos": -0.43594127893447876,
        "right_arm.r_joint_6.pos": -0.09648403525352478,
        "right_arm.r_joint_7.pos": 0.12879398465156555,
        "right_hand.thumb_cmc_pitch.pos": 0.13192157447338104,
        "right_hand.thumb_cmc_yaw.pos": 1.0399999618530273,
        "right_hand.index_mcp_pitch.pos": 0.3450980484485626,
        "right_hand.middle_mcp_pitch.pos": 0.35137253999710083,
        "right_hand.ring_mcp_pitch.pos": 0.3450980484485626,
        "right_hand.pinky_mcp_pitch.pos": 0.3450980484485626,
    },
}
BUILTIN_POSES = (HOME, DURIAN)
JOINTS = _joint_mapping()


def _station_group(group, hardware, values):
    expected = {key for key in JOINTS if key.startswith(group + ".")}
    if not expected or not isinstance(hardware, dict):
        raise ValueError(f"不支持的关节组 {group}")
    if group.endswith("_hand") and str(hardware.get("model")).lower() != "o6":
        raise ValueError(f"{group} 需要 O6 手型")
    names = hardware.get("joint_names")
    if not isinstance(names, list) or not isinstance(values, list) or len(names) != len(values):
        raise ValueError(f"{group} 缺少对应的关节名称或角度")
    keys = [f"{group}.{name}.pos" for name in names]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"{group} 的关节名称与双臂 O6 配置不匹配")
    return dict(zip(keys, values, strict=True))


def pose_positions(document, *, urdf=None, workcell=None):
    """Resolve a native joint map, v1 single-side or v2 multi-group station file."""
    if not isinstance(document, dict) or document.get("units", "rad") != "rad":
        raise ValueError("位姿必须是使用弧度（rad）的 JSON 对象")
    schema = document.get("schema")
    if schema in (RIGHT_V1, SIDE_SCHEMA):
        side = document.get("side")
        validate_pose(document, side=side)
        positions = {}
        for kind in ("arm", "hand"):
            group = document[kind]
            positions.update(_station_group(f"{side}_{kind}", group, group["positions"]))
    elif schema == STATION_V2:
        hardware = document.get("hardware")
        groups = document.get("positions")
        if (
            document.get("units") != "rad"
            or not isinstance(groups, dict)
            or not isinstance(hardware, dict)
            or groups.keys() != hardware.keys()
        ):
            raise ValueError("v2 位姿需要对应的 hardware、positions 和 rad 单位")
        positions = {}
        for group, values in groups.items():
            positions.update(_station_group(group, hardware[group], values))
    elif schema is None:
        positions = document.get("positions", document)
    else:
        raise ValueError(f"不支持的位姿格式 {schema}")
    if not isinstance(positions, dict) or not positions:
        raise ValueError("请至少设置一个主动关节")
    limits = (
        actuator_limits_from_urdf(ET.parse(urdf).getroot(), workcell=workcell) if urdf is not None else None
    )
    result = {}
    for key, value in positions.items():
        if key not in JOINTS:
            raise ValueError(f"双臂 O6 配置中没有关节 {key}")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} 需要有限的弧度值")
        if limits is not None:
            low, high = limits[JOINTS[key]]
            if not low <= value <= high:
                raise ValueError(f"{key} 超出仿真范围 [{low:g}, {high:g}] rad")
        result[key] = float(value)
    return result


def load_pose_file(path: Path, *, urdf: Path | None = None, workcell=None):
    path = Path(path).expanduser()
    document = json.loads(path.read_text(encoding="utf-8"))
    positions = pose_positions(document, urdf=urdf, workcell=workcell)
    return {"name": document.get("name") or path.stem, "positions": positions}


def current_pose(state):
    if not state.get("connected") or not state["joints"]:
        raise RuntimeError("请先连接仿真，或选择已保存的位姿")
    if state.get("error"):
        raise RuntimeError(state["error"])
    # Simulation soft stops allow small excursions. A stored reset target must be in actuator range.
    positions = {}
    for joint in state["joints"]:
        measured = joint["value"]
        if not math.isfinite(measured):
            raise ValueError(f"{joint['name']} 的仿真反馈无效")
        positions[joint["name"]] = min(joint["max"], max(joint["min"], measured))
    return {"id": "current", "name": "实时会话当前姿态", "positions": positions}


class PoseStore:
    def __init__(self, root, urdf, *, workcell=None):
        self.path = root / "initial_poses.json"
        self.urdf = urdf
        self.workcell = workcell

    def _saved(self):
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def list(self):
        poses = list(BUILTIN_POSES)
        for pose in self._saved():
            if pose["name"] == DURIAN["name"]:
                if pose["positions"] == DURIAN["positions"]:
                    continue
                pose = {**pose, "name": pose["name"] + "（自定义）"}
            poses.append(pose)
        return poses

    def get(self, pose_id):
        # A previously saved copy of the demo may still be referenced by its UUID.
        for pose in (*BUILTIN_POSES, *self._saved()):
            if pose["id"] == pose_id:
                return pose
        raise FileNotFoundError("找不到所选位姿")

    def add(self, name, document):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("请填写位姿名称")
        name = name.strip()
        positions = pose_positions(document, urdf=self.urdf, workcell=self.workcell)
        with FileLock(str(self.path) + ".lock"):
            saved = self._saved()
            if any(pose["name"] == name for pose in (*BUILTIN_POSES, *saved)):
                raise ValueError("该位姿名称已使用，请更换名称")
            pose = {"id": uuid4().hex, "name": name, "positions": positions}
            atomic_write_json(self.path, [*saved, pose])
        return pose
