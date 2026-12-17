"""Shared gamepad binding vocabulary for the driver and the web editor."""

from __future__ import annotations

import re

# pygame's Linux Xbox layout, not the browser Gamepad API's button numbering.
BUTTONS = dict(
    zip(("a", "b", "x", "y", "lb", "rb", "back", "start", "guide", "ls", "rs"), range(11), strict=True)
)
INPUT_GROUPS = {
    "左摇杆": {"left_up": "上", "left_down": "下", "left_left": "左", "left_right": "右", "ls": "按下 / L3"},
    "右摇杆": {
        "right_up": "上",
        "right_down": "下",
        "right_left": "左",
        "right_right": "右",
        "rs": "按下 / R3",
    },
    "左十字键": {"dpad_up": "上", "dpad_down": "下", "dpad_left": "左", "dpad_right": "右"},
    "面板按键": {"y": "Y", "x": "X", "b": "B", "a": "A"},
    "肩键与扳机": {"lb": "LB", "rb": "RB", "lt": "LT", "rt": "RT"},
    "其他按键": {"back": "Back", "start": "Start", "guide": "Guide"},
}
INPUTS = {
    key: f"{group} · {label}" for group, values in INPUT_GROUPS.items() for key, label in values.items()
}
CLUTCH_INPUTS = {*BUTTONS, "lt", "rt", "dpad_up", "dpad_down", "dpad_left", "dpad_right"}
DEFAULT_BINDINGS = dict.fromkeys(INPUTS, "none") | {
    "left_up": "arm:x:+",
    "left_down": "arm:x:-",
    "left_left": "arm:y:+",
    "left_right": "arm:y:-",
    "right_up": "arm:z:+",
    "right_down": "arm:z:-",
    "right_left": "arm:yaw:+",
    "right_right": "arm:yaw:-",
    "dpad_up": "arm:pitch:+",
    "dpad_down": "arm:pitch:-",
    "dpad_left": "arm:roll:-",
    "dpad_right": "arm:roll:+",
    "rb": "clutch",
    "lb": "fine_toggle",
    "lt": "hand_open",
    "rt": "hand_close",
    "a": "primitive_confirm",
    "b": "primitive_next",
    "x": "primitive_previous",
    "y": "home",
    "back": "next_subtask",
    "start": "stop_recording",
    "guide": "mark_invalid",
    "ls": "rerecord_episode",
}
ACTION_GROUPS = {
    "基础": {"none": "不绑定", "clutch": "机械臂使能（按住）", "switch_side": "切换当前控制侧"},
    "机械臂平移（基坐标系）": {
        f"arm:{axis}:{sign}": f"{axis.upper()} {sign} · {label}"
        for axis, labels in (("x", ("正向", "负向")), ("y", ("正向", "负向")), ("z", ("升高", "降低")))
        for sign, label in zip(("+", "-"), labels, strict=True)
    },
    "机械臂旋转（基坐标系）": {
        f"arm:{axis}:{sign}": f"{label} {sign}"
        for axis, label in (
            ("roll", "绕 X 旋转 / Roll"),
            ("pitch", "绕 Y 旋转 / Pitch"),
            ("yaw", "绕 Z 旋转 / Yaw"),
        )
        for sign in ("+", "-")
    },
    "机械臂速度": {
        "speed_low": "切换低速",
        "speed_medium": "切换中速",
        "speed_high": "切换高速",
        "speed_cycle": "循环切换：低 → 中 → 高",
        "fine_toggle": "低速 / 高速切换（原精调）",
    },
    "手部控制": {
        "primitive_confirm": "执行选中的原语",
        "primitive_next": "选择下一个原语",
        "primitive_previous": "选择上一个原语",
        "hand_open": "张开 / 减少进度",
        "hand_close": "闭合 / 增加进度",
    },
    "已有快捷操作": {
        "home": "机械臂回到 Home",
        "next_subtask": "下一子任务",
        "stop_recording": "停止录制",
        "mark_invalid": "标记无效",
        "rerecord_episode": "重新录制本条",
    },
}
ACTIONS = {key: label for values in ACTION_GROUPS.values() for key, label in values.items()}


def resolve_bindings(overrides: dict[str, str] | None) -> dict[str, str]:
    """Missing fields inherit the existing layout; 'none' explicitly unbinds."""
    return DEFAULT_BINDINGS | (overrides or {})


def validate_bindings(bindings, *, require_clutch, control_arm, use_triggers):
    if bindings is not None and not isinstance(bindings, dict):
        raise ValueError("input_bindings 必须是按键到功能的字典")
    resolved = resolve_bindings(bindings)
    for key, action in resolved.items():
        if key not in INPUTS:
            raise ValueError(f"未知手柄输入：{key}")
        if not isinstance(action, str) or (
            action not in ACTIONS
            and not re.fullmatch(
                r"primitive(?:_hold)?:(?:[a-z][a-z0-9_]*|named_pose:[a-z0-9_]{1,64})", action
            )
        ):
            raise ValueError(f"未知手柄功能：{action}")
        if action == "clutch" and key not in CLUTCH_INPUTS:
            raise ValueError("机械臂使能必须绑定按键或扳机，不能绑定摇杆方向")
    if (
        require_clutch
        and control_arm
        and not any(
            action == "clutch" and (use_triggers or key not in {"lt", "rt"})
            for key, action in resolved.items()
        )
    ):
        raise ValueError("至少保留一个已启用的机械臂使能按键（按住）")


def mapping_catalog():
    return {
        "input_groups": [
            {"label": label, "inputs": [{"id": key, "label": name} for key, name in values.items()]}
            for label, values in INPUT_GROUPS.items()
        ],
        "action_groups": [
            {"label": label, "actions": [{"id": key, "label": name} for key, name in values.items()]}
            for label, values in ACTION_GROUPS.items()
        ],
        "defaults": DEFAULT_BINDINGS,
        "clutch_inputs": sorted(CLUTCH_INPUTS),
    }


def map_gamepad_inputs(axis, trigger, buttons, hat):
    """Decode the same Xbox inputs for teleoperation and the read-only tester.

    axis/trigger are readers so the driver can retain its deadzone and enable
    switches while diagnostics can display the unfiltered physical values.
    """
    values = dict.fromkeys(INPUTS, 0.0)
    for key, index in BUTTONS.items():
        values[key] = float(bool(buttons[index])) if index < len(buttons) else 0.0
    for index, negative, positive in (
        (0, "left_left", "left_right"),
        (1, "left_up", "left_down"),
        (3, "right_left", "right_right"),
        (4, "right_up", "right_down"),
    ):
        value = axis(index)
        values[negative], values[positive] = max(0.0, -value), max(0.0, value)
    values.update(
        dpad_left=max(0, -hat[0]),
        dpad_right=max(0, hat[0]),
        dpad_down=max(0, -hat[1]),
        dpad_up=max(0, hat[1]),
        lt=trigger(2),
        rt=trigger(5),
    )
    return values
