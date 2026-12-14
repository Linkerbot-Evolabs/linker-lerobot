"""Pico button bindings shared by the teleoperator and workbench."""

INPUTS = {
    "primary": "A / X",
    "secondary_short": "B / Y 短按",
    "secondary_long": "B / Y 长按",
    "axis_negative": "摇杆向左",
    "axis_positive": "摇杆向右",
    "axis_click": "摇杆按下",
    "menu": "Menu",
}
ACTIONS = {
    "none": "不绑定",
    "primitive_previous": "上一手势",
    "primitive_next": "下一手势",
    "primitive_confirm": "确认当前手势",
    "primitive_init": "选择 init",
    "fine_toggle": "双侧精调",
    "next_subtask": "下一子任务",
    "record_toggle": "开始 / 停止录制",
    "record_start": "开始录制",
    "record_success": "结束录制并判定成功",
    "record_failure": "结束录制并判定失败",
    "record_discard": "废弃本轮采集",
    "rollout_toggle": "策略 rollout 开 / 停",
    "restore_initial_pose": "双臂恢复初始位姿",
    "stop_recording": "停止录制",
    "mark_invalid": "标记无效",
    "home": "回 Home（需配置目标）",
}


def resolve_bindings(profile="legacy", overrides=None):
    if profile not in {"legacy", "dual_collection", "policy_rollout", "hybrid_collection"}:
        raise ValueError(
            "mapping_profile must be legacy, dual_collection, policy_rollout or hybrid_collection"
        )
    result = {}
    for side in ("left", "right"):
        result[side] = {
            "primary": "fine_toggle" if side == "left" else "home",
            "secondary_short": "primitive_confirm",
            "secondary_long": "primitive_init",
            "axis_negative": "primitive_previous",
            "axis_positive": "primitive_next",
            "axis_click": "next_subtask",
            "menu": "stop_recording",
        }
    if profile == "dual_collection":
        result["right"].update(primary="mark_invalid", axis_click="record_toggle")
    if profile == "policy_rollout":
        # Right controller: A/X = policy rollout on/off; B/Y short = success, long = failure;
        # stick click = start/stop recording; Menu = discard. Grip stays the native clutch so
        # holding it hands control to the operator (momentary intervention).
        result["right"].update(
            primary="rollout_toggle",
            secondary_short="record_success",
            secondary_long="record_failure",
            axis_click="record_toggle",
            menu="record_discard",
        )
    if profile == "hybrid_collection":
        # Pure-teleop layout plus rollout additions:
        #   left stick click = restore initial pose, right B = start recording,
        #   right stick click = end + success, left/right A/X = gesture primitives,
        #   right B long = end + failure, left Y long = policy rollout on/off.
        # Grip stays the native clutch, so the operator takes over whenever the
        # policy runs and hands control back by releasing it.
        result["left"].update(
            primary="primitive_confirm",
            secondary_short="primitive_next",
            secondary_long="rollout_toggle",
            axis_negative="primitive_previous",
            axis_positive="primitive_next",
            axis_click="restore_initial_pose",
            menu="none",
        )
        result["right"].update(
            primary="primitive_confirm",
            secondary_short="record_start",
            secondary_long="record_failure",
            axis_negative="none",
            axis_positive="none",
            axis_click="record_success",
            menu="record_discard",
        )
    for side, bindings in (overrides or {}).items():
        if side not in result or not isinstance(bindings, dict):
            raise ValueError("Pico input_bindings must contain left/right button mappings")
        for key, action in bindings.items():
            if key not in INPUTS or action not in ACTIONS and not action.startswith("primitive:"):
                raise ValueError(f"Invalid Pico binding: {side}.{key}={action}")
            if action.startswith("primitive:") and not action.split(":", 1)[1].strip():
                raise ValueError("Primitive name cannot be empty")
            result[side][key] = action
    return result


def mapping_catalog():
    return {
        "inputs": INPUTS,
        "actions": ACTIONS,
        "defaults": resolve_bindings("dual_collection"),
        "profiles": {
            "legacy": resolve_bindings("legacy"),
            "dual_collection": resolve_bindings("dual_collection"),
            "policy_rollout": resolve_bindings("policy_rollout"),
            "hybrid_collection": resolve_bindings("hybrid_collection"),
        },
        "fixed": {"grip": "对应机械臂离合", "trigger": "对应手势绝对进度"},
    }
