"""Dependency-free command-line overrides shared by policy launchers."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

POLICY_FLAGS = {
    "max_age": "max_observation_age_s",
    "sensor_skew": "max_sensor_skew_s",
    "request_timeout": "request_timeout_s",
    "chunk_steps": "chunk_steps",
    "refresh_steps": "refresh_steps",
    "task": "task",
    "rtc_horizon": "rtc_horizon",
    "rtc_mode": "rtc_mode",
    "rtc_guidance_weight": "rtc_guidance_weight",
    "rtc_prefix_schedule": "rtc_prefix_schedule",
    "rtc_prefix_mode": "rtc_prefix_mode",
    "rtc_delay_margin_steps": "rtc_delay_margin_steps",
}


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("必须是有限正数")
    return value


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return value


def nonnegative_int(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("必须是非负整数")
    return value


def add_session_arguments(parser):
    parser.add_argument("--rtc", choices=("on", "off"), help="本次会话的 RTC 开关，默认 off；模型保持常驻")
    parser.add_argument(
        "--rtc-mode",
        choices=("guided", "trained"),
        help="RTC 算法：guided 推理梯度引导；trained 使用训练过的干净前缀条件",
    )
    parser.add_argument("--rtc-horizon", type=positive_int, help="RTC 前缀步数上限，默认 20")
    parser.add_argument(
        "--rtc-prefix-mode",
        choices=("strict", "model-plan"),
        help="RTC 前缀连续性：strict 要求原样下发（默认）；model-plan 允许已提交的正常执行整形",
    )
    parser.add_argument("--rtc-guidance-weight", type=positive_float, help="RTC 引导强度，默认 1")
    parser.add_argument(
        "--rtc-prefix-schedule", choices=("exp", "linear", "ones", "zeros"), help="RTC 前缀权重，默认 exp"
    )
    parser.add_argument("--rtc-delay-margin-steps", type=nonnegative_int, help="延迟估计裕量，默认 1 步")
    parser.add_argument(
        "--execution-mode",
        choices=("legacy", "time-aligned", "timed-cubic"),
        help="执行路径：原有限幅、时间对齐、完整三次轨迹；默认 legacy",
    )
    parser.add_argument(
        "--trajectory-validation-report", type=Path, help="timed-cubic 真机整段 SDK 只读校验报告"
    )
    parser.add_argument("--jerk", choices=("on", "off"), help="执行端 jerk 约束，默认 off；on 同时开启平滑")
    parser.add_argument("--arm-jerk", type=positive_float, help="手臂 jerk 上限，rad/s³，默认 30")
    parser.add_argument("--hand-jerk", type=positive_float, help="手指 jerk 上限，rad/s³，默认 100")
    parser.add_argument("--duration", "--duration-s", dest="duration", type=positive_float, help="运行秒数")
    parser.add_argument("--max-age", type=positive_float, help="动作/观测有效期，秒")
    parser.add_argument("--sensor-skew", type=positive_float, help="最大传感器接收时间偏差，秒")
    parser.add_argument("--request-timeout", type=positive_float, help="RPC 超时，秒")
    parser.add_argument(
        "--chunk-steps", type=positive_int, help="每次返回的动作步数，不能超过模型 chunk_size"
    )
    parser.add_argument("--refresh-steps", type=positive_int, help="相邻推理启动的最小控制周期数")
    parser.add_argument("--task", help="任务指令")
    parser.add_argument("--output-dir", type=Path, help="运行报告目录")


def apply_session_overrides(cfg, args):
    result = copy.deepcopy(cfg)
    if getattr(args, "rtc", None) is not None:
        result.setdefault("policy", {})["rtc"] = args.rtc == "on"
    if getattr(args, "duration", None) is not None:
        result["duration_s"] = args.duration
    if getattr(args, "output_dir", None) is not None:
        result["output_dir"] = str(args.output_dir.expanduser().resolve())
    for flag, key in POLICY_FLAGS.items():
        value = getattr(args, flag, None)
        if value is not None:
            if key == "rtc_prefix_mode":
                value = value.replace("-", "_")
            result.setdefault("policy", {})[key] = value.upper() if key == "rtc_prefix_schedule" else value
    if getattr(args, "execution_mode", None) is not None:
        execution = result.setdefault("policy", {}).setdefault("execution", {})
        execution["mode"] = args.execution_mode.replace("-", "_")
        if args.execution_mode != "legacy":
            execution["smoothing_enabled"] = True
    if getattr(args, "trajectory_validation_report", None) is not None:
        result.setdefault("policy", {}).setdefault("execution", {})["trajectory_validation_report"] = str(
            args.trajectory_validation_report.expanduser().resolve()
        )
    if getattr(args, "jerk", None) is not None:
        execution = result.setdefault("policy", {}).setdefault("execution", {})
        execution["jerk_enabled"] = args.jerk == "on"
        if args.jerk == "on":
            execution["smoothing_enabled"] = True
    for flag, key in (("arm_jerk", "arm_jerk_rad_s3"), ("hand_jerk", "hand_jerk_rad_s3")):
        if (value := getattr(args, flag, None)) is not None:
            result.setdefault("policy", {}).setdefault("execution", {})[key] = value
    duration = result.get("duration_s", 10)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 < duration < math.inf:
        raise ValueError("duration_s must be finite and positive")
    policy = result.get("policy", {})
    if policy.get("refresh_steps", 2) > policy.get("chunk_steps", 5):
        raise ValueError("refresh_steps cannot exceed chunk_steps")
    return result


def read_local_config(path, path_keys):
    """Resolve paths against the source JSON, never against a generated output directory."""
    from linker_lerobot.config_paths import resolve_config_path

    path = resolve_config_path(path)
    cfg = json.loads(path.read_text())
    for key in path_keys:
        if cfg.get(key):
            cfg[key] = str((path.parent / Path(cfg[key]).expanduser()).resolve())
    return cfg
